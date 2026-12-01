"""Minimal MJPEG over-HTTP streaming server.

Serves the latest camera frames as multipart/x-mixed-replace MJPEG streams so
any browser can display them without plugins:

    http://<host>:<port>/            -> HTML page with both cameras side by side
    http://<host>:<port>/qr          -> QR camera stream only
    http://<host>:<port>/block       -> block/ring camera stream only

Frames are downscaled and JPEG-compressed before sending to keep WiFi usage
low. FPS is capped by a simple sleep between frames.
"""

import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Upper Machine Cameras</title>
<style>
  body {{ background:#111; color:#eee; font-family:sans-serif; margin:0; }}
  #wrap {{ display:flex; width:100vw; height:100vh; }}
  .pane {{ flex:1 1 50%; display:flex; flex-direction:column; min-width:0; border-right:1px solid #333; }}
  .pane:last-child {{ border-right:none; }}
  h3 {{ margin:4px 0; text-align:center; font-size:4vw; }}
  img {{ flex:1; width:100%; min-height:0; object-fit:contain; background:#333; }}
</style></head><body>
<div id="wrap">
  <div class="pane"><h3>QR Camera</h3><img src="/qr" alt="QR stream"></div>
  <div class="pane"><h3>Block/Ring Camera</h3><img src="/block" alt="Block stream"></div>
</div>
</body></html>"""

_BOUNDARY = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
_TAIL = b"\r\n"


class MJpegServer:
    """Streams frames from a dict {name: [latest_frame_or_None]} over HTTP.

    The frame containers are one-element lists shared with the main loop; the
    server thread only reads them, so no locking is needed for correctness of
    display (an occasional torn frame is harmless).
    """

    def __init__(self, frames: dict[str, list], port: int = 8080,
                 width: int = 320, height: int = 240, fps: float = 30.0):
        self.frames = frames
        self.port = port
        self.width = width
        self.height = height
        self.min_interval = 1.0 / max(fps, 0.1)

    def _encode(self, frame) -> bytes | None:
        img = cv2.resize(frame, (self.width, self.height),
                         interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else None

    def _make_handler(self):
        frames = self.frames
        encode = self._encode
        min_interval = self.min_interval

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _PAGE.format(port=self.server.server_address[1]).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                name = path.lstrip("/")
                if name not in frames:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        loop_start = time.monotonic()
                        frame = frames[name][0]
                        if frame is not None:
                            data = encode(frame)
                            if data:
                                self.wfile.write(_BOUNDARY + data + _TAIL)
                        # Cap frame rate; also gives a clean cut on disconnect
                        delay = min_interval - (time.monotonic() - loop_start)
                        time.sleep(delay if delay > 0 else 0)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        return Handler

    def start(self):
        srv = ThreadingHTTPServer(("0.0.0.0", self.port), self._make_handler())
        threading.Thread(target=srv.serve_forever, daemon=True,
                         name="mjpeg-server").start()
        names = ", ".join(f"/{n}" for n in self.frames)
        print(f"MJPEG stream: http://0.0.0.0:{self.port}{names} (page at /)")
