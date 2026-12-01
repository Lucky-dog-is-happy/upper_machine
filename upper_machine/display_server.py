"""MJPEG web server for the TaskDisplay UI.

Streams `TaskDisplay.render_frame()` output to a browser so the status UI can
be shown on a phone/PC display instead of (or in addition to) the local
desktop. Same MJPEG technique as the camera streams: browser-native
`multipart/x-mixed-replace`, no plugins, no websocket.

    http://<host>:<port>/          -> page showing the UI
    http://<host>:<port>/ui        -> raw MJPEG stream
"""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Task & Gripper Monitor</title>
<style>
  html,body {{ margin:0; height:100%; background:#0F172A; }}
  img {{ width:100%; height:100%; object-fit:contain; display:block; }}
</style></head><body>
<img src="/ui" alt="Task UI">
</body></html>"""

_BOUNDARY = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
_TAIL = b"\r\n"


class DisplayServer:
    """Streams frames produced by a `get_frame()` callable over MJPEG HTTP.

    `get_frame` is expected to return a BGR numpy array (TaskDisplay.
    render_frame) or None. Runs entirely in daemon threads; call `start()`
    once and ignore it afterwards.
    """

    def __init__(self, get_frame, port: int = 8081, fps: float = 15.0,
                 quality: int = 80):
        self.get_frame = get_frame
        self.port = port
        self.min_interval = 1.0 / max(fps, 0.1)
        self.quality = quality

    def _make_handler(self):
        get_frame, quality = self.get_frame, self.quality
        min_interval = self.min_interval

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _PAGE.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path != "/ui":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        loop_start = time.monotonic()
                        frame = get_frame()
                        if frame is not None:
                            ok, buf = cv2.imencode(
                                ".jpg", frame,
                                [cv2.IMWRITE_JPEG_QUALITY, quality])
                            if ok:
                                self.wfile.write(_BOUNDARY + buf.tobytes() + _TAIL)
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
                         name="display-web-server").start()
        print(f"Web UI stream: http://0.0.0.0:{self.port}/ (MJPEG at /ui)")
