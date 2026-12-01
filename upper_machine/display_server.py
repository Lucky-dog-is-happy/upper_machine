"""MJPEG web server for the TaskDisplay UI.

Streams `TaskDisplay.render_frame()` output to a browser so the status UI can
be shown on a phone/PC display instead of (or in addition to) the local
desktop. Same MJPEG technique as the camera streams: browser-native
`multipart/x-mixed-replace`, no plugins, no websocket.

    http://<host>:<port>/          -> page showing the UI
    http://<host>:<port>/ui        -> raw MJPEG stream

The UI frame adapts to the browser window: the page reports the window size
(`?w=<width>&h=<height>` on /ui, kept in sync on resize/reload) and the
renderer is asked for that aspect ratio, so the image always fills the
window without letterboxing.
"""

import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Task & Gripper Monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  html,body {{ margin:0; height:100%; background:#0F172A; overflow:hidden; }}
  img {{ width:100vw; height:100vh; object-fit:contain; display:block; }}
</style></head><body>
<img src="/ui" id="ui" alt="Task UI">
<script>
  // Report window size to the server so it renders a matching aspect ratio.
  function resizeUi() {{
    const img = document.getElementById("ui");
    const q = "?w=" + window.innerWidth + "&h=" + window.innerHeight;
    // Changing src restarts the MJPEG stream with the new size.
    if (!img.src.endsWith(q)) img.src = "/ui" + q;
  }}
  window.addEventListener("resize", resizeUi);
  window.addEventListener("orientationchange", resizeUi);
  resizeUi();
</script>
</body></html>"""

_BOUNDARY = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
_TAIL = b"\r\n"

# Guard against absurd sizes (also caps memory: 4096x4096 max)
_MAX_DIM = 4096


class DisplayServer:
    """Streams frames produced by a `get_frame()` callable over MJPEG HTTP.

    `get_frame(width, height)` is called with the client-requested frame
    size (0,0 = use renderer default) and should return a BGR numpy array
    (TaskDisplay.render_frame) or None. Runs entirely in daemon threads;
    call `start()` once and ignore it afterwards.
    """

    def __init__(self, get_frame, port: int = 8080, fps: float = 15.0,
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
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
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

                # Per-client requested frame size (window size of that browser)
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    w = min(int(qs.get("w", ["0"])[0]), _MAX_DIM)
                    h = min(int(qs.get("h", ["0"])[0]), _MAX_DIM)
                except ValueError:
                    w = h = 0
                if w < 0 or h < 0:
                    w = h = 0

                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        loop_start = time.monotonic()
                        frame = get_frame(w, h)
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
