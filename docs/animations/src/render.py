"""Render an animation to NAME.mp4 and its poster NAME.png (run by hand after changing a scene).

    python render.py greedy_overview       # writes ../greedy_overview.mp4 and ../greedy_overview.png
    python render.py greedy
    python render.py two_track_overview
    python render.py two_track

A local web server serves docs/, a headless browser opens src/animation.html?NAME, and render(t) is called for
every frame.  Needs playwright (with its browser), ffmpeg and the Roboto font with Greek letters.
"""
import functools
import http.server
import os
import subprocess
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright

FPS = 15
name = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
docs = os.path.dirname(os.path.dirname(here))
out = os.path.join(os.path.dirname(here), name)

class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=docs))
threading.Thread(target=server.serve_forever, daemon=True).start()

with tempfile.TemporaryDirectory() as frames, sync_playwright() as p:
    page = p.chromium.launch().new_page(viewport={"width": 1280, "height": 720})
    page.goto("http://127.0.0.1:%d/animations/src/animation.html?%s" % (server.server_port, name))
    page.wait_for_function("window.ready === true")
    seconds = page.evaluate("DURATION()")
    for i in range(int(seconds * FPS)):
        page.evaluate("render(%f)" % (i / FPS))
        page.screenshot(path=os.path.join(frames, "%05d.png" % i))
    page.evaluate("render(%f)" % (seconds - 0.01))                    # the poster: the last frame
    page.screenshot(path=out + ".png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(frames, "%05d.png"), "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    out + ".mp4"], check=True)
print("%s: %.0f s, %d frames" % (name, seconds, int(seconds * FPS)))
