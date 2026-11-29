"""Local presentation demo. Runs fully offline on this computer.

    demo/.venv/Scripts/python.exe demo/app.py
"""
import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the already-downloaded DINOv2 weights

from engine import HERE, Engine  # noqa: E402

PROJECT = os.path.dirname(HERE)
MAX_UPLOAD = 300 * 1024 * 1024
STATE = {}
LOCK = threading.Lock()


def to_browser_mp4(src, dst):
    """Browsers need H.264; many dataset and phone videos use other codecs."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-protocol_whitelist", "file", "-i", src, "-an",
         "-vf", "scale='min(1280,iw)':-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
         "-movflags", "+faststart", dst],
        check=True, timeout=600,
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def local_only(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host in ("127.0.0.1", "localhost"):
            return True
        self.send_json({"error": "local access only"}, 403)
        return False

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        if not os.path.isfile(path):
            return self.send_json({"error": "not found"}, 404)
        size = os.path.getsize(path)
        start, end, code = 0, size - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(size - int(m.group(2)), 0)
            if start > end:
                return self.send_json({"error": "bad range"}, 416)
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 18, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionError):
            pass

    def do_GET(self):
        if not self.local_only():
            return
        path = self.path.split("?")[0]
        if path == "/":
            return self.send_file(os.path.join(HERE, "index.html"))
        if path == "/architecture.png":
            return self.send_file(os.path.join(PROJECT, "figures", "architecture.png"))
        if path == "/api/info":
            return self.send_json({"metrics": STATE["metrics"], "samples": STATE["samples"]})
        m = re.match(r"^/media/(sample|upload)/([0-9a-f]{1,32})$", path)
        if m:
            kind, key = m.groups()
            if kind == "sample":
                if not key.isdigit() or int(key) >= len(STATE["samples"]):
                    return self.send_json({"error": "no such sample"}, 404)
                return self.send_file(os.path.join(STATE["web"], f"sample_{int(key)}.mp4"))
            return self.send_file(os.path.join(STATE["uploads"], f"{key}.web.mp4"))
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.local_only():
            return
        # a custom header means other websites cannot post to this local server
        if self.headers.get("X-Demo") != "1":
            return self.send_json({"error": "forbidden"}, 403)
        try:
            m = re.match(r"^/api/run/(\d{1,3})$", self.path)
            if m:
                i = int(m.group(1))
                if i >= len(STATE["samples"]):
                    return self.send_json({"error": "no such sample"}, 404)
                s = STATE["samples"][i]
                with LOCK:
                    res = STATE["engine"].predict(os.path.join(STATE["bundle"], "videos", s["file"]), s["duration"])
                return self.send_json(res)
            if self.path == "/api/upload":
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_UPLOAD:
                    return self.send_json({"error": "Choose a video smaller than 300 MB."}, 400)
                key = uuid.uuid4().hex
                raw = os.path.join(STATE["uploads"], f"{key}.src")
                with open(raw, "wb") as f:
                    left = length
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                with LOCK:
                    to_browser_mp4(raw, os.path.join(STATE["uploads"], f"{key}.web.mp4"))
                    res = STATE["engine"].predict(raw)
                res["media"] = f"/media/upload/{key}"
                return self.send_json(res)
            self.send_json({"error": "not found"}, 404)
        except subprocess.SubprocessError:
            self.send_json({"error": "This file could not be read as a video. Try an MP4 or MOV file."}, 400)
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:  # show the reason on screen instead of hanging the demo
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", default=os.path.join(HERE, "bundle"))
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    STATE["bundle"] = args.bundle
    STATE["web"] = os.path.join(args.bundle, "web")
    STATE["uploads"] = os.path.join(HERE, "uploads")
    os.makedirs(STATE["web"], exist_ok=True)
    os.makedirs(STATE["uploads"], exist_ok=True)
    with open(os.path.join(args.bundle, "samples.json")) as f:
        STATE["samples"] = json.load(f)
    with open(os.path.join(args.bundle, "metrics.json")) as f:
        STATE["metrics"] = json.load(f)

    print("Preparing sample videos...", flush=True)
    for i, s in enumerate(STATE["samples"]):
        dst = os.path.join(STATE["web"], f"sample_{i}.mp4")
        if not os.path.exists(dst):
            to_browser_mp4(os.path.join(args.bundle, "videos", s["file"]), dst)

    print("Loading the model...", flush=True)
    STATE["engine"] = Engine(args.bundle)

    url = f"http://127.0.0.1:{args.port}/"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Demo ready at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
