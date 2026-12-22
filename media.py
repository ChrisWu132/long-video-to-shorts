"""ffmpeg helpers shared by the other modules."""
import json, os, re, shutil, subprocess, sys

import numpy as np

W, H, FPS, SR = 1080, 1920, 30, 48000  # output frame, frame rate, audio sample rate


def find_ffmpeg():
    """First ffmpeg built with libass (needed for captions)."""
    for c in (os.environ.get("FFMPEG"), "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
              "/usr/local/opt/ffmpeg-full/bin/ffmpeg", shutil.which("ffmpeg")):
        if c and os.path.exists(c):
            r = subprocess.run([c, "-hide_banner", "-filters"], capture_output=True, text=True)
            if re.search(r" ass +V->V", r.stdout):
                return c
    sys.exit("need an ffmpeg with libass (macOS: brew install ffmpeg-full), or set FFMPEG=")


def probe(ff, path):
    err = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    m = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", err)
    return int(m[1]), int(m[2])


def frames(ff, src, start, n, w, h):
    p = subprocess.Popen([ff, "-v", "error", "-ss", f"{start}", "-i", str(src), "-an",
                          "-vf", f"fps={FPS},scale={w}:{h}", "-frames:v", str(n),
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    size = w * h * 3
    while len(buf := p.stdout.read(size)) == size:
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def load_audio(ff, src, start, dur):
    raw = subprocess.run([ff, "-v", "error", "-ss", f"{start}", "-t", f"{dur}", "-i", str(src),
                          "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def loudness(ff, path):
    r = subprocess.run([ff, "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af",
                        "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True, check=True).stderr
    return json.loads(r[r.rindex("{"):r.rindex("}") + 1])
