"""Where the picture goes: shots, faces, and the vertical layout of each shot.

One steady crop per shot, moving only when the face leaves a dead zone, follows the idea
in mutonby/openshorts (MIT). Faces come from OpenCV's YuNet (MIT).
"""
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from media import FPS, H, W, frames

SW, SH = 1280, 720  # analysis size: a lecture webcam face is only a few dozen pixels
YUNET = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
         "face_detection_yunet_2023mar.onnx")


def detector():
    model = Path.home() / ".cache/clip-maker/yunet.onnx"
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET, model.with_suffix(".part"))
        model.with_suffix(".part").rename(model)
    d = cv2.FaceDetectorYN.create(str(model), "", (SW, SH), 0.7)

    def detect(img):
        d.setInputSize((img.shape[1], img.shape[0]))
        _, f = d.detect(img)
        return [] if f is None else [tuple(float(v) for v in r[:4]) for r in f]
    return detect


def flatness(img):
    """Share of pixels near the single most common colour: high on slides and screens."""
    q = (img[::4, ::4] // 16).reshape(-1, 3).astype(int)
    return np.bincount(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]).max() / len(q)


def analyse(ff, src, t0, keeps, detect):
    """Split the kept frames into shots and collect faces for each."""
    total = max(e for _, e in keeps)
    wanted = np.zeros(total, bool)
    for s, e in keeps:
        wanted[s:e] = True
    shots, prev, k = [], None, 0
    for i, img in enumerate(frames(ff, src, t0, total, SW, SH)):
        if not wanted[i]:
            continue
        small = cv2.resize(img, (64, 36)).astype(np.int16)
        if prev is None or (np.abs(small - prev).mean() > 22 and k - shots[-1]["from"] >= FPS // 2):
            shots.append({"from": k, "faces": [], "flat": []})
        prev = small
        if (k - shots[-1]["from"]) % 6 == 0:
            shots[-1]["faces"].append((k, detect(img)))
            shots[-1]["flat"].append(flatness(img))
        k += 1
    for sh, nxt in zip(shots, shots[1:] + [{"from": k}]):
        sh["to"] = nxt["from"]
    return shots


def people(shot):
    """Faces that persist through the shot, grouped by horizontal position, left to right."""
    groups = []
    for k, faces in shot["faces"]:
        for x, y, w, h in faces:
            c = (x + w / 2) / SW
            g = next((g for g in groups if abs(c - np.median([v[1] for v in g])) < 0.12), None)
            if g is None:
                groups.append(g := [])
            g.append((k, c, (y + h / 2) / SH, w / SW, h / SH))
    n = max(1, len(shot["faces"]))
    return sorted((g for g in groups
                   if len({v[0] for v in g}) >= 0.35 * n and np.median([v[4] for v in g]) > 0.035),
                  key=lambda g: np.median([v[1] for v in g]))


def crop_rect(sw, sh, cx, cy, ch, aspect):
    """Crop of height ch and the given aspect around (cx, cy), kept inside the source."""
    ch = min(ch, sh, sw / aspect)
    cw = ch * aspect
    return [float(np.clip(cx - cw / 2, 0, sw - cw)), float(np.clip(cy - ch / 2, 0, sh - ch)), cw, ch]


def camera_path(group, a, b, sw, crop_w):
    """Camera centre per frame: holds still until the face leaves a dead zone, then eases."""
    ks, xs = [v[0] for v in group], [v[1] * sw for v in group]
    if np.percentile(xs, 90) - np.percentile(xs, 10) < crop_w * 0.3:
        return np.full(b - a, np.median(xs))
    target = np.interp(np.arange(a, b), ks, xs)
    target = np.array([np.median(target[max(0, i - 15):i + 16]) for i in range(len(target))])
    path, cam, moving = [], target[0], False
    for t in target:
        moving = abs(t - cam) > (crop_w * 0.02 if moving else crop_w * 0.15)
        if moving:
            cam += float(np.clip((t - cam) * 0.08, -crop_w * 0.012, crop_w * 0.012))
        path.append(cam)
    return np.array(path)


def place_caption(panels, who, preferred, sw, sh):
    """First caption height inside the safe area that clears every face: (y, clear)."""
    faces = []
    for rects, (_, dy, _, dh) in panels:
        x, y, w, h = rects[len(rects) // 2]
        for g in who:
            cx, cy, fh = (float(np.median([v[i] for v in g])) for i in (1, 2, 4))
            if x <= cx * sw <= x + w and y <= cy * sh <= y + h:
                faces.append([dy + ((cy + side * fh / 2) * sh - y) * dh / h for side in (-1, 1)])
    for c in (preferred, 1390, 1480, 960, 1250, 1100, 300):
        if all(c + 70 < top or c - 70 > bottom for top, bottom in faces):
            return int(c), True
    return preferred, False


def layout_shot(shot, sw, sh, clip):
    """Return (panels, caption centre y, kind, caption clear of faces)."""
    who = people(shot)
    panels, cy, kind = arrange(shot, who, sw, sh, clip)
    cy, clear = place_caption(panels, who, cy, sw, sh)
    return panels, cy, kind, clear


def arrange(shot, who, sw, sh, clip):
    """Return (panels, preferred caption y, kind). A panel is (source rects per frame, dest rect)."""
    a, b = shot["from"], shot["to"]
    med = lambda g, i: float(np.median([v[i] for v in g]))
    biggest = max((med(g, 4) for g in who), default=0)
    # a plain wall behind a large face is a person, not a slide
    screen = biggest < 0.11 if who else np.median(shot["flat"]) > 0.3
    screen = screen or (biggest < 0.2 and np.median(shot["flat"]) > 0.3)
    kind = clip.get("layout", "auto")
    if kind == "auto":
        kind = "screen" if screen else {1: "face", 2: "split"}.get(len(who), "fit")
    if kind == "face" and who:
        g = max(who, key=lambda g: med(g, 4))
        # a source that is already a close-up would lose ears and chin in a 9:16 cut:
        # widen until the face takes at most half the width, and fill the rest with blur
        cw = min(sw, max(sh * W / H, med(g, 3) * sw / 0.5))
        dh = min(H, round(W * sh / cw / 2) * 2)
        dst = (0, (H - dh) // 2, W, dh)
        rects = [crop_rect(sw, sh, x, sh / 2, cw * dh / W, W / dh) for x in camera_path(g, a, b, sw, cw)]
        return [(rects, dst)], 1390, kind
    if kind == "split" and len(who) >= 2:
        g1, g2 = who[0], who[-1]
        gap = (med(g2, 1) - med(g1, 1)) * sw
        if gap + med(g1, 3) * sw * 1.6 < sh * W / H:  # both fit in one vertical crop
            cx = (med(g1, 1) + med(g2, 1)) / 2 * sw
            return [([crop_rect(sw, sh, cx, sh / 2, sh, W / H)], (0, 0, W, H))], 1390, "pair"
        panels = []
        for n, g in enumerate((g1, g2)):
            fh = med(g, 4) * sh
            ch = max(min(max(fh * 3.6, sh * 0.5), gap * 1.25 * H / 2 / W), fh * 2.0)
            rect = crop_rect(sw, sh, med(g, 1) * sw, med(g, 2) * sh + ch * 0.12, ch, W / (H / 2))
            panels.append(([rect], (0, n * H // 2, W, H // 2)))
        return panels, H // 2, kind
    # screen or fit: the whole picture over a blurred copy. Only the agent's "content" box
    # (blank slide margins it has seen) may trim it.
    fx, fy, fw, fh = clip.get("content") or (0, 0, 1, 1)
    full = [fx * sw, fy * sh, fw * sw, fh * sh]
    top_h = round(W * full[3] / full[2] / 2) * 2
    cam = None
    if kind == "screen":
        if clip.get("cam"):
            x, y, w, h = clip["cam"]
            cam = [x * sw, y * sh, w * sw, h * sh]
        elif who:
            g = max(who, key=len)
            ch = med(g, 4) * sh * 2.1
            cam = crop_rect(sw, sh, med(g, 1) * sw, med(g, 2) * sh + ch * 0.06, ch, 4 / 3)
    if cam is None:
        y = (H - top_h) // 2 - 120
        return [([full], (0, y, W, top_h))], min(y + top_h + 170, 1390), "fit"
    cam_w = min(800, cam[2] * 4)  # enlarging a tiny webcam more than 4x turns to mush
    cam_h = cam_w * cam[3] / cam[2]
    if cam_h > 560:
        cam_w, cam_h = 560 * cam[2] / cam[3], 560
    cam_w, cam_h = int(cam_w) // 2 * 2, int(cam_h) // 2 * 2
    slide = ([full], (0, 230, W, top_h))
    face = ([cam], ((W - cam_w) // 2, 230 + top_h + 40, cam_w, cam_h))
    return [slide, face], min(230 + top_h + 40 + cam_h + 110, 1480), "screen"


def compose(img, panels, i):
    """Draw one output frame from source frame img (i = frame index within the shot)."""
    first = panels[0][1]
    if first[2] == W and first[3] == H:
        canvas = None
    elif sum(d[2] * d[3] for _, d in panels) >= W * H:
        canvas = np.zeros((H, W, 3), np.uint8)
    else:
        sh, sw = img.shape[:2]
        bw = int(sh * W / H)
        bg = cv2.resize(img[:, (sw - bw) // 2:(sw + bw) // 2], (108, 192))
        canvas = (cv2.resize(cv2.GaussianBlur(bg, (0, 0), 6), (W, H)) * 0.45).astype(np.uint8)
    for rects, (dx, dy, dw, dh) in panels:
        x, y, w, h = rects[min(i, len(rects) - 1)]
        # warpAffine keeps sub-pixel positions, so a slow pan does not shimmer
        m = np.float32([[dw / w, 0, -x * dw / w], [0, dh / h, -y * dh / h]])
        part = cv2.warpAffine(img, m, (dw, dh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if canvas is None:
            return part
        canvas[dy:dy + dh, dx:dx + dw] = part
    return canvas
