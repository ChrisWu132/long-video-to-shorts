#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["faster-whisper>=1.1", "opencv-python-headless>=4.9", "numpy"]
# ///
"""Cut vertical clips from a long video. Your agent picks the ranges; this does the rest.

    clip.py transcribe talk.mp4 -o work/            -> work/words.json, work/transcript.txt
    clip.py render talk.mp4 work/clips.json -o out/ -> out/<id>.mp4, <id>.jpg, <id>.json
"""
import argparse, json, re, subprocess, sys, tempfile, wave
from pathlib import Path

import numpy as np

import speech
from media import FPS, H, SR, W, find_ffmpeg, frames, load_audio, loudness, probe


def check(ff, mp4, out_base, keeps, seams, detect):
    """A contact sheet for the agent to look at, plus numbers for what nobody heard or saw."""
    import cv2
    total = sum(e - s for s, e in keeps)
    picks = sorted({min(total - 1, int(total * f)) for f in np.linspace(0, 0.995, 12)})
    sheet, black, edge, n = [], 0, [], 0
    for n, img in enumerate(frames(ff, mp4, 0, total, W, H), 1):
        i = n - 1
        if img[::16, ::16].mean() < 16:
            black += 1
        if i % FPS == 0:
            for x, y, w, h in detect(cv2.resize(img, (360, 640))):
                if h > 40 and (x < 2 or x + w > 358 or y < 2 or y + h > 638):
                    edge.append(round(i / FPS, 1))
        if i in picks:
            tile = cv2.resize(img, (360, 640))
            cv2.putText(tile, f"{i / FPS:.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            sheet.append(tile)
    while len(sheet) % 6:
        sheet.append(np.zeros((640, 360, 3), np.uint8))
    cv2.imwrite(f"{out_base}.jpg", np.vstack([np.hstack(sheet[i:i + 6]) for i in range(0, len(sheet), 6)]))
    heard = load_audio(ff, mp4, 0, total / FPS)  # measured on the finished file, after AAC
    step = np.abs(np.diff(heard.mean(1)))
    big = float(np.percentile(step, 99.9)) or 1e-9
    jumps = [float(step[max(0, s - 240):s + 240].max() / big) for s in seams]
    m = loudness(ff, mp4)
    return {"seconds": round(total / FPS, 1), "frames": n, "lufs": float(m["input_i"]),
            "true_peak_dbtp": float(m["input_tp"]), "seams": len(seams),
            "worst_seam_step_vs_p999": round(max(jumps, default=0), 2),
            "black_frames": black, "face_touching_edge_at_s": sorted(set(edge)),
            "audio_heard_by_anyone": False}


def render_clip(ff, src, words, clip, out, a, detect, corrections):
    from layout import analyse, compose, layout_shot
    cid = re.sub(r"[^\w-]", "-", clip["id"])
    inside = [i for i, w in enumerate(words)
              if clip["start"] - 0.05 <= w["s"] and w["e"] <= clip["end"] + 0.05]
    if not inside:
        sys.exit(f"{cid}: no words between {clip['start']} and {clip['end']}")
    first, last = words[inside[0]], words[inside[-1]]
    prev_end = words[inside[0] - 1]["e"] if inside[0] else 0
    next_start = words[inside[-1] + 1]["s"] if inside[-1] + 1 < len(words) else last["e"] + 1
    # a little air around the sentence, without catching the neighbouring words
    a_start = max(first["s"] - 0.12, min(prev_end, first["s"]), 0)
    a_end = max(last["e"] + 0.05, min(last["e"] + 0.45, next_start - 0.04))
    t0 = max(0, a_start - 0.5)
    said = [words[i] for i in inside]
    audio = load_audio(ff, src, t0, a_end - t0 + 0.5)
    keeps = speech.plan_keeps(said, audio, t0, a_start, a_end, a.max_pause, a.silence_db,
                              a.keep_pauses, a.keep_fillers, clip.get("drop", []))
    cut, seams = speech.cut_audio(audio, keeps)
    said = speech.remap_words(said, keeps, t0, corrections, a.keep_fillers, clip.get("drop", []))

    sw, sh = probe(ff, src)
    if sh > 1080:
        sw, sh = round(sw * 1080 / sh / 2) * 2, 1080
    shots = analyse(ff, src, t0, keeps, detect)
    for s in shots:
        s["panels"], s["cy"], s["kind"], s["clear"] = layout_shot(s, sw, sh, clip)
    total = sum(e - s for s, e in keeps)

    with tempfile.TemporaryDirectory() as tmp:
        with wave.open(f"{tmp}/a.wav", "wb") as f:
            f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR)
            f.writeframes((np.clip(cut, -1, 1) * 32767).astype(np.int16).tobytes())
        m = loudness(ff, f"{tmp}/a.wav")
        af = ("loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:"
              f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
              f"measured_thresh={m['input_thresh']}:offset={m['target_offset']},aresample={SR}")
        cy_at = lambda t: next((s["cy"] for s in shots if s["from"] <= round(t * FPS) < s["to"]), 1390)
        speech.ass_file(f"{tmp}/c.ass", said, cy_at, [s["from"] / FPS for s in shots])
        mp4 = (out / f"{cid}.mp4").resolve()
        enc = subprocess.Popen(
            [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-i", "a.wav", "-vf", "ass=c.ass", "-af", af,
             "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(mp4)],
            stdin=subprocess.PIPE, cwd=tmp)
        wanted = np.zeros(max(e for _, e in keeps), bool)
        for s, e in keeps:
            wanted[s:e] = True
        k, si = 0, 0
        for i, img in enumerate(frames(ff, src, t0, len(wanted), sw, sh)):
            if not wanted[i]:
                continue
            while si + 1 < len(shots) and k >= shots[si]["to"]:
                si += 1
            enc.stdin.write(compose(img, shots[si]["panels"], k - shots[si]["from"]).tobytes())
            k += 1
        enc.stdin.close()
        if enc.wait() or k < total - FPS:
            sys.exit(f"{cid}: render failed ({k}/{total} frames)")

    report = check(ff, mp4, out / cid, keeps, seams, detect)
    report.update(id=cid, why=clip.get("why", ""), source_start=clip["start"], source_end=clip["end"],
                  seconds_removed=round((a_end - a_start) - total / FPS, 1),
                  caption_over_face_at_s=[round(s["from"] / FPS, 1) for s in shots if not s["clear"]],
                  layouts=[f"{s['from'] / FPS:.1f}s {s['kind']}" for s in shots],
                  text=" ".join(w["w"] for w in said))
    (out / f"{cid}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k not in ("text", "why")}), flush=True)


def render(a):
    from layout import detector  # OpenCV is only loaded for rendering (it clashes with PyAV)
    ff = find_ffmpeg()
    spec = json.loads(Path(a.clips).read_text())
    words = json.loads(Path(a.words or Path(a.clips).with_name("words.json")).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    detect = detector()
    for clip in spec["clips"]:
        if not a.only or clip["id"] in a.only:
            render_clip(ff, Path(a.video).resolve(), words, clip, out, a, detect,
                        spec.get("corrections", {}))
    print("Hear a clip with music: https://anvolworks.com/sound-check?from=clips (it stays on your computer; listening is free, saving with music is $9 once)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    t = sub.add_parser("transcribe")
    t.set_defaults(fn=lambda a: speech.transcribe(a.video, a.out, a.model, a.language, a.terms))
    t.add_argument("video"); t.add_argument("-o", "--out", required=True)
    t.add_argument("--model", default="small"); t.add_argument("--language")
    t.add_argument("--terms", help="names and jargon expected in the audio")
    r = sub.add_parser("render"); r.set_defaults(fn=render)
    r.add_argument("video"); r.add_argument("clips"); r.add_argument("-o", "--out", required=True)
    r.add_argument("--words"); r.add_argument("--only", nargs="*")
    r.add_argument("--keep-pauses", action="store_true"); r.add_argument("--keep-fillers", action="store_true")
    r.add_argument("--max-pause", type=float, default=0.6)
    r.add_argument("--silence-db", type=float, default=30, help="quiet = this far below loud speech")
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
