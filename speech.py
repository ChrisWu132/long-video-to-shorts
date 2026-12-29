"""Transcript, cut list, audio seams and captions: everything that follows the words.

The cut and caption rules follow browser-use/video-use (MIT): cut between words, a short
fade at every seam, captions burned last.
"""
import json, re, shutil, subprocess
from pathlib import Path

import numpy as np

from media import FPS, H, SR, W

FILLERS = {"um", "uh", "uhm", "umm", "uhh", "erm", "er", "ah", "hmm", "mm", "mhm"}


def clock(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def transcribe(video, out, model, language, terms):
    from faster_whisper import WhisperModel
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    whisper = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=8)
    # the prompt nudges Whisper to write fillers down instead of silently dropping them
    # decode with ffmpeg: faster-whisper's own decoder breaks on newer PyAV releases
    pcm = subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1",
                          "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    segs, info = whisper.transcribe(np.frombuffer(pcm, np.float32), word_timestamps=True, vad_filter=True,
                                    condition_on_previous_text=False, language=language,
                                    initial_prompt="Um, so, uh, I think, erm, yeah. " + (terms or ""))
    words, lines = [], []
    for s in segs:
        for w in s.words:
            if words and not w.word.startswith(" "):  # "ex" + "-partner", "p" + ".m."
                words[-1].update(w=words[-1]["w"] + w.word.strip(), e=round(float(w.end), 3))
            else:
                words.append({"w": w.word.strip(), "s": round(float(w.start), 3), "e": round(float(w.end), 3)})
        lines.append(f"[{s.start:8.2f} - {s.end:8.2f}] ({clock(s.start)}) {s.text.strip()}")
    (out / "words.json").write_text(json.dumps(words))
    (out / "transcript.txt").write_text("\n".join(lines) + "\n")
    print(f"language={info.language} lines={len(lines)} words={len(words)} -> {out}/transcript.txt")


def norm(word):
    return re.sub(r"[^\w']", "", word).lower()


def plan_keeps(words, audio, t0, a_start, a_end, max_pause, silence_db, keep_pauses, keep_fillers, drop=()):
    """Intervals to keep, as frame numbers relative to t0 (the start of `audio`)."""
    hop = SR // 100
    mono = audio.mean(1)
    rms = np.sqrt(np.add.reduceat(mono ** 2, np.arange(0, len(mono), hop)) / hop + 1e-12)
    db = 20 * np.log10(rms)
    quiet = db < np.percentile(db, 90) - silence_db
    remove = [tuple(d) for d in drop]  # stumbles and asides the agent chose to take out
    if not keep_pauses:
        i = 0
        while i < len(quiet):
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) / 100 > max_pause:
                remove.append((t0 + i / 100 + 0.15, t0 + j / 100 - 0.15))
            i = j + 1
    if not keep_fillers:
        remove += [(w["s"], w["e"]) for w in words if norm(w["w"]) in FILLERS]

    def quietest(t):  # move a cut point to the lowest energy within 40 ms
        i = int((t - t0) * 100)
        lo, hi = max(0, i - 4), min(len(db), i + 5)
        return t if hi <= lo else t0 + (lo + int(np.argmin(db[lo:hi]))) / 100

    merged = []
    for s, e in sorted(remove):
        if merged and s <= merged[-1][1] + 0.12:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    keeps, cur = [], a_start
    for s, e in merged:
        s, e = quietest(s), quietest(e)
        if e <= a_start or s >= a_end or e - s < 0.08:
            continue
        if s - cur > 0.1:
            keeps.append((cur, s))
        cur = max(cur, e)
    if a_end - cur > 0.1:
        keeps.append((cur, a_end))
    g = lambda t: round((t - t0) * FPS)
    return [(g(s), g(e)) for s, e in keeps if g(e) > g(s)]


def cut_audio(audio, keeps):
    """Join the kept audio sample-exactly with the video frames; 25 ms fades at each seam."""
    spf, fade = SR // FPS, int(SR * 0.025)
    ramp = np.sin(np.linspace(0, np.pi / 2, fade))[:, None].astype(np.float32)
    parts, seams, pos = [], [], 0
    for s, e in keeps:
        seg = np.zeros(((e - s) * spf, 2), np.float32)
        chunk = audio[s * spf:e * spf]
        seg[:len(chunk)] = chunk
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
        parts.append(seg)
        pos += len(seg)
        seams.append(pos)
    return np.concatenate(parts), seams[:-1]


def remap_words(words, keeps, t0, corrections, keep_fillers=False, drop=()):
    """Move word times onto the cut timeline and apply the agent's corrections table."""
    out, spans, acc = [], [], 0.0
    for s, e in keeps:
        spans.append((s / FPS, e / FPS, acc))
        acc += (e - s) / FPS
    for w in words:
        if (not keep_fillers and norm(w["w"]) in FILLERS) or any(a <= (w["s"] + w["e"]) / 2 < b for a, b in drop):
            continue
        # Whisper stretches a word across a neighbouring pause, so place it where most of it survived
        ws, we = w["s"] - t0, w["e"] - t0
        s, e, at = max(spans, key=lambda k: min(we, k[1]) - max(ws, k[0]))
        if spans[0][0] <= we and ws <= spans[-1][1]:  # a short word inside a cut pause was still said: keep it at the seam
            if min(we, e) - max(ws, s) <= 0:
                s, e, at = min(spans, key=lambda k: max(k[0] - we, ws - k[1], 0))
            start = at + min(max(ws, s), e) - s
            out.append({"w": w["w"], "s": start, "e": max(at + min(we, e) - s, start + 0.08)})
    for wrong, right in corrections.items():
        key = [norm(x) for x in wrong.split()]
        i = 0
        while i + len(key) <= len(out):
            if [norm(x["w"]) for x in out[i:i + len(key)]] == key:
                last = out[i + len(key) - 1]
                tail = re.search(r"[.?!,;:]*$", last["w"])[0]
                lead = re.match(r"^[-\"(]*", out[i]["w"])[0]
                out[i:i + len(key)] = [{"w": lead + right + tail, "s": out[i]["s"], "e": last["e"]}]
            i += 1
    return out


def chunks(words):
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= 4 or len(" ".join(x["w"] for x in cur + [w])) > 22
                    or w["s"] - cur[-1]["e"] > 0.5 or re.search(r"[.?!,;:]$", cur[-1]["w"])):
            out.append(cur); cur = []
        cur.append(w)
    return out + [cur] if cur else out


def ass_file(path, words, cy_at, cuts=()):
    """Word-by-word highlighted captions; cy_at(seconds) gives the caption's centre line.

    A caption that runs across a shot change (cuts) is split there, so it can move.
    """
    t = lambda s: f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: C,Arial,78,&H00FFFFFF,&H00FFFFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,7,2,5,110,110,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines, groups = [], chunks([{**w, "w": re.sub(r"[{}\\]", "", w["w"])} for w in words])
    for n, (g, nxt) in enumerate(zip(groups, groups[1:] + [None])):
        end = g[-1]["e"] + 0.35
        if nxt:
            end = min(end, nxt[0]["s"])
        for i, w in enumerate(g):
            s = w["s"] if i else g[0]["s"]
            if n == 0 and i == 0 and s < 0.3:
                s = 0  # the first frame already carries the hook
            e = g[i + 1]["s"] if i + 1 < len(g) else end
            if e - s < 0.01:
                continue
            text = " ".join(("{\\c&H00E5FF&}" + x["w"] + "{\\c&HFFFFFF&}") if j == i else x["w"]
                            for j, x in enumerate(g))
            edges = [s] + [c for c in cuts if s < c < e] + [e]
            for a, b in zip(edges, edges[1:]):
                lines.append(f"Dialogue: 0,{t(a)},{t(b)},C,,0,0,0,,{{\\pos({W // 2},{cy_at(a)})}}{text}")
    Path(path).write_text(head + "\n".join(lines) + "\n")
