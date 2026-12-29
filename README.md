# Long video to shorts

A free skill for Claude Code, Codex and Cursor that cuts vertical clips from a webinar, lecture, podcast or interview. It runs on your computer. No upload, no account, no API key.

```bash
npx skills add ChrisWu132/long-video-to-shorts
```

Then say: "Cut three shorts from webinar.mp4. Show me why you picked each one."

## What it does

- Your agent reads the whole transcript and picks moments that open strong, make sense alone and keep the speaker's meaning.
- The script cuts at word ends, removes long pauses, and makes a 1080x1920 clip.
- One person: it follows the face. Two people: one above the other. Slides: the whole slide on top, the speaker below.
- Captions light up word by word, and loudness is set to -14 LUFS.
- You get a contact sheet of every clip and a file of measurements, so bad crops show before you post.

On our Mac, a 39 minute lecture took 5 minutes to transcribe, and six clips took 3 minutes to render.

## What it does not do well yet

This is an early version, tested on two English recordings, six clips.

- Many "um" and "uh" stay in.
- It cannot tell who is talking when two people are on screen.
- Dense slides are hard to read on a phone, and a tiny webcam stays blurry.
- We measured the sound but have not judged it by ear. Listen before you post.

If you want automatic scoring, caption styles and editing in a browser, a paid service such as OpusClip fits better.

## You need

`uv` and an ffmpeg with libass. On macOS: `brew install uv ffmpeg-full`. The first run downloads the Python packages, a Whisper model and a small face detector.

Clips have no music or sound effects. [Video Sound Effects](https://anvolworks.com) adds effects, also free. For music, open a clip on [Sound Check](https://anvolworks.com/sound-check?from=clips): 39 pieces play on it, each cut to its length and quieter under the voice. Listening is free, saving costs $9 once for every clip. On TikTok, Reels and Shorts, the music in the app is free.

MIT. Made by [Anvol, Inc.](https://anvolworks.com) Credits are in [SKILL.md](SKILL.md).
