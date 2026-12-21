# Live Subtitles

Real-time Chinese subtitles for whatever English is playing on your Windows PC: Twitch, YouTube, videos, games.

It captures the system's audio output directly, so there is no microphone and no virtual audio cable. Speech recognition and translation both run on your own machine.

## Demo

https://github.com/user-attachments/assets/8e53ac7d-0075-40a0-8c6c-be6b72e5cf5b

56 s, with sound ([file](docs/demo.mp4)). A real run with the default small translation model and a pasted YouTube URL: playing, jumping back 5 s, pausing, and switching to the original text and back. The playback was scripted, and the app's output was laid over the same footage afterwards with its original timing. Footage: [NASA](https://www.youtube.com/watch?v=tBVUTFPate0). NASA does not endorse this project.

## What it does

- **Floating subtitles** that stay on top of other windows. Drag to move, pull the left or right edge to resize, or lock them so clicks pass through.
- **Listens ahead.** Paste a YouTube or Twitch URL and keep watching in your browser as usual. The app fetches the audio itself, translates it in advance, then finds your position by matching the sound your PC is playing. Subtitles line up with the speech. After a jump of a few seconds it is back in sync in about 1 s (median of 40 test jumps), and when you pause, the subtitles stop with the video instead of running on to the next line.
- **Works without a URL too.** It then just listens, and a translated sentence appears roughly 0.6–0.7 s after the speaker finishes (RTX 4070 Ti, two test clips).
- **Full sentences or as spoken.** Show each sentence once it is final, or let it grow while the speaker is still talking. Words already shown stay put until the sentence is final.
- **Show both languages, only the translation, or only the original**, and switch at any time without a reload. Translation keeps running in the background, so every line already has its Chinese when you switch back.
- **Glossary and topic.** Add names and slang to `glossary.txt`, and say what you're watching, to help the local model choose the right words.
- **Interface in English or Chinese**, switchable in Settings. Subtitles can also be translated to Japanese or Korean.

## Quick start

You need:

- Windows 10 or 11
- [Python 3.11](https://www.python.org/downloads/release/python-3119/)
- An NVIDIA GPU with about 6 GB of free video memory and a recent driver
- For URLs: [ffmpeg](https://ffmpeg.org/download.html) on your PATH, plus [Node.js](https://nodejs.org) for YouTube

```bat
git clone https://github.com/sugarplumferry/live-subtitles.git
cd live-subtitles
.\start.cmd
```

The first run downloads about 7 GB in total: Python packages, llama.cpp, the translation model, and the speech model when you first press **Start**. After that, double-click `start.cmd`, press **Start** and play something in English.

Only tested on one PC so far (RTX 4070 Ti, Windows 11). If video memory runs short, translation moves to the CPU at about 2 s per sentence. That is fine with a URL, slow without one.

## Settings

![Settings panel](docs/settings.png)

| Setting | Notes |
|---|---|
| Audio source | Follows the system output. Pick a specific device to keep Discord or game sound out. |
| Quality | **Auto** uses the largest local model that fits in video memory. **Google (online)** sends the text to Google, and falls back to the local model if Google blocks you. |
| What you're watching | A game or streamer name. Applies immediately. |
| Edit glossary | Local models only. Press Stop, then Start, to apply. |

### A better translation model

With about 8 GB of free video memory you can use the 7B model. Download it into `models/` and restart; **Auto** picks it up.

```bat
curl -L -o models\Hy-MT3-7B-IQ2.gguf https://huggingface.co/tencent/Hy-MT3-7B-GGUF/resolve/main/Hy-MT3-7B-IQ2.gguf
```

| Model | Per sentence | Video memory |
|---|---|---|
| Hy-MT3-1.8B-Q8_0 (default) | about 0.08 s | about 2.3 GB |
| Hy-MT3-7B-IQ2 | about 0.12 s | about 4.5 GB |

Speech recognition needs about 3 GB on top of that.

## Limits

- It only understands English speech.
- Listening ahead works at 1× speed only. On a live stream you need to be about 8 s or more behind live; the app tells you when you are too close.
- Games in exclusive fullscreen cover the subtitles. Use borderless windowed mode.
- If a URL stops working, update yt-dlp: `.venv\Scripts\python -m pip install -U "yt-dlp[default]"`

## How it works

```
system audio ─ WASAPI loopback ─ Silero VAD ─ Parakeet TDT 0.6B ─ sentence cutting ─ Hy-MT3 (llama.cpp) ─ subtitles
```

With a URL, the same recognition and translation run on the downloaded audio up to 60 s ahead, and the loopback audio is only used to find the playback position by cross-correlation.

| File | Role |
|---|---|
| `engine.py` | Capture, recognition, sentence cutting |
| `translate.py` | Local and Google translation |
| `ahead.py` | Listening ahead and position matching |
| `app.py`, `overlay.py`, `widgets.py` | Main window, floating subtitles, styling |
| `i18n.py` | Interface text in Chinese and English |

```bat
.venv\Scripts\python tests\test_core.py
.venv\Scripts\python replay.py clip.wav --seconds 120
```

The second command replays a recording at real speed and reports the delay.

## Credits

[Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (NVIDIA), [onnx-asr](https://github.com/istupakov/onnx-asr), [Silero VAD](https://github.com/snakers4/silero-vad), [Hy-MT3](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) (Tencent), [llama.cpp](https://github.com/ggml-org/llama.cpp), [yt-dlp](https://github.com/yt-dlp/yt-dlp), [OpenCC](https://github.com/BYVoid/OpenCC). Models and binaries are downloaded from their own sources and keep their own licenses.
