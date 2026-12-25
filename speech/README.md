# Speech to text (English)

Two small English speech-to-text models, ready to run on a CPU with no internet and no PyTorch. Neither is trained by this project: both are public models, packaged here with their runtimes.

| | Parakeet TDT-CTC 110M (NVIDIA) | Moonshine v2 Small (Moonshine AI) |
| --- | --- | --- |
| Error rate (published average over 8 English test sets; lower is better) | **7.5%** | 7.8% |
| Punctuation and capitals | yes, finished text | yes |
| Long audio | **up to 20 minutes in one pass** | built for short live chunks |
| Live speech (words appear as you talk) | no | **yes, low delay** |
| Running on a CPU | sherpa-onnx runtime, 8-bit | **official Moonshine runtime**, 8-bit |
| Licence | CC BY 4.0: commercial use allowed, credit NVIDIA | MIT |
| Size in this package | 131 MB | 136 MB |
| One 7.4-second sentence on a Ryzen 5 3600 | 0.18 s (4 threads) | 0.59 s (its own thread count) |

- **Recordings, files, meetings, calls:** use Parakeet (the default).
- **Live captions, voice commands:** use Moonshine.

The error rates come from the model publishers (the Open ASR Leaderboard test sets) and were not measured again here. Your own audio (microphone, noise, accents, names) can give higher error rates, so try a few of your recordings first.

## Install

From the release `speech-to-text-v0.1.0`, put `speech-to-text.tar.part-*` and `speech-to-text.tar.sha256` into one folder, then:

```bash
cat speech-to-text.tar.part-* > speech-to-text.tar
sha256sum -c speech-to-text.tar.sha256        # must print: speech-to-text.tar: OK
tar -xf speech-to-text.tar
speech-to-text/install.sh ~/speech-to-text    # ends with "speech-to-text check passed"
```

The installer brings its own Python and checks both models on a sample sentence.

## Use

```bash
cd ~/speech-to-text
.venv/bin/python transcribe.py recording.wav                    # Parakeet
.venv/bin/python transcribe.py --model moonshine a.wav b.flac   # Moonshine
```

It reads WAV, FLAC, OGG and MP3 at any sample rate. With several files, each output line starts with the file name and a tab. Other formats can be converted first, for example with `ffmpeg -i in.m4a out.wav`.

From Python, `transcribe.py` shows the few lines needed for each model (`parakeet()` and `moonshine()`).

## Credits and licences

See `licenses/NOTICE.txt`. If you ship Parakeet in a product, credit NVIDIA (CC BY 4.0).

## Building the package

On an online Linux x86_64 machine, from a clean commit: `speech/build.sh` writes `dist/speech-to-text`.
