"""Transcribe English speech files to text on the CPU.

    python transcribe.py recording.wav                      # Parakeet 110M (the default)
    python transcribe.py --model moonshine a.wav b.flac     # Moonshine v2 Small

Reads WAV, FLAC, OGG and MP3, any sample rate, mono or stereo. Prints the text of each
file; with several files, each line starts with the file name and a tab.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

MODELS = Path(__file__).resolve().parent / "models"


def parakeet(threads: int):
    import sherpa_onnx

    d = MODELS / "parakeet-tdt-ctc-110m"
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
        joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
        num_threads=threads, model_type="nemo_transducer", decoding_method="greedy_search")

    def run(audio: np.ndarray, rate: int) -> str:
        stream = rec.create_stream()
        stream.accept_waveform(rate, audio)
        rec.decode_stream(stream)
        return stream.result.text.strip()
    return run


def moonshine(threads: int):  # the Moonshine runtime chooses its own thread count
    from moonshine_voice.moonshine_api import ModelArch
    from moonshine_voice.transcriber import Transcriber

    t = Transcriber(model_path=str(MODELS / "moonshine-v2-small-en"),
                    model_arch=ModelArch.SMALL_STREAMING)

    def run(audio: np.ndarray, rate: int) -> str:
        result = t.transcribe_without_streaming(audio.tolist(), rate)
        return " ".join(line.text.strip() for line in result.lines).strip()
    return run


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python transcribe.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="audio files")
    p.add_argument("--model", choices=("parakeet", "moonshine"), default="parakeet")
    p.add_argument("--threads", type=int, default=4, help="CPU threads (Parakeet only)")
    args = p.parse_args(argv)
    run = (parakeet if args.model == "parakeet" else moonshine)(args.threads)
    for f in args.files:
        audio, rate = sf.read(f, dtype="float32", always_2d=True)
        text = run(np.ascontiguousarray(audio.mean(axis=1)), rate)
        print(f"{f}\t{text}" if len(args.files) > 1 else text, flush=True)


if __name__ == "__main__":
    sys.exit(main())
