# lightmt

A lightweight translator between English and one other language, in both directions, trained from zero on your own sentence pairs. Training runs on an NVIDIA GPU; translation runs on an ordinary CPU through CTranslate2.

It is a backend library and a command-line tool, with no user interface. `xx` stands for the code of the other language throughout; you choose it in the config. Step-by-step instructions for training your own model are in [GUIDE.md](GUIDE.md); the design and its reasons are in [PLAN.md](PLAN.md).

## Runs locally

Everything runs on your own machines. Preparing data, training, exporting and translating download nothing: the tokenizer, the model and all settings travel in files. The package archives install without internet, including Python itself. The only steps that need internet are building the archives and the English–Chinese development test.

## Status

| Phase | Work | State |
| --- | --- | --- |
| 0 | Project setup, configs, tests | done |
| 1 | Data preparation, cleaning report, tokenizer | done |
| 2 | Model and training loop | done |
| 3 | CTranslate2 export, Python API, command line | done |
| 4 | Glossary and placeholders | done |
| 5 | English–Chinese test on a rented GPU | done; 5 of 6 pass criteria met, the reading check only into English (below) |
| 6 | Package archives, docs | done; publishing waits for the repository |

## English–Chinese test

The whole pipeline was tested on English ↔ Chinese before use on other data (PLAN.md section 6). The test used the large size, trained from zero on 8.4 million cleaned pairs (UN Parallel Corpus, ParaCrawl, News Commentary) for 100,000 updates. It was scored on FLORES-200 devtest: 1,012 sentences of general text, never used in training.

| | English → Chinese, chrF / BLEU | Chinese → English, chrF / BLEU |
| --- | --- | --- |
| This model, 8-bit (the exported form) | 30.4 / 33.6 | 54.1 / 23.0 |
| This model, float32 | 30.5 / 33.7 | 54.1 / 23.2 |
| OPUS-MT, the public yardstick | 30.2 / 33.1 | 53.6 / 23.2 |
| This model on its own held-out test set (2,000 pairs from the training sources) | 42.8 / 46.2 | 63.5 / 39.5 |

Pass criteria, fixed before the run:

| | Criterion | Result |
| --- | --- | --- |
| 1 | 100,000 updates without errors | met, including the move from an A100 to an H100 at update 22,000 |
| 2 | chrF at least 0.75 × OPUS-MT's | met: 1.01 × in both directions |
| 3 | float32 export translates exactly as PyTorch; 8-bit within 0.5 of float32 | met: all 1,994 development sentences identical; 8-bit is lower by at most 0.07 chrF and 0.13 BLEU |
| 4 | Glossary hit rate of at least 90% with marks, clearly above without | met: 93.6% in both directions with marks; without, 34.0% into Chinese and 49.6% into English |
| 5 | Speed at the 50th percentile: under 0.3 s for the large size, under 0.2 s for the default size | met: see the speed table below |
| 6 | At least 40 of 50 random devtest translations understandable and faithful, in each direction | **met into English (40 of 50), not met into Chinese (33 of 50).** Read by Claude, the AI that built this project, not by a native speaker. The same 50 sentences from OPUS-MT, read the same way: 41 of 50 into Chinese. |

What the reading shows: the scores equal the yardstick's, yet into Chinese more rare words get the wrong sense (names, technical terms, animal names), and a few sentences come out garbled. Development chrF stopped rising around update 70,000 (28.5 into Chinese, 53.9 into English), so more updates on the same data would add little; more varied data would help more. The punctuation style follows the training data: much of the Chinese training text uses ASCII commas, so the output does too.

Speed on the reference CPU (Ryzen 5 3600, 4 threads, beam 4), one 20–30-word sentence at a time, tokenization included, with the machine otherwise lightly loaded:

| Model | Size on disk | 50th percentile | 95th percentile | Many sentences at once |
| --- | --- | --- | --- | --- |
| Large, trained, English → Chinese | 153 MB | 0.16 s | 0.25 s | 14.4 sentences/s |
| Large, trained, Chinese → English | 153 MB | 0.21 s | 0.31 s | 11.9 sentences/s |
| Default size, random weights, 35 input and 40 output tokens | 63 MB | 0.11 s | 0.14 s | |

Cost of the test: $12.43 of rented GPU time (benchmarks on an RTX 3090; updates 0–22,000 on an A100; updates 22,000–100,000 on an H100 in 2.96 hours).

## Setup (needs internet once)

```bash
uv sync --extra cpu      # development machine (CPU PyTorch)
uv sync --extra cu126    # GPU machine (CUDA 12.6 PyTorch; NVIDIA driver 560 or newer)
uv run pytest -q         # about a minute on a CPU
```

Python 3.12, PyTorch 2.14.1, CTranslate2 4.9.4, SentencePiece 0.2.3, sacreBLEU 2.6.0 (all pinned in `uv.lock`).

## Package archives

| Archive | Contents | Size | Self-test |
| --- | --- | --- | --- |
| `lightmt-packages` | Python 3.12, uv, every wheel (CUDA 12.6 PyTorch included), the project | about 4 GB | `scripts/selftest.sh` |
| `lightmt-runtime` | Python 3.12, uv, CTranslate2, SentencePiece, NumPy, PyYAML, lightmt; a toy self-test model | about 0.2 GB | `./runtime_selftest.sh` |

Both self-tests cut the network (a private network namespace via `unshare`, or an unreachable proxy where that is not allowed) and must pass without it. Installing them is described in GUIDE.md section 3 and section 12.

### Building and publishing

On an online Linux x86_64 machine, from a clean commit:

```bash
scripts/build_packages.sh      # -> dist/lightmt-packages
scripts/build_runtime.sh       # -> dist/lightmt-runtime (needs uv sync --extra cpu)
REPO=rostyslavmykytiuk1/translator GITHUB_TOKEN=... TAG=packages-v0.1.0 scripts/publish_packages.sh
REPO=rostyslavmykytiuk1/translator GITHUB_TOKEN=... scripts/download_packages.sh downloads/   # ONLY=runtime for one
```

Publishing packs each folder into a tar file, splits it into parts under 2 GB and uploads the parts, their SHA-256 checksums and `HOW-TO-INSTALL.txt` to one release. A re-publish under the same tag replaces every file. Both build scripts refuse uncommitted changes (`ALLOW_DIRTY=1` for a test build) and check that the lightmt wheel holds every source module.

## Design

| Part | Choice |
| --- | --- |
| Tokenizer | SentencePiece unigram, one vocabulary for both languages: identity normalization (full-width punctuation kept), byte fallback (no unknown characters), digits split, the tags, `<term>` and `<ph1>`–`<ph9>` as single tokens |
| Directions | One model; the source starts with `<2xx>` or `<2en>` (Johnson et al. 2017); every pair trains both directions |
| Model | Transformer encoder–decoder, pre-norm with final layer norms, ReLU, sinusoidal positions, embeddings scaled by √width and shared by encoder, decoder and output layer; deep encoder and shallow decoder (Kasai et al. 2021) |
| Training | AdamW (0.9, 0.98), 4,000 warm-up updates to 5e-4, inverse-square-root decay, label smoothing 0.1, about 25,000 target tokens per update, bf16 where the GPU supports it, early stop on development chrF, average of the last 5 snapshots |
| Glossary | Training appends random phrases of the reference after `<term>` to 15% of the sources; in languages with word forms some lose their last letters, so terms adapt (Jon et al. 2021). `exact` entries travel as placeholders |
| Placeholders | Training pairs with a name or code on both sides (10% of them) get it replaced by the same `<phN>`, so the model copies placeholders; URLs, e-mail addresses and exact terms use them at translation time |
| Inference | CTranslate2 with 8-bit weights and beam search 4; our own converter fills its `TransformerSpec` (checked against PyTorch: log-probabilities within 1e-4, identical greedy tokens) |
| Scores | sacreBLEU chrF and BLEU, signatures saved; BLEU tokenizer per language |

Model sizes, chosen from the number of training pairs after cleaning:

| Training pairs | Size | Layers (enc / dec) | Width / feed-forward | Vocabulary | Parameters | Updates |
| --- | --- | --- | --- | --- | --- | --- |
| Under 500k | small | 6 / 2 | 256 / 1024 | 8k (16k from 200k) | about 9–11 M | 100,000 |
| 500k–5M | base | 10 / 3 | 512 / 2048 | 32k | about 60 M | 100,000 |
| Over 5M | large | 12 / 4 | 768 / 3072 | 32k | about 147 M | 200,000 |

### Speed and memory, measured (large size)

| GPU | Batch setting | Seconds per update | Peak GPU memory | 200,000 updates |
| --- | --- | --- | --- | --- |
| RTX 3090 24 GB | `max_tokens 6250, accum 4` (default) | 0.61 | 9.1 GB | about 34 h |
| RTX 3090 24 GB | `max_tokens 12500, accum 2` | 0.58 | 15.5 GB | about 32 h |
| A100 PCIe 40 GB | `max_tokens 12500, accum 2` | 0.27 (real data) | 16.6 GB | about 15 h |
| A100 PCIe 40 GB | `max_tokens 25000, accum 1` | 0.25 | 27.8 GB | about 14 h |
| H100 NVL 94 GB | `max_tokens 12500, accum 2` | 0.14 (real data) | 15.6 GB (benchmark) | about 7.5 h |

The base size takes 0.32 s per update on the RTX 3090 (5.9 GB), about 9 h for its 100,000 updates. `python -m lightmt.tools.benchmark` measures any setting on your GPU.

## Commands

```bash
python -m lightmt.prepare   --config configs/base.yaml configs/xx.yaml
python -m lightmt.train     --config configs/base.yaml configs/xx.yaml [--set train.accum=8 ...]
python -m lightmt.export    --checkpoint runs/enxx/final.pt --out exported/enxx
python -m lightmt.evaluate  --model exported/enxx --english test.en --other test.xx --out evals/enxx
python -m lightmt.translate --model exported/enxx --to xx [--glossary g.tsv] < in.txt > out.txt
```

Each command's `--help` lists its options. The Python API:

```python
from lightmt.translate import Translator
t = Translator("exported/enxx", glossary="glossary.tsv", threads=4)
t.translate("Hello, world.", to="xx")
t.translate_with_report(text, to="en")      # .text and .warnings
t.translate_many(texts, to="xx")            # batched, faster for many texts
```

`lightmt.translate` imports only CTranslate2, SentencePiece and the standard library, so it runs from the runtime archive.

## Layout

```
configs/      base.yaml (defaults), xx.yaml (template for a language), zh.yaml (the Chinese test)
src/lightmt/  config, text (cleaning, sentences, placeholders), tokenizer, prepare, data (batches,
              glossary terms), model, train, export, translate, glossary, evaluate
src/lightmt/tools/  vast (rented-GPU helper with spending guards), benchmark, toy (test corpus)
scripts/      package build, install, publish, download and self-test scripts; the Chinese
              test (get_test_data.sh, chinese_test.sh, yardstick_opus_mt.py)
tests/        pytest suite, CPU only
speech/       English speech-to-text package (two public models; see speech/README.md)
data/ runs/ exported/ evals/ dist/   created by the commands, not in version control
```

## Speech to text (English)

`speech/` packages two public English speech-to-text models for the CPU, released as `speech-to-text-v0.1.0`: Parakeet TDT-CTC 110M (NVIDIA, CC BY 4.0) for recordings and files, and Moonshine v2 Small (MIT) for live speech. [speech/README.md](speech/README.md) has the comparison table, the install steps and the credits.

## Licences

Every component shipped allows commercial use, as their package metadata states:
- PyTorch: Apache 2.0, BSD and MIT parts.
- CTranslate2: MIT. Its wheel includes Intel MKL under the Intel Simplified Software License, and libgomp under the GPL with the runtime-library exception.
- SentencePiece, sacreBLEU and regex: Apache 2.0.
- NumPy, OmegaConf, lxml, portalocker, NetworkX, SymPy and Jinja2: BSD.
- PyYAML, tabulate, pytest, ruff, filelock and setuptools: MIT.
- tqdm: MIT and MPL 2.0.

The NVIDIA CUDA libraries inside the training archive come under NVIDIA's own licence. Read it before passing the archive on outside your organization. The project's own code has no licence file yet.

The English–Chinese test data and the OPUS-MT yardstick models are used only on the rented test machine and are never shipped.
