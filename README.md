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
| 5 | English–Chinese test on a rented GPU | see below |
| 6 | Package archives, docs | done; publishing waits for the repository |

## English–Chinese test

The whole pipeline was tested on English ↔ Chinese before use on other data (PLAN.md section 6). The results are filled in when the run finishes.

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
REPO=owner/name GITHUB_TOKEN=... TAG=packages-v0.1.0 scripts/publish_packages.sh
REPO=owner/name GITHUB_TOKEN=... scripts/download_packages.sh downloads/   # ONLY=runtime for one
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
data/ runs/ exported/ evals/ dist/   created by the commands, not in version control
```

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
