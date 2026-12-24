# lightmt guide: train and use your own translator

This guide is for developers who train the translator on their own sentence pairs and then use it on ordinary computers. It goes step by step: what to install, where to put your data, how much data you need, every command, and what to do when something goes wrong.

Everything runs on your own machines. Nothing is downloaded while preparing data, training or translating.

Throughout this guide, **`xx` stands for the code of your language**. You choose the code yourself (2 to 8 lowercase letters) and use it in file names, configs and commands.

## Contents

1. [What you are building](#1-what-you-are-building)
2. [What you need](#2-what-you-need)
3. [Install from the package archives](#3-install-from-the-package-archives)
4. [Folder layout: where everything goes](#4-folder-layout-where-everything-goes)
5. [Your data: what kind and how much](#5-your-data-what-kind-and-how-much)
6. [Step 1: write the language config](#6-step-1-write-the-language-config)
7. [Step 2: prepare the data](#7-step-2-prepare-the-data)
8. [Step 3: train](#8-step-3-train)
9. [Step 4: export](#9-step-4-export)
10. [Step 5: evaluate](#10-step-5-evaluate)
11. [Step 6: translate](#11-step-6-translate)
12. [Translation-only machines](#12-translation-only-machines)
13. [Settings you may change](#13-settings-you-may-change)
14. [Troubleshooting](#14-troubleshooting)
15. [Command cheat sheet](#15-command-cheat-sheet)
16. [Glossary](#16-glossary)

## 1. What you are building

- **One model that translates both ways:** English → xx and xx → English. A tag at the start of the input tells the model which language to write.
- **Trained from zero on your sentence pairs.** No ready-made translation model is used.
- **Training needs an NVIDIA GPU. Translating needs only a CPU:** a typical sentence takes a fraction of a second, and the exported model is about 150 MB at the size your data selects.
- **Your glossary is respected:** terms you list are used in the output, adapted to the sentence (plural endings and so on), or kept letter for letter when you mark them `exact`.

The work has six steps:

```
your sentence pairs ─► 1. config ─► 2. prepare ─► 3. train (GPU) ─► 4. export ─► 5. evaluate
                                                                        │
                                                                        └─► 6. translate (CPU)
```

## 2. What you need

| | Training machine | Translation machine |
| --- | --- | --- |
| System | Linux x86_64 | Linux x86_64 |
| GPU | NVIDIA with 16 GB or more; RTX 30-series, A-series or newer (they support bf16); driver 560 or newer | none |
| Memory (RAM) | 32 GB | 4 GB |
| Disk | 50 GB free, plus your data | 1 GB, plus the model (about 150 MB) |
| CPU | any; more cores make data preparation faster | 4 cores give the speed in section 10 |

Training time for 15–30 million sentence pairs (the large model, 200,000 updates):

| GPU | Time |
| --- | --- |
| RTX 3090 (24 GB) | about 1.5 days (0.6 s per update, measured) |
| A100 (40 GB) | about 15 hours (0.27 s per update, measured) |
| H100 NVL (94 GB) | about 7.5 hours (0.14 s per update, measured) |

Older GPUs without bf16 (T4, V100) also work, in fp32: slower and with more memory (section 8).

## 3. Install from the package archives

There are two package archives:

| Archive | For | Size |
| --- | --- | --- |
| `lightmt-packages` | the training machine: data preparation, GPU training, export, evaluation, translation | about 4 GB |
| `lightmt-runtime` | machines that only translate (no PyTorch, no GPU) | about 0.2 GB |

Each archive installs without internet. It brings its own Python, so nothing else needs to be installed on the machine.

### Training machine

Copy the files of the `lightmt-packages` release (`lightmt-packages.tar.part-*`, `lightmt-packages.tar.sha256`, `HOW-TO-INSTALL.txt`) into one folder on the training machine, then:

```bash
cat lightmt-packages.tar.part-* > lightmt-packages.tar
sha256sum -c lightmt-packages.tar.sha256          # must print: lightmt-packages.tar: OK
tar -xf lightmt-packages.tar
lightmt-packages/install.sh ~/lightmt             # installs into ~/lightmt
cd ~/lightmt && scripts/selftest.sh               # must end with "self-test passed"
source .venv/bin/activate                         # do this in every new terminal
```

The self-test runs all tests and then prepares, trains, exports and translates a tiny toy corpus, with the network cut off. It takes about a minute.

### Check that the GPU is visible

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
```

It must print `True` and the GPU's name. If it prints `False`, see section 14.

### Translation machines

See section 12.

## 4. Folder layout: where everything goes

```
~/lightmt/
├── configs/
│   ├── base.yaml        defaults for every run (leave it as it is)
│   ├── xx.yaml          the template for your language: copy it (step 1)
│   └── zh.yaml          the English–Chinese test configuration (an example)
├── data/
│   ├── raw/             YOUR FILES: sentence pairs, glossary, test set
│   └── enxx/            prepared data, written by step 2
├── runs/enxx/           training output, written by step 3
├── exported/enxx/       the finished translator, written by step 4
├── evals/               scores, written by step 5
├── src/lightmt/         the code
├── scripts/             self-test and package scripts
├── README.md            reference for developers
└── GUIDE.md             this guide
```

You only ever write into `configs/` (your language file) and `data/raw/` (your data).

## 5. Your data: what kind and how much

### Sentence pairs

The model learns from **sentence pairs**: the same sentence in English and in your language.

Put them in two UTF-8 text files with **one sentence per line**. Line 1 of `train.xx` is the translation of line 1 of `train.en`, and so on:

```
data/raw/train.en                         data/raw/train.xx
The meeting starts at nine.               (the same sentence in your language)
Please send the invoice by Friday.        (the same sentence in your language)
```

- The two files must have exactly the same number of lines; preparation stops with an error otherwise.
- A line may also hold a short paragraph, as long as both sides hold the same text.
- One TSV file (`english<TAB>xx`, optionally a third column with a document name) works too; see section 6.
- Several sources can be listed, for example a large general set and a smaller set from your field, with a weight that makes the field set count more.

### How much

The number of pairs decides the quality more than anything else:

| Sentence pairs | Quality from zero | Plain text, both sides |
| --- | --- | --- |
| Under 100,000 | Not usable for general text | under 30 MB |
| 100,000–500,000 | Gist only; acceptable in a narrow field | 30–150 MB |
| 500,000–2 million | Usable, with clear errors | 150–600 MB |
| 2–10 million | Good | 0.6–3 GB |
| Over 10 million | Strong | over 3 GB |

Count your pairs with `wc -l data/raw/train.en`. The model size is chosen from the number of pairs left after cleaning (section 8).

### Quality of the pairs

The cleaning step (step 2) removes empty lines, duplicates, lines in the wrong script and pairs whose lengths do not match. It cannot see whether a translation is *wrong*. Wrong or machine-made translations teach the model wrong translations, so leave out sources you do not trust.

The model also copies the style of the data, punctuation included. If some sources use ASCII commas and others the typographic marks of your language, the output mixes them too; make them consistent in the files before step 2 if that matters to you.

### Development and test sets

- **Development set:** used during training to choose the best snapshot.
- **Test set:** used once at the end for the final score.

By default 2,000 random pairs are held out for each and never trained on. You can supply your own development set instead (section 6). A test set that a person has checked gives the most honest score.

### Glossary

A UTF-8 TSV file, one entry per line: the English term, a tab, the term in your language. Lines starting with `#` are comments.

```
# english term<TAB>xx term[<TAB>exact]
invoice	(the term in your language)
Acme Ltd.	(the company name in your language)	exact
```

- **Normal entries** are used in the output, and the translator may adapt their form to the sentence (for example a plural ending).
- **Entries marked `exact`** always appear letter for letter as written. Use this for names and codes that must never change.
- **Matching the input:** the longest term wins where entries overlap. In languages without spaces a term is found anywhere in the text, exactly as written. In languages with spaces only whole words match, and:
  - normal entries match in any case ("Invoice" or "New York" match "invoice" or "new york"), unless a word of the term has a capital after its first character ("US", "iPhone"): those match only as written, so an entry `US` does not match the word "us";
  - `exact` entries match only as written, except that a lowercase first character may also be a capital (as at the start of a sentence): exact "go" matches "Go", exact "Go" does not match "go".

The glossary is used at translation time (step 6). It is not needed for training: the model learns during training how to use glossary terms in general.

## 6. Step 1: write the language config

Copy the template and edit it:

```bash
cp configs/xx.yaml configs/enxx.yaml
```

Change `xx` to your code everywhere in the file, then set the language rules:

```yaml
lang: xx

languages:
  xx:
    script: "[A-Za-z]"
    min_script_ratio: 0.5
    spaces: true
    sentence_end: ".!?"
    abbreviations: []
    word_forms: true
    bleu_tokenize: 13a

data:
  out_dir: data/enxx
  corpora:
    - {english: data/raw/train.en, other: data/raw/train.xx, weight: 1}

train:
  run_name: enxx
```

What each rule means:

| Setting | What to put |
| --- | --- |
| `script` | The letters of your language as a regular-expression character class. Examples: Latin `"[A-Za-zÀ-ÖØ-öø-ÿ]"`, Cyrillic `"[\u0400-\u04ff]"`, Arabic `"[\u0600-\u06ff]"`, Devanagari `"[\u0900-\u097f]"`, Han `"[\u4e00-\u9fff]"`. Include every range your language uses. |
| `min_script_ratio` | Pairs whose xx side has a smaller share of these letters are dropped (catches untranslated or swapped lines). 0.5 suits most languages. |
| `spaces` | `true` if words are separated by spaces, `false` if not (as in Chinese, Japanese or Thai). |
| `sentence_end` | The characters that end a sentence. Full-width marks such as `。` end a sentence directly; others only before a space. |
| `abbreviations` | Words ending in `.` that do not end a sentence, for example `["Dr.", "No."]`. |
| `word_forms` | `true` if words change form with grammar (endings, cases). Glossary terms then adapt to the sentence, and are found in the output by their beginning. |
| `bleu_tokenize` | `13a` for languages with spaces; `char` for languages without. |

Data settings:

| Setting | What to put |
| --- | --- |
| `corpora` | One line per source: `{english: ..., other: ..., weight: 1}`, or `{tsv: data/raw/pairs.tsv}`. `weight: 2` makes a source count twice; `limit: N` uses only its first N lines. |
| `dev_english`, `dev_other` | Optional: your own development set (two files). |
| `exclude` | Optional: files of sentences that must never be trained on, such as your test set. |

## 7. Step 2: prepare the data

```bash
python -m lightmt.prepare --config configs/base.yaml configs/enxx.yaml
```

It cleans the pairs, removes duplicates, holds out the development and test sets, trains the tokenizer and stores the training data as token IDs. On 16 cores, 14 million pairs took 8 minutes and about 7 GB of memory.

### Read the report before going on

`data/enxx/report.txt` counts every step, for example:

```
  read                                                          14,125,996
  dropped: both sides identical                                    164,997
  dropped: xx side fails the script check                        2,009,949
  dropped: English side fails the script check                       1,063
  dropped: empty side                                                9,928
  after cleaning                                                11,940,059
  dropped: duplicate                                             3,469,070
  dropped: repeats a development, test or benchmark sentence             0
  training pairs before length limits                            8,468,989
  dropped: longer than 250 tokens                                    4,673
  dropped: length ratio far from the median                         17,961
  training pairs                                                 8,446,355
```

What to look for:

- **Many pairs fail the xx script check:** your `script` setting may miss letters of your language. Look at a few dropped lines and add the missing range.
- **Many duplicates:** normal for web-collected data. For your own data it may mean a source was added twice.
- **Many length-ratio drops:** lines may be shifted against each other in one of your sources. Check that line N of one file matches line N of the other.

## 8. Step 3: train

```bash
nohup python -m lightmt.train --config configs/base.yaml configs/enxx.yaml > train.out 2>&1 &
tail -f runs/enxx/train.log          # watch; Ctrl+C stops watching, not training
```

The model size is chosen from the number of training pairs:

| Training pairs | Size | Parameters | Updates | Exported model |
| --- | --- | --- | --- | --- |
| Under 500,000 | small | about 9–11 M | 100,000 | about 10 MB |
| 500,000–5 million | base | about 60 M | 100,000 | about 60 MB |
| Over 5 million | large | about 150 M | 200,000 | about 150 MB |

### GPU memory

Each update learns from about 25,000 target tokens: `train.max_tokens` per batch, times `train.accum` batches. Lower `max_tokens` and raise `accum` by the same factor to use less memory; the result stays the same, and it is only a little slower.

Measured for the large size:

| Setting | GPU memory | Fits |
| --- | --- | --- |
| `max_tokens: 6250, accum: 4` (the default) | about 9 GB | 16 GB GPUs and larger |
| `max_tokens: 12500, accum: 2` | about 16 GB | 24 GB GPUs (RTX 3090, 4090): about 4% faster |
| `max_tokens: 25000, accum: 1` | about 28 GB | 40 GB and larger |

To change it, add the settings to the `train:` section of your config:

```yaml
train:
  run_name: enxx
  max_tokens: 12500
  accum: 2
```

or give them on the command line: `--set train.max_tokens=12500 train.accum=2`.

On GPUs without bf16 (T4, V100) training runs in fp32 and the log says so. It needs about twice the memory, so use the next smaller setting.

You can measure speed and memory for any setting before a long run:

```bash
python -m lightmt.tools.benchmark --size large --max-tokens 6250 --accum 4
```

### Watch progress

Every 100 updates `train.log` shows the training loss (it falls quickly at first, then slowly) and the speed. Every 2,000 updates the model translates part of the development set:

```
eval at 50000: dev loss 2.411, chrF en_xx 52.10, xx_en 55.32 (best 53.71)
```

**chrF** is the main score (0–100, higher is better). It matches the output against the reference character by character. Scores for each evaluation are also in `runs/enxx/metrics.jsonl`.

### Stop and resume

Stop with `pkill -f "[l]ightmt.train"`. To continue, run the same training command again. It continues from `runs/enxx/last.pt`, the state saved at the last evaluation, with the same data order as an uninterrupted run; only the updates since that evaluation are repeated.

A resumed run keeps the settings it started with, except five you may change: `train.max_tokens` and `train.accum` (for example after running out of GPU memory), `train.num_workers`, `train.max_updates` and `train.patience`. These five take the values of the resume command, so resume with the same command you started with, plus `--set` for what you want to change. The log lists each change, and every other setting that differs and is ignored; to change those, start a new run with a new `train.run_name`.

To train longer than planned, run the same command again with a higher `--set train.max_updates=...`. If the early stop ended the run, raise `train.patience` as well.

### When is it done

Training stops after its updates, or earlier if the development chrF has not improved for 10 evaluations (20,000 updates). It then writes `runs/enxx/final.pt`: the better (on the development set) of the best snapshot and the average of the last five snapshots. Averaging usually adds a little quality.

`final.pt` holds everything the next steps need: the weights, the tokenizer and the language rules.

## 9. Step 4: export

```bash
python -m lightmt.export --checkpoint runs/enxx/final.pt --out exported/enxx
```

This writes the translator for CPU use: the CTranslate2 model with 8-bit weights, the tokenizer (`sentencepiece.model`) and `settings.json`. Before writing anything, the export checks itself against the trained model. If they translate differently it stops with an error, and an earlier export in the folder is left as it was. Add `--check-english data/enxx/dev.en --check-other data/enxx/dev.xx` to compare whole sentence files as well; it reports how many sentences differ.

`exported/enxx/` is all a translation machine needs: copy the folder.

## 10. Step 5: evaluate

On the test set held out in step 2:

```bash
python -m lightmt.evaluate --model exported/enxx \
    --english data/enxx/test.en --other data/enxx/test.xx \
    --out evals/enxx --glossary-test 500 --speed 200
```

In `evals/enxx/`:

- `scores.json`: chrF and BLEU for each direction, the glossary hit rate and the speed.
- `hyp.xx`, `hyp.en`: the translations.
- `worst.to_xx.txt`, `worst.to_en.txt`: the 20 worst sentences for each direction, with source, reference and output. **Read them.** They show the typical errors better than any score.

How to read the scores:

- **chrF** (0–100): the main score. It suits every language, because it works on characters.
- **BLEU** (0–100): the classic score, based on words. It is lower than chrF and harsh on languages with many word forms.
- **Glossary hit rate:** how often a required term appears in the output, with and without passing it to the translator.
- **Speed:** seconds per sentence of 20–30 words at the 50th and 95th percentile, one sentence at a time with 4 threads, plus sentences per second in batches. On a Ryzen 5 3600 the large model took 0.16–0.21 s per sentence at the 50th percentile and translated 12–14 sentences per second in batches (README, English–Chinese test).

Compare scores only on the same test set. Numbers from other test sets or other systems are not comparable.

## 11. Step 6: translate

### Command line

```bash
python -m lightmt.translate --model exported/enxx --to xx < input.txt > output.txt
python -m lightmt.translate --model exported/enxx --to en --glossary data/raw/glossary.tsv \
    --input letter.xx.txt --output letter.en.txt
```

Lines and empty lines are kept exactly. Warnings go to the screen (standard error), each with its line number.

### From Python

```python
from lightmt.translate import Translator

t = Translator("exported/enxx", glossary="data/raw/glossary.tsv")   # load once, reuse
print(t.translate("Please send the invoice by Friday.", to="xx"))

result = t.translate_with_report("Text to check.", to="xx")
print(result.text, result.warnings)

outputs = t.translate_many(["First text.", "Second text."], to="en")   # faster for many texts
```

`Translator(..., threads=4, beam_size=4)`: more threads make translation faster on bigger CPUs. A beam size of 1 is faster still, with slightly lower quality.

### What the translator does for you

- Splits text into lines, sentences and, for very long sentences, clauses. Then it joins the translations back in the same layout.
- Keeps URLs, e-mail addresses and `exact` glossary terms unchanged by passing them as placeholders.
- Warns when:
  - numbers written in digits differ between input and output (a number written as a word on one side and in digits on the other, such as "nine" and "9", also gives this warning: check it, it is often fine);
  - a glossary term is missing from the output;
  - a URL or placeholder was lost;
  - an output reached the length limit;
  - the input already looks like the target language.

## 12. Translation-only machines

A machine that only translates needs neither a GPU nor PyTorch. Install the `lightmt-runtime` archive:

```bash
cat lightmt-runtime.tar.part-* > lightmt-runtime.tar
sha256sum -c lightmt-runtime.tar.sha256           # must print: lightmt-runtime.tar: OK
tar -xf lightmt-runtime.tar
lightmt-runtime/install.sh ~/lightmt-runtime
cd ~/lightmt-runtime && ./runtime_selftest.sh     # must end with "runtime self-test passed"
```

Copy your `exported/enxx` folder into `~/lightmt-runtime/exported/` and translate as in step 6:

```bash
cd ~/lightmt-runtime && source .venv/bin/activate
python -m lightmt.translate --model exported/enxx --to xx < input.txt
```

## 13. Settings you may change

| Setting | Default | When to change |
| --- | --- | --- |
| `model.size` | `auto` | Force `small`, `base` or `large`. For example, use `base` for faster translation, at some cost in quality. |
| `train.max_tokens`, `train.accum` | 6250, 4 | GPU memory (section 8) |
| `train.max_updates` | 0 (by size) | Train longer or shorter |
| `train.eval_every` | 2000 | How often to evaluate and save snapshots |
| `train.patience` | 10 | Evaluations without improvement before stopping |
| `data.dev_size`, `data.test_size` | 2000, 2000 | Size of the held-out sets |
| `data.max_tokens` | 250 | Longer training sentences are dropped |
| `data.vocab_size` | 0 (by data) | Tokenizer size: 8k, 16k or 32k pieces by data size |
| `terms.fraction` | 0.15 | Share of training examples with glossary terms |
| `corpora[].weight` | 1 | Make a source count more |

Settings go into your config file, or on the command line with `--set name=value`.

## 14. Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `different numbers of lines` | Your two files do not match line by line. Check for a missing or extra line in one of them. |
| Most pairs fail the script check | The `script` setting does not cover your letters (section 6). |
| `CUDA out of memory` | Lower `train.max_tokens` and raise `train.accum` (section 8); a resumed run takes the new values. |
| `torch.cuda.is_available()` is `False` | The NVIDIA driver is missing or older than 560: check with `nvidia-smi`. |
| `this GPU has no native bf16` in the log | An older GPU: training runs in fp32, slower and with more memory. |
| Training stopped (crash, power cut) | Run the same training command again: it resumes from `last.pt`. |
| The development chrF stays near 0 for many evaluations | The data is too small or misaligned. Read the data report and some pairs. |
| Output repeats words or stops early | Typical of too little training or data. Check the speed of improvement in `metrics.jsonl` and the worst sentences. |
| `glossary term not used` warnings | The term was not used. It may not fit the sentence, or the source term was not found as a whole word. |
| `the float32 export translates differently` | Report it: the export check failed, and nothing was written. |

## 15. Command cheat sheet

```bash
source .venv/bin/activate
python -m lightmt.prepare  --config configs/base.yaml configs/enxx.yaml
nohup python -m lightmt.train --config configs/base.yaml configs/enxx.yaml > train.out 2>&1 &
tail -f runs/enxx/train.log
python -m lightmt.export   --checkpoint runs/enxx/final.pt --out exported/enxx
python -m lightmt.evaluate --model exported/enxx --english data/enxx/test.en \
    --other data/enxx/test.xx --out evals/enxx --glossary-test 500 --speed 200
python -m lightmt.translate --model exported/enxx --to xx < in.txt > out.txt
python -m lightmt.tools.benchmark --size large --max-tokens 6250 --accum 4
```

## 16. Glossary

| Term | Meaning |
| --- | --- |
| Sentence pair | A sentence and its translation |
| Token | A piece of a word; the model reads and writes tokens |
| Tokenizer (SentencePiece) | Splits text into tokens; trained on your data in step 2 |
| Update | One learning step, from about 25,000 target tokens |
| Batch | A group of sentences processed together on the GPU |
| Snapshot | The model's weights saved at an evaluation |
| Development set | Held-out pairs that choose the best snapshot |
| Test set | Held-out pairs for the final score |
| chrF | Main quality score (0–100): character overlap with a reference translation |
| BLEU | Classic quality score (0–100): word overlap with a reference translation |
| Beam size | How many candidate translations the translator keeps while writing; 4 is a good balance |
| bf16 | A number format for fast GPU training (RTX 30-series and newer) |
| CTranslate2 | The engine that runs the exported model fast on a CPU |
| Placeholder | A token such as `<ph1>` that stands in for a URL or an exact term during translation |
