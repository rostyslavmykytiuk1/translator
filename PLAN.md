# Translator: design and development plan

A text translator between English and one other language (written `xx` here), trained from zero on your own sentence pairs and run on an ordinary CPU, with nothing downloaded at run time. One model translates both ways. It is developed and tested on English ↔ Chinese; the real model is trained by you on your own data.

Status: plan, revised after an independent review and after your answers, 2026-12-24. Nothing is built yet.

## 1. Requirements

| Requirement | Decision |
| --- | --- |
| Task | Text to text, English → xx and xx → English, one model |
| Starting point | From zero: no pretrained translation model or weights in the product |
| Use | Commercial: every library and tool shipped must allow commercial use |
| Training | Your own NVIDIA GPU (16 GB or more), like the TTS |
| Use of the finished model | CPU, as fast as practical, nothing downloaded |
| Inputs | Sentences and longer text; your glossary of fixed terms must be respected |
| Delivery | Backend library and command-line tool, no UI; package archives; README and GUIDE; private repository |
| Development language pair | English ↔ Chinese only; xx never appears in code, docs or data here |

## 2. How much data a from-zero model needs

The amount of parallel data (the same sentence in both languages) decides quality more than anything else. Rough guidance for a language pair as distant as English and Chinese, one pair ≈ 15–25 words per side:

| Sentence pairs | What to expect from a model trained from zero | Plain text, both sides (about 0.3 KB per pair) |
| --- | --- | --- |
| Under 100k | Not usable for general text; usable only in a narrow field with repetitive wording | Under 30 MB |
| 100k–500k | Gist only; acceptable in a narrow, consistent field | 30–150 MB |
| 500k–2M | Usable general translation with clear errors | 150–600 MB |
| 2M–10M | Good general translation | 0.6–3 GB |
| Over 10M | Strong; large public systems train on tens of millions of pairs | Over 3 GB |

Two research results behind this:

- Neural translation has a steep learning curve: with only a few million words (roughly 100k–200k pairs) a 2017-style system could not "get off the ground", but it overtook older methods as data grew ([Koehn and Knowles 2017](https://aclanthology.org/W17-3204/)).
- With settings tuned for small data (a smaller model, more dropout, a smaller vocabulary), neural translation works with far less data than that claimed, though the quality stays modest ([Sennrich and Zhang 2019](https://aclanthology.org/P19-1021/)).

Text in your field is worth several times as many general pairs, so several files can be mixed with weights (4.1). Back-translation (single-language text turned into extra pairs by the model itself) helps mainly below a few million pairs, so it is left out.

**Your data:** about 3 GB per side of matching sentences. At 20–25 words per sentence that is roughly 15–30 million pairs (the data report counts them exactly): the strongest row, so the largest model size is used (section 5).

## 3. Design overview

```
your text ─► lines ─► normalize ─► URLs, e-mails protected ─► sentences (clauses if long)
                                                                                  │
                    placeholders for URLs, e-mails and exact glossary terms; other terms appended
                                                                                  │
                                       SentencePiece tokens + target tag <2en> or <2xx>
                                                                                  ▼
                        Transformer encoder–decoder (one model, both directions), beam search
                                                                                  ▼
translated text ◄─ lines rejoined ◄─ sentences joined ◄─ placeholders restored ◄─ detokenize
```

- **Tokenizer: SentencePiece**, one shared vocabulary for both languages, trained on your data. It needs no word boundaries or language rules, so it handles any script, including languages written without spaces. Text keeps its capitals and punctuation, including full-width punctuation.
- **One model for both directions:** a tag such as `<2en>` or `<2xx>` at the start of the input says which language to produce, the method of Google's multilingual system ([Johnson et al. 2017](https://aclanthology.org/Q17-1024/)). Each real sentence pair trains both directions.
- **Model: Transformer encoder–decoder** ([Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)) with a deep encoder and a shallow decoder. The encoder runs once per sentence, the decoder once per output token, so moving layers from the decoder to the encoder makes translation much faster at nearly the same quality ([Kasai et al. 2021](https://arxiv.org/abs/2006.10369)). A one-layer decoder loses quality when one model writes more than one language, so the default keeps three decoder layers.
- **Fast CPU inference: CTranslate2**, an engine built for this kind of model, with 8-bit weights and batched beam search. Our own converter fills its model description with our trained weights, which its documentation supports ([CTranslate2 conversion guide](https://opennmt.net/CTranslate2/conversion.html)). PyTorch keeps only greedy decoding, for development scores and for checking that the converted model computes the same thing; beam search exists only in CTranslate2, so there are not two beam searches that must agree.
- **Glossary terms:** taught at training time by appending the required target words to the source sentence after a `<term>` mark, so the model learns to use them in its output. The training terms are random phrases taken from the reference translation, so no word aligner is needed; training with base forms of the words teaches the model to adapt a term's form to the sentence ([Jon et al. 2021](https://aclanthology.org/2021.acl-long.311/); the related inline method is [Dinu et al. 2019](https://aclanthology.org/P19-1294/)). Training-time terms add no translation time. At translation time your glossary terms found in the input are appended the same way, and a report flags any term missing from the output.

Code written by us, as in the TTS, for full control and few dependencies: PyTorch for training; SentencePiece, CTranslate2 and NumPy at run time; sacreBLEU for scores. Licences: Apache 2.0, MIT and BSD, plus two components inside the CTranslate2 package, libgomp (GPL with the runtime-library exception) and Intel MKL (Intel Simplified Software License); all allow commercial use.

## 4. Components

### 4.1 Data preparation

Input: line-aligned pairs, either one TSV file (`english<TAB>xx`) or two files with one sentence per line. Several files can be mixed with weights, for example to give your field's data more weight. Document IDs are optional (a third column).

Order of work, each step counted in a report like the TTS data report:

1. **Basic cleaning:** Unicode NFC, whitespace tidied, casing kept; empty pairs and pairs identical on both sides dropped.
2. **Deduplication on each side separately,** on a normalized key (lowercased, digits and punctuation removed), so near-identical boilerplate does not repeat.
3. **Held-out sets:** development and test sets (2,000 pairs each by default) split by document where IDs exist, otherwise at random; any training sentence matching a development, test or benchmark sentence on either side is dropped.
4. **Script check,** configured per language rather than built in: for example "the Chinese side must be at least half Chinese characters". Catches swapped or untranslated lines without language-specific code.
5. **Tokenizer training** (4.2), then **length limits in tokens** (over 250 dropped) and a **length-ratio limit relative to the corpus median**, because English is 3–4 times longer than Chinese in characters.

Built for tens of millions of pairs: files are read as a stream, deduplication keeps 64-bit hashes instead of sentences, and the tokenized data is stored as memory-mapped arrays of token IDs, so training never loads the text into memory. Memory use and preparation time are measured in the Chinese test.

### 4.2 Tokenizer

SentencePiece unigram model with:

- `normalization_rule_name=identity`: our NFC step normalizes; the default rule would turn full-width punctuation such as `，` into ASCII.
- `byte_fallback=true` and character coverage 0.9995, so rare characters become bytes instead of `<unk>`.
- `split_digits=true`, so numbers are copied digit by digit.
- The target tags, the glossary marks and the placeholders as user-defined symbols; padding, start, end and unknown IDs fixed explicitly.
- Trained in minutes on a sample with equal numbers of sentences per language.
- Vocabulary 32,000 pieces by default, 16,000 or 8,000 for small data (section 5).

### 4.3 Model

Transformer encoder–decoder with pre-normalization (more stable) and a final layer norm in encoder and decoder, ReLU feed-forward layers, sinusoidal positions, embeddings scaled by √width, one embedding matrix shared by input, output and both languages, label smoothing 0.1. The size follows the amount of data (section 5).

### 4.4 Training

- Batches built by token count (about 25,000 target tokens per update, through gradient accumulation on smaller GPUs), sorted by length to waste little padding.
- AdamW (β 0.9, 0.98), 4,000 warm-up steps to a peak learning rate of 5e-4, then inverse-square-root decay; bf16 on GPUs that support it, fp32 fallback otherwise (as in the TTS).
- A fixed number of updates (100,000 by default, 200,000 for the largest size) with an early stop when development chrF has not improved for 10 evaluations. Development loss and chrF every 2,000 updates; snapshots saved; the last 5 snapshots averaged at the end.
- Resume after a crash from the latest snapshot, using the patterns already proven in the TTS. Only the latest snapshot keeps the optimizer state needed to resume; the others keep weights only, which holds snapshots to a few GB of disk.
- Every snapshot and report stores the seed, config, data hashes, git commit and package versions.

### 4.5 Translation and export

- **Splitting:** paragraphs first, line breaks kept exactly; then sentences, with a per-language list of abbreviations (so "Dr." or "e.g." does not end a sentence) and the sentence marks of each script; sentences over about 200 tokens are split at clause marks.
- **Joining:** a space between English sentences, nothing between Chinese ones, configurable for xx. Empty or whitespace-only segments are returned unchanged without calling the model.
- **Length:** the maximum output length follows the input length, and reaching it is reported (CTranslate2 would otherwise cut silently at its defaults).
- **Placeholders:** URLs and e-mail addresses are replaced before translation and restored after. Numbers are compared afterwards (digit sequences, thousands separators removed) and mismatches reported as warnings, since `1,000`, `1000` and words for numbers are all legitimate.
- **Export:** to CTranslate2 with 8-bit weights; the exported folder holds the model, the tokenizer and a small settings file. Appendix A lists everything that must match between our model and the converted one.
- **Use:** Python API (`Translator("exported/enxx").translate(text, to="xx")`) and a command-line tool for text and whole files. A warning when the input is already in the target language's script.

### 4.6 Glossary

Decided with you: every entry is **flexible** (the translator may change the term's form to fit the sentence), and single entries marked `exact` in a third column always appear letter for letter.

- **Training:** about 15% of training examples get one to three terms: random phrases of one to three words (one to three tokens in languages written without spaces) from the reference translation, appended after `<term>`.
- **Word forms:** for a target language whose words change form (set per language), some training terms lose their last one or two letters, so the model learns that a term is a base form it may adapt; hits are counted by prefix ([Bergmanis and Pinnis 2021](https://aclanthology.org/2021.eacl-main.271/)).
- **Exact entries:** the source term is replaced by a placeholder before translation and the exact target term is inserted after, which guarantees the term at the cost of grammatical agreement. The model learns to copy placeholders from training pairs in which the same string (a name, a code, a URL) appears on both sides and is replaced by a placeholder.
- **Matching:** longest match first; in languages with spaces whole words, in any case unless a word of the term has a capital after its first character ("US", "iPhone"), and exact entries as written (a lowercase first character may also be a capital); languages written without spaces by substring, as written.
- **Testing:** test terms come from held-out test sentences, so the model never saw them as terms.

### 4.7 Evaluation

- **chrF** (not chrF++) and **BLEU** with sacreBLEU (Apache 2.0): BLEU tokenization `13a` for English targets, `zh` for Chinese, `char` for other targets written without spaces (set per language); no tokenizer that downloads files on first use; the sacreBLEU signature saved in every report. chrF works on characters, so it suits every script.
- **Glossary hit rate:** share of marked terms that appear in the output as required.
- **Speed:** time per sentence at the 50th and 95th percentile, batch 1, beam 4, a 20–30-word sentence, tokenization included, 4 threads; plus sentences per second in batches; size of the exported model.
- **Reading:** the worst-scoring test sentences listed for a person to read, and a robustness file as in the TTS (mixed scripts, capitals only, numbers, URLs, very long and very short input).
- Development sets choose snapshots; test sets give the final score only.

## 5. Model sizes

Chosen from the number of unique, cleaned sentence pairs, logged with the reason, overridable in the config. Parameter counts are estimates from the layer sizes.

| Real training pairs | Encoder / decoder layers | Width / feed-forward | Vocabulary | Parameters | Dropout |
| --- | --- | --- | --- | --- | --- |
| Under 200k | 6 / 2 | 256 / 1024 | 8k | about 9 M | 0.3 |
| 200k–500k | 6 / 2 | 256 / 1024 | 16k | about 11 M | 0.3 |
| 500k–5M (default) | 10 / 3 | 512 / 2048 | 32k | about 60 M | 0.1 |
| Over 5M | 12 / 4 | 768 / 3072 | 32k | about 150 M | 0.1 |

With 8-bit weights the default exports to about 60 MB and the largest size to about 150 MB (the shared embedding is stored once). Speed targets on the TTS reference CPU (Ryzen 5 3600, 4 threads), per typical sentence at the 50th percentile: under 0.2 s for the default, under 0.3 s for the largest.

Your data selects the largest size, for the best quality. If speed matters more than the last bit of quality, the default size can be set in the config.

Training time, measured with `lightmt.tools.benchmark` and in the Chinese test: on an RTX 3090 about 0.6 s per update for the largest size (about 34 hours for its 200,000 updates, 9 GB of GPU memory with the default batch setting) and 0.32 s for the default size (about 9 hours for 100,000); on an A100 0.27 s per update for the largest size (about 15 hours). The early stop can end it sooner, and any snapshot can be exported and used.

Disk for your data: about 50 GB free (prepared copies of the data, snapshots, installed packages).

## 6. English–Chinese test

Purpose: prove the whole pipeline at the scale of your data, the largest size on millions of pairs, before you train on it.

- **Training data:** 14 million pairs read: 6 million from the [UN Parallel Corpus v1.0](https://www.un.org/dgacm/en/content/uncorpus) (free to use with citation, Ziemski et al. 2016, under the UN disclaimer), 8 million from ParaCrawl v9 English–Chinese (CC0 for the collection; the texts keep their own copyright) for general text, and News Commentary v16 counted twice; 8.4 million remain after cleaning. The Chinese test model is not part of the product and is never shipped.
- **Evaluation data:** FLORES-200 devtest, 1,012 sentences of general text, from its original public release (CC BY-SA 4.0; evaluation only, never training, never in an archive). Its dev part chooses snapshots, devtest gives the final score. The maintained FLORES+ copy requires accepting its terms with an account; whether the original download still works is checked first.
- **Yardstick:** the public OPUS-MT English–Chinese and Chinese–English models, scored by us on FLORES only, with identical sacreBLEU settings, on the rented machine only. They are never shipped and never used to make training data; their licence is taken from their model cards. They were trained on far more data, including UN text, so they are a strong yardstick, not a target to beat.
- **Run:** the largest size, started on a rented A100 PCIe 40 GB ($0.44 per hour, the cheapest card per update) for the full 200,000 updates. At your request to finish sooner it was cut to 100,000 updates and moved at update 22,000 to an H100 NVL ($3.22 per hour, twice as fast), resuming from the saved state. The smaller sizes are checked on the CPU only: they build, train a few hundred steps and export.
- **Cost:** about $12 of the remaining $26 credit, with the same spending guards as the TTS test.

Pass criteria, fixed before the run (changed only with a written reason; revised after your answers to test the largest size without back-translation, then to 100,000 updates when you asked to finish sooner):

1. The run completes its 100,000 updates (or stops by the early-stop rule) without errors, including the move between machines.
2. FLORES devtest chrF at least 0.75 × the OPUS-MT yardstick's, in each direction.
3. The float32 export produces the same greedy tokens as PyTorch on the development set; 8-bit weights stay within 0.5 chrF and 0.5 BLEU of float32 on devtest.
4. Glossary hit rate of at least 90% with marks, on test sentences containing held-out terms, and clearly higher than the same sentences without marks.
5. Speed at the 50th percentile, measured as in 4.7: under 0.3 s per sentence for the trained largest size; under 0.2 s for the default size (random weights, fixed output length).
6. At least 40 of 50 random devtest translations in each direction are understandable and faithful. I read them myself, as you asked, and the report says the check was mine, not a native reader's.

**Result (2026-12-24):** criteria 1–5 met; criterion 6 met into English (40 of 50) and not into Chinese (33 of 50). The numbers are in the README.

- **Reading:** a sentence failed when a reader of the output alone would take away a wrong or missing meaning. The 50 devtest lines were drawn with Python `random.Random(2026).sample(range(1012), 50)`.
  - Into Chinese, most failures were rare words in the wrong sense (names, technical terms, animal names) plus a few garbled sentences.
  - OPUS-MT's translations of the same 50 English sentences, read the same way, gave 41 of 50. So the bar is reachable for a model trained on more and more varied data.
- **Training:** development chrF levelled off from about update 70,000, so the cut from 200,000 to 100,000 updates cost little.
- **Glossary test:** the test terms now follow whole words or tokens. A trial at update 22,000 used character spans and gave 79% and 89% with marks; its numbers are not comparable.
- **Cost:** $12.43 of the $27.12 credit.

## 7. Phases

| Phase | Work | Done when |
| --- | --- | --- |
| 0 | Project setup: `translator/` package, configs, logging, tests (reusing the TTS patterns) | Tests pass |
| 1 | Data preparation, cleaning report, tokenizer | A toy corpus gives the expected report, including deduplication and leakage removal; the tokenizer turns every test sentence, full-width punctuation included, back into exactly the normalized original |
| 2 | Model and training loop, checked on the CPU | A tiny model learns 200 pairs almost perfectly; step-by-step decoding equals full decoding; resume gives the same result as an uninterrupted run |
| 3 | CTranslate2 export, beam search through CTranslate2, Python API and command line | Float32 export matches PyTorch on a default-size model with random weights (outputs within 1e-4, identical greedy tokens); speed measured on the default and largest sizes with a fixed output length |
| 4 | Glossary support and placeholders | On a small trained model: hit rate with marks clearly above without; placeholders always restored |
| 5 | English–Chinese test on a rented GPU (section 6) | All pass criteria of section 6 |
| 6 | Package archives, GUIDE and README, full review until clean | Both archives install and pass their self-tests with the network cut off |

## 8. Delivery

- `translator/` folder in this workspace, its own Python project (uv, Python 3.12) and its own git repository, pushed to your private GitHub repository once you create it. The TTS repository ignores the folder through its local exclude file, so no TTS file changes.
- Two package archives: a **training** archive (PyTorch with CUDA, about 4 GB) and a **runtime** archive for machines that only translate (CTranslate2, SentencePiece, NumPy; no PyTorch; about 100 MB or more, to be measured).
- README for developers; GUIDE with what data to prepare and how much, file formats, every command, troubleshooting. Same wording rules as the TTS docs.

## 9. What you prepare

- **Sentence pairs:** UTF-8 text, two files with matching lines (what you have, about 3 GB each), or one file with one pair per line as `english<TAB>xx` (optionally a third column with a document ID).
- **Glossary:** UTF-8 TSV, `english term<TAB>xx term`, one entry per line; add a third column `exact` to entries that must never change form.
- **Optional:** your own test set (a few thousand pairs that never appear in training, ideally checked by a person).
- **Disk:** about 50 GB free on the training machine.

## 10. Risks

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Long training (about 4 days) interrupted | Lost days | Resume from the latest snapshot; any snapshot can be exported and used; the early stop |
| Misaligned or noisy pairs | The model learns to drop or invent content | Cleaning, ratio and script filters, report, worst-sentence lists to read |
| Near-duplicates across training and test | Scores look better than real quality | Per-side normalized deduplication, document-level split, removal of training sentences matching test sentences |
| Field mismatch between training and use | Correct grammar, wrong terms | Glossary support; weighting your field's data |
| Long or unusual input | Repeated or invented text, silent cuts | Sentence and clause splitting, output length tied to input length and reported, placeholders, number warnings |
| Converted model differs silently | Worse or wrong translations | Appendix A checklist; logits and token equality tests |
| Chinese test differs from xx | Settings tuned on Chinese may not transfer | Everything language-dependent is configuration (scripts, abbreviations, joiner, vocabulary and model size), and the GUIDE explains each |

## 11. Your answers

1. Data: about 3 GB per side of matching sentences, roughly 15–30 million pairs, so the largest size is used.
2. The data can be used for any purpose; no single-language text is needed, and back-translation is left out.
3. Glossary: flexible by default, with single entries marked `exact` (4.6).
4. Repository: you create it when the project is ready.
5. Chinese reading check: done by me, and the report says so.

## Appendix A: what the CTranslate2 export must match

A custom specification is supported (`TransformerSpec.from_config((10, 3), num_heads)`), but a mismatch fails silently, so each item below is set explicitly and covered by the equality test:

- pre-normalization, with a final layer norm in encoder and decoder; the same layer-norm epsilon;
- embedding scaling by √width, as in training;
- the sinusoidal position table written into the model, covering the maximum lengths, rather than left for CTranslate2 to build;
- ReLU activation; biases;
- self-attention query, key and value weights fused in that order; cross-attention key and value fused;
- shared embedding and output projection;
- start, end and unknown tokens; the same rule for an end token on the input;
- number of layers and attention heads stated.

Test: on default-size and largest-size models with random weights, outputs within 1e-4 of PyTorch and identical greedy tokens; then the same check on the trained Chinese model.

## Sources

- [Koehn and Knowles 2017, Six Challenges for Neural Machine Translation](https://aclanthology.org/W17-3204/)
- [Sennrich and Zhang 2019, Revisiting Low-Resource Neural Machine Translation](https://aclanthology.org/P19-1021/)
- [Johnson et al. 2017, Google's Multilingual Neural Machine Translation System](https://aclanthology.org/Q17-1024/)
- [Vaswani et al. 2017, Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Kasai et al. 2021, Deep Encoder, Shallow Decoder](https://arxiv.org/abs/2006.10369)
- [Dinu et al. 2019, Training NMT to Apply Terminology Constraints](https://aclanthology.org/P19-1294/)
- [Bergmanis and Pinnis 2021, Facilitating Terminology Translation with Target Lemma Annotations](https://aclanthology.org/2021.eacl-main.271/)
- [Jon et al. 2021, End-to-End Lexically Constrained Machine Translation for Morphologically Rich Languages](https://aclanthology.org/2021.acl-long.311/)
- [CTranslate2 model conversion guide](https://opennmt.net/CTranslate2/conversion.html)
- [UN Parallel Corpus](https://www.un.org/dgacm/en/content/uncorpus)
- [FLORES-200](https://huggingface.co/datasets/facebook/flores)
