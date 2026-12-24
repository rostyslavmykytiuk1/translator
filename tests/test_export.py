import numpy as np
import pytest
import torch

from lightmt.config import SIZES
from lightmt.export import write_ct2
from lightmt.model import build_model
from lightmt.text import BOS, EOS, PAD, UNK


def random_model(size: str, vocab: int):
    torch.manual_seed(0)
    model = build_model(vocab, dict(SIZES[size], dropout=0.0), max_positions=256).eval()
    with torch.no_grad():  # random biases and norms too, so every weight's place is tested
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.uniform_(-0.2, 0.2) if name.endswith("bias") else p.uniform_(0.8, 1.2)
    return model


@pytest.mark.parametrize("size", ["base", "large"])
def test_ctranslate2_computes_what_pytorch_computes(size, tmp_path):
    import ctranslate2

    vocab_size = 600
    vocab = [PAD, UNK, BOS, EOS] + [f"t{i}" for i in range(4, vocab_size)]
    model = random_model(size, vocab_size)
    write_ct2(model, vocab, SIZES[size]["heads"], tmp_path / "ct2", "float32")
    ct2 = ctranslate2.Translator(str(tmp_path / "ct2"), device="cpu", intra_threads=4)
    rng = np.random.default_rng(0)
    srcs = [rng.integers(4, vocab_size, n).tolist() for n in (5, 17, 40)]
    tgts = [rng.integers(4, vocab_size, n).tolist() for n in (3, 12, 30)]
    scored = ct2.score_batch([[vocab[i] for i in s] for s in srcs],
                             [[vocab[i] for i in t] for t in tgts])
    for s, t, res in zip(srcs, tgts, scored, strict=True):
        with torch.no_grad():
            logp = torch.log_softmax(model(torch.tensor([s + [3]]), torch.tensor([[2] + t])),
                                     -1)[0]
        ours = logp[torch.arange(len(t) + 1), torch.tensor(t + [3])].numpy()
        assert np.abs(ours - np.array(res.log_probs)).max() < 1e-4
    greedy = ct2.translate_batch([[vocab[i] for i in s] for s in srcs], beam_size=1,
                                 max_decoding_length=20)
    width = max(len(s) + 1 for s in srcs)
    batch = torch.tensor([s + [3] + [0] * (width - len(s) - 1) for s in srcs])
    ours = model.greedy(batch, 2, 3, 20)
    assert [[vocab[i] for i in o] for o in ours] == [r.hypotheses[0] for r in greedy]


def test_a_failed_check_leaves_the_earlier_export_alone(trained, exported, tmp_path,
                                                        monkeypatch):
    import shutil

    from lightmt import export as export_mod

    _, _, final = trained
    out = tmp_path / "enzh"
    shutil.copytree(exported, out)
    before = {p.name: p.stat().st_mtime for p in out.iterdir()}
    monkeypatch.setattr(export_mod, "check", lambda *a, **k: {"translated": 2, "differ": 1})
    copy = tmp_path / "f32"
    shutil.copytree(exported, copy)
    with pytest.raises(RuntimeError, match="nothing was written"):
        export_mod.export(final, out, float32_copy=copy)
    assert {p.name: p.stat().st_mtime for p in out.iterdir()} == before
    assert (copy / "settings.json").exists()  # the earlier float32 copy is untouched too


def test_sentence_file_check(trained, tmp_path):
    from lightmt.export import export

    _, data_dir, final = trained
    en = (data_dir / "test.en").read_text().splitlines()
    zh = (data_dir / "test.zh").read_text().splitlines()
    result = export(final, tmp_path / "out", check_english=en, check_other=zh,
                    float32_copy=tmp_path / "f32")
    assert result["float32_sentences"]["translated"] == len(en) + len(zh)
    assert result["float32_sentences"]["differ"] == 0
    assert (tmp_path / "f32/settings.json").exists() and (tmp_path / "out/model.bin").exists()
    settings = __import__("json").loads((tmp_path / "out/settings.json").read_text())
    assert settings["max_positions"] == 128 and settings["length_ratio"] > 0
