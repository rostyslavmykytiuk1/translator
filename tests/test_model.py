import pytest
import torch

from lightmt.config import SIZES
from lightmt.model import build_model, count_parameters


def tiny(dropout=0.0):
    torch.manual_seed(0)
    dims = dict(enc_layers=2, dec_layers=2, d_model=32, ff=64, heads=4, dropout=dropout)
    return build_model(50, dims, 64).eval()


def test_decoder_is_causal():
    model = tiny()
    src = torch.randint(4, 50, (2, 7))
    tgt = torch.randint(4, 50, (2, 9))
    full = model(src, tgt)
    for t in (1, 4, 9):
        assert torch.allclose(model(src, tgt[:, :t]), full[:, :t], atol=1e-5)


def test_padding_does_not_change_the_result():
    model = tiny()
    src = torch.randint(4, 50, (1, 5))
    tgt = torch.randint(4, 50, (1, 6))
    padded = torch.cat([src, torch.zeros(1, 3, dtype=torch.long)], dim=1)
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-5)


def test_greedy_stops_at_the_end_token():
    model = tiny()
    out = model.greedy(torch.randint(4, 50, (3, 6)), bos_id=2, eos_id=3, max_len=10)
    assert len(out) == 3 and all(len(o) <= 10 and 3 not in o for o in out)


@pytest.mark.parametrize("size,vocab,low,high", [("small", 8000, 8e6, 10e6),
                                                 ("base", 32000, 58e6, 63e6),
                                                 ("large", 32000, 140e6, 155e6)])
def test_sizes_match_the_plan(size, vocab, low, high):
    n = count_parameters(build_model(vocab, SIZES[size]))
    assert low < n < high, n
