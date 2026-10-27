import torch

from leom.heads import OptionModel, QuasimetricHead, iqe_components


def union_length(x, y):
    """Brute force: length of the union of [x_i, max(x_i, y_i)]."""
    iv = sorted((a, max(a, b)) for a, b in zip(x.tolist(), y.tolist()))
    total, cur_lo, cur_hi = 0.0, None, None
    for lo, hi in iv:
        if cur_hi is None or lo > cur_hi:
            if cur_hi is not None:
                total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
        else:
            cur_hi = max(cur_hi, hi)
    return total + (cur_hi - cur_lo)


def test_iqe_matches_union_of_intervals():
    torch.manual_seed(0)
    x, y = torch.randn(50, 4, 6), torch.randn(50, 4, 6)
    got = iqe_components(x, y)
    want = torch.tensor([[union_length(x[i, k], y[i, k]) for k in range(4)] for i in range(50)])
    assert torch.allclose(got, want, atol=1e-5)


def test_quasimetric_properties():
    torch.manual_seed(0)
    for kind in ('iqe', 'mrn'):
        d = QuasimetricHead(8, hidden=32, emb=32, kind=kind, components=4)
        a, b, c = torch.randn(3, 200, 8)
        with torch.no_grad():
            assert d(a, a).abs().max() < 1e-5
            assert (d(a, c) <= d(a, b) + d(b, c) + 1e-4).all()
            assert (d(a, b) - d(b, a)).abs().max() > 1e-3  # directed


def test_option_model_shapes_and_modes():
    for k in (1, 3):
        om = OptionModel(6, hidden=32, n_modes=k)
        out = om(torch.randn(5, 6), torch.randn(5, 6))
        assert out['landings'].shape == (5, k, 6)
        assert out['landing'].shape == (5, 6)
        assert (out['tau'] >= 1).all()
