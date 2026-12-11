import torch

from graph_scorer.model.pair_grid_refiner import PairGridRefiner, masked_sinkhorn


def _grid(n, m, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, m, d, generator=g)
    mask = torch.rand(n, m, generator=g) > 0.2
    mask[:, 0] = True
    xy = torch.rand(m, 2, generator=g)
    return x, mask, xy


def test_zero_init_is_identity():
    torch.manual_seed(0)
    ref = PairGridRefiner(16)
    x, mask, xy = _grid(3, 5)
    delta, _ = ref(x, mask, xy)
    assert torch.equal(delta, torch.zeros_like(delta))


def _randomize_out(ref):
    torch.nn.init.normal_(ref.out.weight, std=0.1)


def test_any_team_size_and_masked_cells_are_zero():
    torch.manual_seed(0)
    ref = PairGridRefiner(16)
    _randomize_out(ref)
    for n, m in [(1, 1), (2, 4), (5, 3), (10, 12)]:
        x, mask, xy = _grid(n, m, seed=n * 100 + m)
        delta, info = ref(x, mask, xy)
        assert delta.shape == x.shape
        assert torch.isfinite(delta).all()
        assert torch.equal(delta[~mask], torch.zeros_like(delta[~mask]))
        assert int(info["loops"]) == ref.loops_for(n)


def test_permutation_equivariance():
    torch.manual_seed(0)
    ref = PairGridRefiner(16).double()
    _randomize_out(ref)
    x, mask, xy = _grid(4, 6)
    x = x.double()
    xy = xy.double()
    pr, pf = torch.randperm(4), torch.randperm(6)
    d1, _ = ref(x, mask, xy)
    d2, _ = ref(x[pr][:, pf], mask[pr][:, pf], xy[pf])
    assert torch.allclose(d1[pr][:, pf], d2, atol=1e-8)


def test_sinkhorn_rows_and_columns():
    logits = torch.randn(3, 5)
    mask = torch.ones(3, 5, dtype=torch.bool)
    p = masked_sinkhorn(logits, mask, iters=30)
    assert torch.allclose(p.sum(1), torch.ones(3), atol=1e-3)
    assert (p.sum(0) <= 1 + 1e-3).all()
    mask[1] = False
    mask[1, 2] = True
    p = masked_sinkhorn(logits, mask, iters=30)
    assert p[1, [0, 1, 3, 4]].abs().max() == 0


def test_decision_head_zero_init_and_shapes():
    from graph_scorer.model.pair_grid_refiner import PairGridDecisionHead
    torch.manual_seed(0)
    head = PairGridDecisionHead(16)
    x, mask, xy = _grid(4, 6)
    ev = head.evidence(torch.randn(4, 6), torch.rand(4, 6) * 10, torch.rand(4, 6), torch.rand(4, 6),
                       torch.ones(4, 6, dtype=torch.bool), mask)
    delta, _ = head(x, mask, ev, xy)
    assert delta.shape == (4, 6)
    assert torch.equal(delta, torch.zeros_like(delta))
    torch.nn.init.normal_(head.out.weight, std=0.1)
    delta, _ = head(x, mask, ev, xy)
    assert torch.isfinite(delta).all() and torch.equal(delta[~mask], torch.zeros_like(delta[~mask]))
