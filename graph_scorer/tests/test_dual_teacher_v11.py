"""Unit tests for the v11 dual-teacher target (graph_scorer/training/dual_teacher_v11.py)."""

import contextlib
import os

import torch

try:
    import pytest
except ImportError:  # the hab env on pro6000 has no pytest: run this file directly
    pytest = None

from graph_scorer.training import dual_teacher_v11 as dt


# ---- verbatim v10 reference (teacher_trainer.py before the v11 patch) ----------------
def legacy_targets(sample, valid_mask, scale):
    _vm = torch.as_tensor(valid_mask).detach().to("cpu", dtype=torch.bool)
    _q = torch.as_tensor(sample["br_teacher_scores"], dtype=torch.float32)
    _m = torch.as_tensor(sample["br_evaluated_mask"], dtype=torch.bool)
    if _vm.dim() == 1:
        _vm = _vm.unsqueeze(0).expand_as(_m)
    _m = _m & _vm & torch.isfinite(_q)
    _qn = torch.full_like(_q, -1e9)
    _qn[_vm] = -1.5 * scale
    for _r in range(_q.shape[0]):
        if bool(_m[_r].any()):
            _row = _q[_r][_m[_r]]
            _hi, _lo = float(_row.max()), float(_row.min())
            _qn[_r][_m[_r]] = (_row - _hi) / max(_hi - _lo, 1e-4) * scale
    _a = torch.as_tensor(sample["br_teacher_assignment"], dtype=torch.long).clone()
    for _r in range(_a.numel()):
        if _a[_r] < 0 or _a[_r] >= _m.shape[1] or not bool(_m[_r, _a[_r]]):
            _a[_r] = -1
    return _qn, _a


def legacy_blend(teacher, anchor, sample, w_eff, scale, uneval):
    valid = teacher > -1e8
    blended = torch.full_like(teacher, -1e9)
    for r in range(teacher.shape[0]):
        m = valid[r]
        if not bool(m.any()):
            continue
        row = anchor[r][m]
        row = torch.where(torch.isfinite(row), row, torch.full_like(row, float(row[torch.isfinite(row)].min()) if bool(torch.isfinite(row).any()) else 0.0))
        hi, lo = float(row.max()), float(row.min())
        an = (row - hi) / max(hi - lo, 1e-4) * scale
        blended[r][m] = w_eff * teacher[r][m] + (1.0 - w_eff) * an
        if uneval and sample.get("br_evaluated_mask") is not None:
            ev = torch.as_tensor(sample["br_evaluated_mask"], dtype=torch.bool)[r][m]
            cur = blended[r][m]
            blended[r][m] = torch.where(ev, cur, an)
    return blended


def anchor_rows(teacher, anchor, scale):
    valid = teacher > -1e8
    rows = {}
    for r in range(teacher.shape[0]):
        m = valid[r]
        if not bool(m.any()):
            continue
        row = anchor[r][m]
        row = torch.where(torch.isfinite(row), row, torch.full_like(row, float(row[torch.isfinite(row)].min()) if bool(torch.isfinite(row).any()) else 0.0))
        hi, lo = float(row.max()), float(row.min())
        rows[r] = (row - hi) / max(hi - lo, 1e-4) * scale
    return rows


def random_sample(g, n, m, prefix="br"):
    valid = torch.rand(n, m, generator=g) < 0.8
    valid[:, 0] = True
    ev = (torch.rand(n, m, generator=g) < 0.5) & valid
    q = torch.where(ev, torch.rand(n, m, generator=g), torch.full((n, m), float("-inf")))
    a = torch.randint(-1, m, (n,), generator=g)
    logits = torch.randn(n, m, generator=g) * 3
    s = {f"{prefix}_teacher_scores": q, f"{prefix}_evaluated_mask": ev, f"{prefix}_teacher_assignment": a,
         "rl_teacher_logits": logits, "rl_teacher_valid_mask": valid.clone(),
         "meta": {"best_response": {"init_value": 0.1, "final_value": 0.3},
                  "best_response_v2": {"base_value": 0.5, "final_value": 0.55}}}
    return s, valid


def _raises(exc):
    if pytest is not None:
        return pytest.raises(exc)

    @contextlib.contextmanager
    def _cm():
        try:
            yield
        except exc:
            return
        raise AssertionError(f"{exc.__name__} not raised")
    return _cm()


class _MonkeyPatch:
    def __init__(self):
        self._saved = {}

    def setenv(self, k, v):
        self._saved.setdefault(k, os.environ.get(k))
        os.environ[k] = v

    def undo(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if pytest is not None:
    @pytest.fixture(autouse=True)
    def _clean_env(monkeypatch):
        for k in ("BR_FIELD_PREFIX", "DUAL_RL_W"):
            monkeypatch.delenv(k, raising=False)


def test_defaults_reproduce_v10_targets_bit_exactly():
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        n, m = int(torch.randint(1, 9, (1,), generator=g)), int(torch.randint(1, 15, (1,), generator=g))
        s, valid = random_sample(g, n, m)
        ref_t, ref_a = legacy_targets(s, valid, 4.0)
        t, a, rn = dt.dual_teacher_targets(s, valid, scale=4.0)
        assert rn is None
        assert torch.equal(t, ref_t) and torch.equal(a, ref_a)


def test_defaults_reproduce_v10_anchor_blend_incl_uneval_fix():
    g = torch.Generator().manual_seed(1)
    for _ in range(100):
        n, m = int(torch.randint(1, 8, (1,), generator=g)), int(torch.randint(1, 12, (1,), generator=g))
        s, valid = random_sample(g, n, m)
        t, _, _ = dt.dual_teacher_targets(s, valid, scale=4.0)
        anchor = torch.randn(n, m, generator=g)
        anchor[torch.rand(n, m, generator=g) < 0.1] = float("-inf")
        for uneval in (False, True):
            ref = legacy_blend(t, anchor, s, 0.3, 4.0, uneval)
            got = dt.anchor_blend(t, anchor_rows(t, anchor, 4.0), t > -1e8, w_eff=0.3,
                                  evaluated=torch.as_tensor(s["br_evaluated_mask"]), uneval_anchor=uneval)
            assert torch.equal(ref, got)


def test_rl_only_weight_gives_rl_rownorm_and_hungarian_assignment():
    g = torch.Generator().manual_seed(2)
    s, valid = random_sample(g, 4, 7)
    t, a, rn = dt.dual_teacher_targets(s, valid, scale=4.0, w_rl=1.0)
    assert torch.equal(t[valid], rn[valid])
    assert bool((t[~valid] == -1e9).all())
    for r in range(4):
        row = t[r][valid[r]]
        assert float(row.max()) == 0.0 and abs(float(row.min()) + 4.0) < 1e-5
    # Hungarian assignment of the blended target is a valid one-to-one assignment
    chosen = [int(c) for c in a.tolist() if c >= 0]
    assert len(chosen) == len(set(chosen)) and all(bool(valid[r, c]) for r, c in enumerate(a.tolist()) if c >= 0)


def test_mixed_weight_is_convex_combination_on_valid_cells():
    g = torch.Generator().manual_seed(3)
    s, valid = random_sample(g, 3, 6)
    b, _, _ = dt.dual_teacher_targets(s, valid, scale=4.0, w_rl=0.0)
    t, _, rn = dt.dual_teacher_targets(s, valid, scale=4.0, w_rl=0.25)
    assert torch.allclose(t[valid], 0.75 * b[valid] + 0.25 * rn[valid])


def test_uneval_anchor_keeps_rl_share_and_replaces_joint_share():
    g = torch.Generator().manual_seed(4)
    s, valid = random_sample(g, 3, 6)
    w = 0.4
    t, _, rn = dt.dual_teacher_targets(s, valid, scale=4.0, w_rl=w)
    anchor = torch.randn(3, 6, generator=g)
    rows = anchor_rows(t, anchor, 4.0)
    ev = torch.as_tensor(s["br_evaluated_mask"])
    out = dt.anchor_blend(t, rows, t > -1e8, w_eff=0.3, evaluated=ev, uneval_anchor=True, rl_rownorm=rn, w_rl=w)
    for r in range(3):
        m = valid[r]
        an = rows[r]
        exp_unev = 0.3 * (w * rn[r][m] + (1 - w) * an) + 0.7 * an
        exp_ev = 0.3 * t[r][m] + 0.7 * an
        got = out[r][m]
        e = ev[r][m]
        assert torch.allclose(got[e], exp_ev[e]) and torch.allclose(got[~e], exp_unev[~e])
    # and with w_rl = 0 the unevaluated cells are the anchor alone (v10 fix semantics)
    out0 = dt.anchor_blend(t, rows, t > -1e8, w_eff=0.3, evaluated=ev, uneval_anchor=True, rl_rownorm=rn, w_rl=0.0)
    for r in range(3):
        m = valid[r]
        assert torch.equal(out0[r][m][~ev[r][m]], rows[r][~ev[r][m]])


def test_br2_prefix_fields_and_gain(monkeypatch):
    g = torch.Generator().manual_seed(5)
    s, valid = random_sample(g, 3, 5, prefix="br2")
    monkeypatch.setenv("BR_FIELD_PREFIX", "br2")
    t, a, _ = dt.dual_teacher_targets(s, valid, scale=4.0)
    ref_s = {"br_teacher_scores": s["br2_teacher_scores"], "br_evaluated_mask": s["br2_evaluated_mask"],
             "br_teacher_assignment": s["br2_teacher_assignment"]}
    rt, ra = legacy_targets(ref_s, valid, 4.0)
    assert torch.equal(t, rt) and torch.equal(a, ra)
    assert abs(dt.br_gain(s) - 0.05) < 1e-12
    monkeypatch.setenv("BR_FIELD_PREFIX", "br")
    assert abs(dt.br_gain(s) - 0.2) < 1e-12


def test_missing_rl_fields_fail_closed():
    g = torch.Generator().manual_seed(6)
    s, valid = random_sample(g, 2, 4)
    s.pop("rl_teacher_logits")
    with _raises(KeyError):
        dt.dual_teacher_targets(s, valid, scale=4.0, w_rl=0.5)
    with _raises(ValueError):
        os.environ["DUAL_RL_W"] = "1.5"
        try:
            dt.dual_rl_weight()
        finally:
            os.environ.pop("DUAL_RL_W")


if __name__ == "__main__":
    import inspect
    for k in ("BR_FIELD_PREFIX", "DUAL_RL_W"):
        os.environ.pop(k, None)
    names = [n for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n in names:
        f = globals()[n]
        mp = _MonkeyPatch()
        try:
            f(mp) if "monkeypatch" in inspect.signature(f).parameters else f()
        finally:
            mp.undo()
        print("PASS", n)
    print(f"{len(names)} passed")
