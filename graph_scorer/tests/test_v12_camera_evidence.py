"""v12 unit tests: default-off equivalence, zero-init identity, gradient flow, hazard
monotonicity, camera dropout, missing-field guard.

Run:  PYTHONPATH=code_v12/graph_scorer:code_v12/simulation_habitat/python python -m pytest -q tests/test_v12_camera_evidence.py
  or  python tests/test_v12_camera_evidence.py      (no pytest on pro6000: built-in runner)
Real-data tests skip when the checkpoint / samples / code_v11 are not present.
"""

from __future__ import annotations

import glob
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from graph_scorer.model import camera_evidence_v12 as cev  # noqa: E402
from graph_scorer.model.pair_grid_refiner import PairGridRefiner  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

SCALE = Path(os.environ.get("V12_TEST_SCALE", "/data/e1b_work/scale"))
CKPT = Path(os.environ.get("V12_TEST_CKPT", str(SCALE / "br/champion_pg_init.pt")))
V11_ROOT = Path(os.environ.get("V12_TEST_V11_ROOT", str(SCALE / "code_v11")))
V11_SAMPLES = sorted(glob.glob(str(SCALE / "train/data_v11/*_step_00[0-4].pt")))[:4]
VIS_SAMPLES = sorted(glob.glob(str(SCALE / "vis_v1/smoke/*_shard_0/samples/sample_*.pt")))[:6]
PY = os.environ.get("V12_TEST_PY", sys.executable)

V12_ON = {"camera_evidence_v12": {"enabled": True}}


class Skip(Exception):
    pass


def _skip(msg):
    if pytest is not None:
        pytest.skip(msg)
    raise Skip(msg)


def _need_real():
    if not CKPT.exists() or not V11_SAMPLES:
        _skip("checkpoint / data_v11 samples not available")


# ----------------------------------------------------------------------------- module level
def _module(d=16, **kw):
    cfg = {"enabled": True}
    cfg.update(kw)
    torch.manual_seed(0)
    return cev.CameraEvidenceV12(d, cfg)


def _hist(n, m, avail=True, drop=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = {cev.CAMERA_KEY: torch.rand(n, m, len(cev.CAMERA_PAIR_FEATURES), generator=g),
         cev.AVAILABLE_KEY: torch.tensor(avail)}
    if drop:
        h[cev.DROPOUT_FLAG_KEY] = True
    return h


def test_refiner_extra_zero_init_identity():
    torch.manual_seed(0)
    ref = PairGridRefiner(16)
    torch.nn.init.normal_(ref.out.weight, std=0.1)  # a trained refiner
    x = torch.randn(3, 5, 16)
    mask = torch.ones(3, 5, dtype=torch.bool)
    mask[1, 2] = False
    xy = torch.rand(5, 2)
    base, _ = ref(x, mask, xy)
    ref.attach_extra_evidence(8)
    same, _ = ref(x, mask, xy, extra=torch.randn(3, 5, 8))
    assert torch.equal(base, same)
    ref2 = PairGridRefiner(16)
    try:
        ref2(x, mask, xy, extra=torch.randn(3, 5, 8))
    except ValueError:
        pass
    else:
        raise AssertionError("extra evidence without attach must fail")


def test_module_zero_init_and_camera_off_is_exact_zero():
    mod = _module()
    blk = mod.camera_block(_hist(3, 4), 3, 4, "cpu", torch.float32)
    assert blk["kept"] and float(blk["emb"].abs().sum()) > 0
    sm = torch.randn(3, 4, 16)
    assert torch.equal(mod.score_delta(blk["emb"], sm), torch.zeros(3, 4))
    hz = mod.hazard(blk["emb"], sm)
    assert float(hz["weight"]) == 0.0
    assert torch.equal(mod.hazard_score_term(hz["cost"], hz["weight"], None), torch.zeros(3, 4))
    # camera unavailable -> exactly zero embedding, and with a trained readout still zero delta
    off = mod.camera_block(_hist(3, 4, avail=False), 3, 4, "cpu", torch.float32)
    assert not off["kept"] and torch.equal(off["emb"], torch.zeros_like(off["emb"]))
    torch.nn.init.normal_(mod.readout_out.weight, std=0.5)
    assert torch.equal(mod.score_delta(off["emb"], sm), torch.zeros(3, 4))
    assert float(mod.score_delta(blk["emb"], sm).abs().sum()) > 0


def test_hazard_monotone():
    mod = _module()
    g = torch.Generator().manual_seed(3)
    emb = torch.randn(4, 6, mod.emb_dim, generator=g)
    sm = torch.randn(4, 6, 16, generator=g)
    for raw_w in (-1.0, 0.0, 0.3, 2.0):
        with torch.no_grad():
            mod.hazard_weight_raw.fill_(raw_w)
        hz = mod.hazard(emb, sm)
        assert float(hz["weight"]) >= 0.0
        cost = hz["cost"].detach().clone().requires_grad_(True)
        term = mod.hazard_score_term(cost, hz["weight"], None)
        term.sum().backward()
        assert (cost.grad <= 0).all(), "d score / d hazard must be <= 0"
        assert (hz["cost"] >= 0).all()
        # raising any hazard logit (positive coefficient) never raises the score
        lin = mod.hazard_head[-1]
        base = mod.hazard_score_term(hz["cost"], hz["weight"], None).detach()
        for k in range(len(cev.HAZARD_CHANNELS) + len(cev.OUTCOME_FIELDS)):
            with torch.no_grad():
                lin.bias[k] += 1.5
            up = mod.hazard_score_term(mod.hazard(emb, sm)["cost"], hz["weight"], None).detach()
            with torch.no_grad():
                lin.bias[k] -= 1.5
            assert (up <= base + 1e-7).all(), f"channel {k} increased the score"
    # straight-through weight: gradient reaches a weight parked at (or below) zero
    with torch.no_grad():
        mod.hazard_weight_raw.fill_(-0.5)
    mod.zero_grad()
    hz = mod.hazard(emb, sm)
    mod.hazard_score_term(hz["cost"], hz["weight"], None).sum().backward()
    assert mod.hazard_weight_raw.grad is not None and float(mod.hazard_weight_raw.grad) != 0.0


def test_camera_dropout_behaviour():
    mod = _module(dropout_p=1.0)
    rng_before = torch.get_rng_state()
    blk = mod.camera_block(_hist(2, 3, drop=True), 2, 3, "cpu", torch.float32)
    assert blk["dropped"] and not blk["kept"] and torch.equal(blk["emb"], torch.zeros_like(blk["emb"]))
    assert torch.equal(rng_before, torch.get_rng_state()), "dropout must not consume the global torch RNG"
    # no trainer flag (eval / deployment) -> never dropped even with p=1
    assert mod.camera_block(_hist(2, 3), 2, 3, "cpu", torch.float32)["kept"]
    mod0 = _module(dropout_p=0.0)
    assert all(mod0.camera_block(_hist(2, 3, drop=True), 2, 3, "cpu", torch.float32)["kept"] for _ in range(50))
    mod3 = _module(dropout_p=0.3)
    kept = [mod3.camera_block(_hist(2, 3, drop=True), 2, 3, "cpu", torch.float32)["kept"] for _ in range(4000)]
    frac = 1.0 - sum(kept) / len(kept)
    assert abs(frac - 0.3) < 0.03, frac
    # same seed -> same dropout sequence (reproducible)
    a, b = _module(dropout_p=0.3), _module(dropout_p=0.3)
    sa = [a.camera_block(_hist(1, 1, drop=True), 1, 1, "cpu", torch.float32)["kept"] for _ in range(100)]
    sb = [b.camera_block(_hist(1, 1, drop=True), 1, 1, "cpu", torch.float32)["kept"] for _ in range(100)]
    assert sa == sb


def test_missing_field_guard():
    mod = _module()
    try:
        mod.camera_block({}, 2, 3, "cpu", torch.float32)
    except cev.CameraEvidenceMissingError:
        pass
    else:
        raise AssertionError("missing camera field must raise")
    sample = {"action_mask": torch.ones(2, 3, dtype=torch.bool), "meta": {"source": "x.pt"}}
    try:
        cev.camera_inputs_from_sample(sample)
    except cev.CameraEvidenceMissingError as exc:
        assert "x.pt" in str(exc)
    else:
        raise AssertionError("adapter must raise without synth_zero")
    z = cev.camera_inputs_from_sample(sample, synth_zero=True)
    assert z[cev.CAMERA_KEY].shape == (2, 3, 10) and not bool(z[cev.AVAILABLE_KEY])
    bad = dict(sample, camera_hazard_pair=torch.zeros(2, 3, 10), camera_hazard_pair_features=["a"] * 10)
    try:
        cev.camera_inputs_from_sample(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong feature names must raise")
    shape_bad = dict(sample, camera_hazard_pair=torch.zeros(2, 4, 10))
    try:
        cev.camera_inputs_from_sample(shape_bad)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong shape must raise")
    # explicit camera-off policy
    mod.missing_policy = "zero"
    blk = mod.camera_block({}, 2, 3, "cpu", torch.float32)
    assert not blk["kept"] and torch.equal(blk["emb"], torch.zeros_like(blk["emb"]))


def test_hazard_targets_and_loss():
    sample = {"action_mask": torch.tensor([[True, True, False]]),
              "aux_blindspot_pair": torch.tensor([[[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 1, 1]]], dtype=torch.uint8),
              "aux_blindspot_pair_targets": list(cev.AUX_PAIR_TARGETS)}
    tg = cev.hazard_targets_from_sample(sample)
    assert torch.equal(tg["targets"][0, 0], torch.tensor([1.0, 0.0, 0.0, 0.0]))  # reachable -> unreachable=0
    assert torch.equal(tg["targets"][0, 1], torch.tensor([0.0, 1.0, 1.0, 1.0]))
    logits = torch.zeros(1, 3, 4, requires_grad=True)
    out = cev.hazard_losses({"hazard_logits": logits, "hazard_outcome": None}, sample, "cpu")
    assert abs(float(out["bce"]) - 0.6931) < 1e-3
    out["bce"].backward()
    assert torch.equal(logits.grad[0, 2], torch.zeros(4)), "masked cell must not be supervised"
    assert cev.hazard_targets_from_sample({"action_mask": torch.ones(1, 1, dtype=torch.bool)}) is None


# ----------------------------------------------------------------------------- real samples
def _real(paths, overrides=None, v12=None, device="cpu"):
    import v12_harness as H
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    model = H.build_model(ck, model_overrides=overrides, device=device)
    return H, model, H.make_stub(model, device=device, v12=v12), [H.load_sample(p) for p in paths]


def test_default_off_equals_code_v11():
    _need_real()
    if not (V11_ROOT / "graph_scorer").exists():
        _skip("code_v11 not available")
    with tempfile.TemporaryDirectory() as td:
        ref_path = os.path.join(td, "v11_ref.pt")
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{V11_ROOT}/graph_scorer:{V11_ROOT}/simulation_habitat/python"
        env["PYTHONNOUSERSITE"] = "1"
        harness_copy = os.path.join(td, "v12_harness.py")  # run the same harness file against code_v11
        Path(harness_copy).write_text((HERE / "v12_harness.py").read_text())
        subprocess.run([PY, harness_copy, str(CKPT), ref_path, *V11_SAMPLES], check=True, env=env, cwd=td,
                       stdout=subprocess.DEVNULL)
        ref = torch.load(ref_path, weights_only=False)
    H, model, stub, samples = _real(V11_SAMPLES)
    assert model.camera_evidence_v12 is None
    with torch.no_grad():
        for p, s in zip(V11_SAMPLES, samples):
            out = H.forward(stub, s)
            assert torch.equal(out["scores"], ref[p]["scores"]), p
            assert torch.equal(out["score_mid"], ref[p]["score_mid"]), p
            assert "camera_evidence_v12" not in out


def test_zero_init_identity_full_model():
    _need_real()
    paths = V11_SAMPLES[:2] + VIS_SAMPLES[:3]
    H, base, bstub, samples = _real(paths)
    _, on, ostub, _ = _real(paths, overrides=V12_ON, v12={"synth_zero_camera": True})
    n_cam = 0
    with torch.no_grad():
        for p, s in zip(paths, samples):
            a = H.forward(bstub, s)["scores"]
            out = H.forward(ostub, s)
            assert torch.equal(a, out["scores"]), p
            n_cam += int(out["camera_evidence_v12"]["camera_kept"])
    if VIS_SAMPLES:
        assert n_cam >= 1, "expected real camera features on vis_v1 samples"


def _score_loss(scores, sample):
    a = torch.as_tensor(sample.get("br_teacher_assignment", sample.get("teacher_assignment")), dtype=torch.long)
    sc = scores.masked_fill(~torch.isfinite(scores), -1e4)
    rows = (a >= 0).nonzero().flatten()
    return torch.nn.functional.cross_entropy(sc[rows], a[rows]) if rows.numel() else sc.sum() * 0


def test_gradient_flow_reaches_camera_parameters():
    _need_real()
    if not VIS_SAMPLES:
        _skip("no vis_v1 samples with camera features")
    H, model, stub, samples = _real(VIS_SAMPLES[:2], overrides=V12_ON, v12={})
    params = {n: p for n, p in model.named_parameters()
              if n.startswith("camera_evidence_v12.") or n.startswith("pair_grid_refiner.")}
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params.values():
        p.requires_grad_(True)
    opt = torch.optim.SGD(list(params.values()), lr=0.05)

    def step():
        opt.zero_grad()
        total = 0.0
        for s in samples:
            out = H.forward(stub, s)
            hz = cev.hazard_losses(out["camera_evidence_v12"], s, "cpu")
            assert hz is not None, "vis_v1 sample lacks aux_blindspot_pair"
            total = total + _score_loss(out["scores"], s) + hz["bce"]
        total.backward()
        return {n: (0.0 if p.grad is None else float(p.grad.abs().sum())) for n, p in params.items()}

    g1 = step()
    cam1 = {n: v for n, v in g1.items() if n.startswith("camera_evidence_v12.")}
    # at init: readout output, hazard weight, the whole hazard head and the encoder (via the hazard loss)
    for name in ("camera_evidence_v12.readout_out.weight", "camera_evidence_v12.hazard_weight_raw",
                 "camera_evidence_v12.encoder.0.weight", "camera_evidence_v12.encoder.2.weight"):
        assert cam1[name] > 0, f"{name} got no gradient at init"
    opt.step()
    g2 = step()
    dead = [n for n, v in g2.items() if v == 0.0]
    assert not dead, f"parameters without gradient after one step: {dead}"
    assert g2["pair_grid_refiner.extra_in.weight"] > 0


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("V12_TEST_THREADS", "4")))
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Skip as exc:
            print(f"SKIP {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {fn.__name__}: {exc!r}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed (skips count as passed)")
    sys.exit(1 if failed else 0)
