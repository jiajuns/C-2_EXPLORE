"""Slim on-disk / in-RAM format for teacher samples (v11).

A slim sample is an ordinary dict with a ``__slim_v11__`` marker; ``restore`` turns it back
into the original sample layout (same keys, shapes and dtypes) before validation, so the
original format keeps loading unchanged and the trainer code sees identical objects.

Encodings (all chosen per tensor, recorded in the payload):
  zlib     lossless: integer / bool / uint8 tensors (sparse patches, masks, counts)
  int      lossless: float tensors whose values are all integral -> smallest int dtype (+ zlib)
  ratio    lossless: spatial_completion_targets.hidden_occupancy_target when it equals
           hidden_occupied_count / hidden_cell_count exactly (verified per sample)
  crop     visual-world-belief BEV channels: bounding box of cells that differ from the fill
           value (exact outside the box), the crop stored fp16 (float channels) or int8
           (observed_occupancy); camera-off channels that are all zero cost nothing
  fp16     remaining large float tensors listed in FP16_FIELDS
Dedupe: ``semantic_belief`` is an alias of ``visual_world_belief`` (same object) in the
collector; it is stored once and re-aliased on restore.  Fields in DROP_FIELDS (shown by the
field probe never to be read by the trainer) are removed.
"""

from __future__ import annotations

import zlib
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import torch

MARKER = "__slim_v11__"
SCHEMA = "graph_scorer.slim_sample.v1"
MIN_BYTES = 16384            # leave small tensors untouched
DROP_FIELDS: tuple = ()      # filled from the field probe (see teacher_diag/field_probe.json)
BELIEF_KEYS = ("visual_world_belief",)
ALIASES = {"semantic_belief": "visual_world_belief"}

_TORCH_TO_NP = {torch.uint8: np.uint8, torch.int8: np.int8, torch.int16: np.int16, torch.int32: np.int32,
                torch.int64: np.int64, torch.bool: np.bool_, torch.float16: np.float16,
                torch.float32: np.float32, torch.float64: np.float64}
_DT = {str(k): k for k in _TORCH_TO_NP}


def is_slim(sample: Any) -> bool:
    return isinstance(sample, Mapping) and MARKER in sample


def _nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _zlib(t: torch.Tensor) -> Dict[str, Any]:
    a = t.detach().cpu().contiguous().numpy()
    return {"__enc__": "zlib", "dtype": str(t.dtype), "shape": tuple(t.shape),
            "bytes": zlib.compress(a.tobytes(), 1)}


def _unzlib(p: Mapping[str, Any]) -> torch.Tensor:
    dt = _DT[p["dtype"]]
    a = np.frombuffer(zlib.decompress(p["bytes"]), dtype=_TORCH_TO_NP[dt]).reshape(p["shape"])
    return torch.from_numpy(a.copy())


def _smallest_int(t: torch.Tensor) -> Optional[torch.dtype]:
    if t.numel() == 0:
        return torch.uint8
    lo, hi = float(t.min()), float(t.max())
    for dt, a, b in ((torch.uint8, 0, 255), (torch.int8, -128, 127), (torch.int16, -32768, 32767),
                     (torch.int32, -2 ** 31, 2 ** 31 - 1)):
        if lo >= a and hi <= b:
            return dt
    return None


def encode_tensor(t: torch.Tensor, *, allow_fp16: bool = False) -> Any:
    if not torch.is_tensor(t) or _nbytes(t) < MIN_BYTES:
        return t
    if t.dtype in (torch.float32, torch.float64, torch.float16):
        if bool(torch.isfinite(t).all()) and bool((t == t.round()).all()):
            idt = _smallest_int(t)
            if idt is not None:
                return {"__enc__": "int", "dtype": str(t.dtype), "data": _zlib(t.to(idt))}
        if allow_fp16:
            return {"__enc__": "fp16", "dtype": str(t.dtype), "data": t.to(torch.float16)}
        return t
    return _zlib(t)


def _crop_encode(t: torch.Tensor) -> Any:
    """Bounding-box crop over the last two dims; exact outside the box."""
    if not torch.is_tensor(t) or t.dim() < 2 or _nbytes(t) < MIN_BYTES:
        return t
    fill = t.reshape(-1)[0].item() if t.numel() else 0
    if t.dtype.is_floating_point and not bool(torch.isfinite(t).all()):
        return encode_tensor(t, allow_fp16=False)
    diff = (t != fill)
    if diff.dim() > 2:
        diff = diff.reshape(-1, *t.shape[-2:]).any(0)
    ys = torch.nonzero(diff.any(1)).flatten()
    xs = torch.nonzero(diff.any(0)).flatten()
    if ys.numel() == 0:
        y0 = y1 = x0 = x1 = 0
    else:
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop = t[..., y0:y1, x0:x1].contiguous()
    if t.dtype.is_floating_point:
        data = crop.to(torch.float16)
    else:
        idt = _smallest_int(crop.to(torch.float64)) if crop.numel() else torch.int8
        data = _zlib(crop.to(idt or t.dtype))
    return {"__enc__": "crop", "dtype": str(t.dtype), "shape": tuple(t.shape), "fill": fill,
            "box": (y0, y1, x0, x1), "data": data}


def decode(p: Any) -> Any:
    if isinstance(p, Mapping) and "__enc__" in p:
        kind = p["__enc__"]
        if kind == "zlib":
            return _unzlib(p)
        dt = _DT[p["dtype"]]
        if kind == "int":
            return decode(p["data"]).to(dt)
        if kind == "fp16":
            return p["data"].to(dt)
        if kind == "crop":
            out = torch.full(p["shape"], p["fill"], dtype=dt)
            y0, y1, x0, x1 = p["box"]
            if y1 > y0 and x1 > x0:
                out[..., y0:y1, x0:x1] = decode(p["data"]).to(dt)
            return out
        raise ValueError(f"unknown slim encoding {kind!r}")
    return p


def _encode_tree(obj: Any, *, allow_fp16: bool) -> Any:
    if torch.is_tensor(obj):
        return encode_tensor(obj, allow_fp16=allow_fp16)
    if isinstance(obj, dict) and "__enc__" not in obj:
        return {k: _encode_tree(v, allow_fp16=allow_fp16) for k, v in obj.items()}
    return obj


def _decode_tree(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        if "__enc__" in obj:
            return decode(obj)
        return {k: _decode_tree(v) for k, v in obj.items()}
    return obj


def slim_sample(sample: Mapping[str, Any], *, drop: Iterable[str] = DROP_FIELDS,
                source: Optional[str] = None) -> Dict[str, Any]:
    drop = set(drop)
    out: Dict[str, Any] = {}
    info = {"schema": SCHEMA, "source": source, "dropped": sorted(k for k in drop if k in sample),
            "aliases": {}, "ratio_fields": []}
    for k, v in sample.items():
        if k in drop:
            continue
        if k in ALIASES and sample.get(ALIASES[k]) is v:
            info["aliases"][k] = ALIASES[k]
            continue
        if k in BELIEF_KEYS and isinstance(v, Mapping):
            vb = dict(v)
            if isinstance(vb.get("belief"), Mapping):
                vb["belief"] = {bk: _crop_encode(bv) for bk, bv in vb["belief"].items()}
            out[k] = vb
            continue
        if k == "spatial_completion_targets" and isinstance(v, Mapping):
            d = dict(v)
            occ, cell, tgt = d.get("hidden_occupied_count"), d.get("hidden_cell_count"), d.get("hidden_occupancy_target")
            ratio_ok = False
            if all(torch.is_tensor(x) for x in (occ, cell, tgt)) and occ.shape == cell.shape == tgt.shape:
                der = torch.where(cell > 0, occ / cell.clamp_min(1), torch.zeros_like(occ)).to(tgt.dtype)
                ratio_ok = bool(torch.equal(der, tgt))
            enc = {sk: _encode_tree(sv, allow_fp16=True) for sk, sv in d.items() if not (ratio_ok and sk == "hidden_occupancy_target")}
            if ratio_ok:
                enc["hidden_occupancy_target"] = {"__enc__": "ratio_marker", "dtype": str(tgt.dtype)}
                info["ratio_fields"].append("spatial_completion_targets.hidden_occupancy_target")
            out[k] = enc
            continue
        out[k] = _encode_tree(v, allow_fp16=False)
    out[MARKER] = info
    return out


def restore(slim: Mapping[str, Any]) -> Dict[str, Any]:
    info = slim[MARKER]
    out: Dict[str, Any] = {}
    for k, v in slim.items():
        if k == MARKER:
            continue
        if k == "spatial_completion_targets" and isinstance(v, Mapping):
            d = {}
            for sk, sv in v.items():
                if isinstance(sv, Mapping) and sv.get("__enc__") == "ratio_marker":
                    continue
                d[sk] = _decode_tree(sv)
            mk = v.get("hidden_occupancy_target")
            if isinstance(mk, Mapping) and mk.get("__enc__") == "ratio_marker":
                occ, cell = d["hidden_occupied_count"], d["hidden_cell_count"]
                tgt = torch.where(cell > 0, occ / cell.clamp_min(1), torch.zeros_like(occ)).to(_DT[mk["dtype"]])
                # keep the original key order
                d = {sk: (tgt if sk == "hidden_occupancy_target" else d[sk]) for sk in v.keys()}
            out[k] = d
            continue
        out[k] = _decode_tree(v)
    for alias, target in (info.get("aliases") or {}).items():
        out[alias] = out[target]           # same object, as written by the collector
    return out


def tree_nbytes(obj: Any) -> int:
    if torch.is_tensor(obj):
        return _nbytes(obj)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, Mapping):
        return sum(tree_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tree_nbytes(v) for v in obj)
    stores = getattr(obj, "stores", None)
    if stores is not None:
        return sum(tree_nbytes(dict(s)) for s in stores)
    return 0
