from __future__ import annotations

import torch
from torch_geometric.data import HeteroData

from graph_scorer.model.aux_features import (
    AUX_EDGE_DIM,
    SWITCH_FEATURE_DIM,
    build_aux_pair_features,
    switch_semantic_features,
)


def _dummy_graph_and_history():
    g = HeteroData()
    g["robot"].x = torch.zeros(2, 23, dtype=torch.float32)
    g["frontier"].x = torch.tensor(
        [[0.2, 0.2, 0, 0, 0, 0, 0, 0, 0], [0.8, 0.8, 0, 0, 0, 0, 0, 0, 0]],
        dtype=torch.float32,
    )
    g["robot", "to", "frontier"].edge_index = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=torch.long)
    g["robot", "to", "frontier"].edge_attr = torch.ones(4, AUX_EDGE_DIM, dtype=torch.float32) * 0.5
    hist = {
        "history_target_xy": torch.tensor([[[2.0, 2.0]], [[8.0, 8.0]]], dtype=torch.float32),
        "history_target_present": torch.ones(2, 1, dtype=torch.bool),
        "history_target_changed": torch.zeros(2, 1, dtype=torch.bool),
        "history_mask": torch.ones(2, 1, dtype=torch.bool),
        "map_bounds_xy": (0.0, 10.0, 0.0, 10.0),
    }
    return g, hist


def test_debias_locked_shortcut_toggle(monkeypatch):
    g, hist = _dummy_graph_and_history()
    sw_start = AUX_EDGE_DIM + 5  # 7 edge + 5 resource
    sw_end = sw_start + SWITCH_FEATURE_DIM

    monkeypatch.delenv("V13_DEBIAS_LOCKED_SHORTCUT", raising=False)
    feat_raw = build_aux_pair_features(g, history_data=hist)
    assert float(feat_raw[:, :, sw_start:sw_end].abs().sum()) > 0.0

    monkeypatch.setenv("V13_DEBIAS_LOCKED_SHORTCUT", "1")
    feat_deb = build_aux_pair_features(g, history_data=hist)
    assert feat_deb.shape == feat_raw.shape
    # The 3-D switch semantic slice is neutralized to exact zero
    assert torch.equal(feat_deb[:, :, sw_start:sw_end], torch.zeros_like(feat_deb[:, :, sw_start:sw_end]))
    # All non-switch dims remain bit-identical
    assert torch.equal(feat_deb[:, :, :sw_start], feat_raw[:, :, :sw_start])
    assert torch.equal(feat_deb[:, :, sw_end:], feat_raw[:, :, sw_end:])
    # Direct switch_semantic_features (used by explicit Physical Switch head) is unaffected
    direct_sw = switch_semantic_features(g, hist, 2, 2, device=torch.device("cpu"), dtype=torch.float32)
    assert float(direct_sw.abs().sum()) > 0.0
