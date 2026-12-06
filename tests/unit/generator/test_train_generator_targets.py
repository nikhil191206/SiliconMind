"""Guards of experiments/train_generator.py (task N0.3, Decision D14): only real, legalized, zero-violation
placements may be training targets, and held-out chips are never trained on. Placements here are tiny TEST FIXTURES
that exercise the validators; they are never written to data/processed and never used to train anything."""

import json
import sys

import pytest

from experiments import train_generator as tg
from shared.schemas.circuit_graph import CircuitGraph, CircuitNode, Die, NodeType
from shared.schemas.placement import GenerationMetadata, Orientation, PlacementEntry, PlacementJSON


def _graph():
    nodes = [CircuitNode(node_id=i, type=NodeType.STD_CELL, width=2.0, height=2.0, pin_count=1) for i in range(3)]
    return CircuitGraph(design_name="toy", nodes=nodes, hyperedges=[], die=Die(width=20.0, height=20.0))


def _placement(xy, legalized=True):
    return PlacementJSON(
        design_name="toy",
        placements=[PlacementEntry(node_id=i, x=x, y=y, orientation=Orientation.N) for i, (x, y) in enumerate(xy)],
        generation_metadata=GenerationMetadata(model_variant="fixture", seed=0, is_legalized=legalized),
    )


def _write(tmp_path, pl):
    path = tmp_path / "dreamplace_seed0.json"
    path.write_text(pl.model_dump_json())
    return path


def test_accepts_legalized_overlap_free_placement(tmp_path):
    path = _write(tmp_path, _placement([(0, 0), (4, 0), (8, 0)]))
    assert tg.load_valid_target(_graph(), path).design_name == "toy"


def test_rejects_unlegalized_placement(tmp_path):
    with pytest.raises(tg.InvalidTargetError, match="is_legalized"):
        tg.load_valid_target(_graph(), _write(tmp_path, _placement([(0, 0), (4, 0), (8, 0)], legalized=False)))


def test_rejects_all_cells_at_origin_the_ispd02_def_situation(tmp_path):
    with pytest.raises(tg.InvalidTargetError, match="legality violations"):
        tg.load_valid_target(_graph(), _write(tmp_path, _placement([(0, 0), (0, 0), (0, 0)])))


def test_rejects_node_order_mismatch(tmp_path):
    pl = _placement([(0, 0), (4, 0), (8, 0)])
    pl.placements.reverse()
    with pytest.raises(tg.InvalidTargetError, match="node ids"):
        tg.load_valid_target(_graph(), _write(tmp_path, pl))


def test_target_tensor_is_die_normalised_and_clipped():
    t = tg.target_tensor(_graph(), _placement([(0, 0), (10, 5), (40, -3)]))
    assert t.shape == (3, 2)
    assert t[1].tolist() == [0.5, 0.25] and t[2].tolist() == [1.0, 0.0]


def test_refuses_to_train_on_held_out_chip(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_generator", "--designs", "ibm17", "--no-wandb", "--device", "cpu"])
    monkeypatch.setattr(tg, "discover_placements", lambda: {"ibm17": []})
    with pytest.raises(SystemExit, match="held-out"):
        tg.main()


def test_refuses_to_run_without_any_real_targets(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_generator", "--no-wandb", "--device", "cpu"])
    monkeypatch.setattr(tg, "discover_placements", lambda: {})
    with pytest.raises(SystemExit, match="no training targets"):
        tg.main()
