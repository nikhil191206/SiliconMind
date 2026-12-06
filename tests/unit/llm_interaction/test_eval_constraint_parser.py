"""Tests for experiments/eval_constraint_parser.py: metric arithmetic on hand-made cases, the test-split gate,
LLM/heuristic separation, error handling, and an end-to-end CLI run on fixture graphs.

The graphs here are synthetic fixtures, used only inside this test module (never as labeled data or results)."""

import hashlib
import json
from pathlib import Path

import pytest

from experiments import eval_constraint_parser as ev
from shared.schemas.circuit_graph import CircuitGraph, CircuitHyperedge, CircuitNode, Die, NodeType
from shared.schemas.constraint import (
    ConstraintObject, ConstraintReference, ConstraintType, ReferenceType, RegionBoundingBox, Strength,
)
from shared.schemas.placement import GenerationMetadata, Orientation, PlacementEntry, PlacementJSON

DIE = 1000.0


def constraint(ctype, affected, ref_type, ref_value, strength="SOFT", conf=0.9):
    return ConstraintObject(
        source_request="x", frozen_node_ids=[], affected_node_ids=affected, constraint_type=ConstraintType(ctype),
        reference=ConstraintReference(type=ReferenceType(ref_type), value=ref_value), strength=Strength(strength),
        confidence=conf,
    )


def example(i, ctype, affected=(), ref=None, strength="SOFT"):
    unclear = ctype == "UNCLEAR"
    return {"id": f"r{i}", "expected": {
        "constraint_type": ctype, "affected_node_ids": list(affected), "reference": None if unclear else ref,
        "strength": None if unclear else strength, "requires_clarification": unclear}}


EDGE_FRACTION = {"type": "REGION", "value": {"x_min": 0, "y_min": 0, "x_max": 0.1, "y_max": 1, "units": "die_fraction"}}


@pytest.fixture
def five_scores():
    return [
        ev.score_example(example(1, "MOVE_AWAY_FROM", [1], {"type": "NODE", "value": 2}),
                         constraint("MOVE_AWAY_FROM", [1], "NODE", 2, conf=0.9), DIE, DIE),
        ev.score_example(example(2, "MOVE_TOWARD", [3], EDGE_FRACTION),
                         constraint("MOVE_TOWARD", [3], "REGION", RegionBoundingBox(x_min=0, y_min=0, x_max=100, y_max=1000), conf=0.8), DIE, DIE),
        ev.score_example(example(3, "UNCLEAR"), constraint("UNCLEAR", [], "NODE", 0, conf=0.2), DIE, DIE),
        ev.score_example(example(4, "UNCLEAR"), constraint("MOVE_AWAY_FROM", [5], "NODE", 6, conf=0.9), DIE, DIE),
        ev.score_example(example(5, "MOVE_AWAY_FROM", [1], {"type": "NODE", "value": 2}),
                         constraint("UNCLEAR", [], "NODE", 0, conf=0.3), DIE, DIE),
    ]


def test_metrics_match_the_hand_computed_values(five_scores):
    m = ev.compute_metrics(five_scores)
    assert m["f1/MOVE_AWAY_FROM"] == pytest.approx(0.5)
    assert m["precision/MOVE_AWAY_FROM"] == pytest.approx(0.5) and m["recall/MOVE_AWAY_FROM"] == pytest.approx(0.5)
    assert m["f1/MOVE_TOWARD"] == pytest.approx(1.0)
    assert m["f1/UNCLEAR"] == pytest.approx(0.5)
    assert m["f1/FORBID_REGION"] is None  # no support and never predicted
    assert m["type_macro_f1"] == pytest.approx(2 / 3)  # classes with support: AWAY .5, TOWARD 1, UNCLEAR .5
    assert m["type_micro_f1"] == pytest.approx(0.6)
    assert m["affected_precision"] == pytest.approx(2 / 3) and m["affected_recall"] == pytest.approx(2 / 3)
    assert m["affected_exact_match"] == pytest.approx(0.6)
    assert m["reference_exact_match"] == pytest.approx(2 / 3)  # rows 1, 2, 5 carry a reference; row 5 got it wrong
    assert m["strength_accuracy"] == pytest.approx(1.0)
    assert m["clarification_precision"] == pytest.approx(0.5) and m["clarification_recall"] == pytest.approx(0.5)
    assert m["clarification_f1"] == pytest.approx(0.5)
    assert m["confidence_mean_correct"] == pytest.approx((0.9 + 0.8 + 0.2) / 3)
    assert m["confidence_mean_incorrect"] == pytest.approx(0.6)
    assert m["fully_correct_rate"] == pytest.approx(0.6)


def test_region_reference_needs_iou_of_half_in_die_fractions():
    ex = example(1, "MOVE_TOWARD", [3], EDGE_FRACTION)
    wide = constraint("MOVE_TOWARD", [3], "REGION", RegionBoundingBox(x_min=0, y_min=0, x_max=500, y_max=1000))
    close = constraint("MOVE_TOWARD", [3], "REGION", RegionBoundingBox(x_min=0, y_min=0, x_max=150, y_max=1000))
    node = constraint("MOVE_TOWARD", [3], "NODE", 3)
    assert ev.score_example(ex, wide, DIE, DIE)["reference_correct"] is False  # IoU 0.2
    assert ev.score_example(ex, close, DIE, DIE)["reference_correct"] is True  # IoU 0.667
    assert ev.score_example(ex, node, DIE, DIE)["reference_correct"] is False  # wrong reference type


def test_region_fractions_use_each_axis_of_a_non_square_die():
    ex = example(1, "PREFER_REGION", [3], {"type": "REGION", "value": {"x_min": 0, "y_min": 0.75, "x_max": 0.25, "y_max": 1, "units": "die_fraction"}})
    pred = constraint("PREFER_REGION", [3], "REGION", RegionBoundingBox(x_min=0, y_min=600, x_max=500, y_max=800))
    assert ev.score_example(ex, pred, 2000.0, 800.0)["reference_correct"] is True


def test_undefined_metrics_are_none_not_zero():
    m = ev.compute_metrics([ev.score_example(example(1, "UNCLEAR"), constraint("UNCLEAR", [], "NODE", 0, conf=0.1), DIE, DIE)])
    assert m["reference_exact_match"] is None and m["strength_accuracy"] is None
    assert m["clarification_precision"] == 1.0 and m["confidence_gap"] is None
    assert ev.compute_metrics([]) == {"n": 0.0}


def test_summary_reports_mean_std_over_repeats_and_a_deterministic_ci(five_scores):
    perfect = [dict(s, type_correct=True) for s in five_scores]
    s1 = ev.summarize([five_scores, perfect], n_boot=200, seed=3)
    s2 = ev.summarize([five_scores, perfect], n_boot=200, seed=3)
    assert s1 == s2  # reproducible
    micro = s1["type_micro_f1"]
    assert micro["mean"] == pytest.approx((0.6 + 1.0) / 2) and micro["std"] > 0
    lo, hi = micro["ci95"]
    assert 0 <= lo <= micro["mean"] <= hi <= 1
    assert ev.summarize([five_scores], n_boot=0)["type_micro_f1"]["std"] == 0.0


# ---- gate on the held-out test split -------------------------------------------------------------------------

@pytest.fixture
def labeled_dir(tmp_path):
    body = b'{"id": "t-1"}\n'
    (tmp_path / "constraint_pairs_test.jsonl").write_bytes(body)
    (tmp_path / "constraint_pairs_test.sha256").write_text(hashlib.sha256(body).hexdigest() + "\n")
    return tmp_path


def test_test_split_needs_the_final_flag(labeled_dir):
    with pytest.raises(ev.TestSplitNotAllowedError, match="--final"):
        ev.check_test_split_allowed(False, labeled_dir, tag_exists=lambda t: True)


def test_test_split_needs_the_freeze_tag(labeled_dir):
    with pytest.raises(ev.TestSplitNotAllowedError, match="llm-freeze-v1"):
        ev.check_test_split_allowed(True, labeled_dir, tag_exists=lambda t: False)


def test_test_split_needs_the_frozen_hash(labeled_dir):
    (labeled_dir / "constraint_pairs_test.jsonl").write_bytes(b'{"id": "edited"}\n')
    with pytest.raises(ev.TestSplitNotAllowedError, match="SHA-256"):
        ev.check_test_split_allowed(True, labeled_dir, tag_exists=lambda t: True)


def test_test_split_allowed_when_every_condition_holds(labeled_dir):
    ev.check_test_split_allowed(True, labeled_dir, tag_exists=lambda t: t == "llm-freeze-v1")


def test_cli_refuses_the_test_split_without_final(tmp_path):
    with pytest.raises(ev.TestSplitNotAllowedError):
        ev.main(["--split", "test", "--path", "heuristic", "--out-dir", str(tmp_path)])


# ---- running the parsers -------------------------------------------------------------------------------------

def fixture_graph(n=20_000):
    nodes = [CircuitNode(node_id=i, type=NodeType.STD_CELL, width=1.0, height=1.0, pin_count=2) for i in range(n)]
    return CircuitGraph(design_name="fixture", nodes=nodes,
                        hyperedges=[CircuitHyperedge(net_id=0, driver_node=0, sink_nodes=[1])], die=Die(width=DIE, height=DIE))


def fixture_placement(graph):
    return PlacementJSON(
        design_name="fixture",
        placements=[PlacementEntry(node_id=i, x=float(i % 100), y=float(i // 100 % 100), orientation=Orientation.N) for i in range(graph.num_nodes)],
        generation_metadata=GenerationMetadata(model_variant="fixture", seed=0, is_legalized=True),
    )


@pytest.fixture
def provider():
    graph = fixture_graph()
    return ev.ContextProvider(graph_loader=lambda d: graph, placement_loader=lambda d, ref, g: (fixture_placement(g), "grid_stand_in"))


ROWS = [
    {"id": "a", "design": "ibm01", "request": "Move node 4021 away from node 87.", "context": {"node_ids": [4021, 87], "placement_ref": "x"},
     "expected": example(1, "MOVE_AWAY_FROM", [4021], {"type": "NODE", "value": 87})["expected"], "notes": ""},
    {"id": "b", "design": "ibm01", "request": "Move that block.", "context": {"node_ids": [], "placement_ref": "x"},
     "expected": example(2, "UNCLEAR")["expected"], "notes": ""},
]


def test_heuristic_path_is_scored_and_labelled(provider):
    result, records = ev.evaluate(ROWS, provider, "heuristic", 1, "v1", None, 50, 0, 0, 0.0, 0.0, False)
    assert result["path"] == "heuristic" and result["prompt_version"] is None and result["n_errors"] == 0
    assert result["metrics"]["type_micro_f1"]["mean"] == 1.0
    assert {r["path"] for r in records} == {"heuristic"} and result["placement_sources"] == {"grid_stand_in": 2}


def test_llm_path_without_credentials_stops_instead_of_using_the_heuristic(provider, monkeypatch):
    from shared.llm_client import NoLLMCredentialsError

    for var in ("GROQ_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(NoLLMCredentialsError):
        ev.evaluate(ROWS, provider, "llm", 1, "v1", None, 0, 0, 0, 0.0, 0.0, False)


def test_llm_errors_are_retried_then_reported_and_block_the_run(provider, monkeypatch):
    from tests.unit.llm_interaction.test_constraint_parser_grounding import fake_resolved

    calls = []
    resolved = fake_resolved({}, calls=calls, raises=TimeoutError("rate limited"))
    monkeypatch.setattr("shared.llm_client.resolve_llm_client", lambda api_key=None, model=None: resolved)
    with pytest.raises(RuntimeError, match="failed after retries"):
        ev.evaluate(ROWS, provider, "llm", 1, "v1", None, 0, 0, retries=2, backoff_seconds=0.0, sleep_seconds=0.0, allow_errors=False)
    assert len(calls) == 6  # 2 rows x (first try + 2 retries); the pass finishes, then the run is refused

    calls.clear()
    result, records = ev.evaluate(ROWS, provider, "llm", 1, "v1", None, 0, 0, 1, 0.0, 0.0, allow_errors=True)
    assert result["n_errors"] == 2 and result["n_scored_examples"] == 0 and all("error" in r for r in records)


def test_llm_path_records_model_and_runs_each_repeat(provider, monkeypatch):
    from tests.unit.llm_interaction.test_constraint_parser_grounding import fake_resolved

    reply = {"affected_node_ids": [4021], "constraint_type": "MOVE_AWAY_FROM", "reference_type": "NODE",
             "reference_node_id": 87, "strength": "SOFT", "confidence": 0.9}
    calls = []
    monkeypatch.setattr("shared.llm_client.resolve_llm_client", lambda api_key=None, model=None: fake_resolved(reply, calls=calls))
    result, records = ev.evaluate(ROWS[:1], provider, "llm", 3, "v1", None, 20, 0, 0, 0.0, 0.0, False)
    assert len(calls) == 3 and result["repeats"] == 3 and result["model"] == "fake-model"
    assert result["prompt_version"] == "v1" and result["metrics"]["fully_correct_rate"]["mean"] == 1.0
    assert result["prompt_tokens_total"] == 300


def test_validate_against_graphs_flags_ids_that_do_not_exist(provider):
    bad = dict(ROWS[0], id="bad", expected=example(9, "MOVE_AWAY_FROM", [25_000], {"type": "NODE", "value": 87})["expected"])
    problems = ev.validate_against_graphs([ROWS[0], bad], provider)
    assert len(problems) == 1 and "bad" in problems[0] and "25000" in problems[0]
    outside = dict(ROWS[1], id="u", notes="node id outside the design", context={"node_ids": [5], "placement_ref": "x"})
    assert "outside the design" in ev.validate_against_graphs([outside], provider)[0]


def test_cli_runs_the_real_dev_file_end_to_end_with_the_heuristic(tmp_path, monkeypatch):
    graph = fixture_graph()
    monkeypatch.setattr(ev, "default_graph_loader", lambda d: graph)
    rc = ev.main(["--split", "dev", "--path", "heuristic", "--bootstrap", "30", "--out-dir", str(tmp_path)])
    assert rc == 0
    result = json.loads((tmp_path / "constraint_eval_dev_heuristic.json").read_text())
    assert result["n_examples"] == 40 and result["split"] == "dev" and result["path"] == "heuristic"
    assert result["dataset_sha256"] == hashlib.sha256((ev.DEFAULT_LABELED_DIR / "constraint_pairs_dev.jsonl").read_bytes()).hexdigest()
    assert 0 <= result["metrics"]["type_micro_f1"]["mean"] <= 1
    lines = (tmp_path / "constraint_eval_dev_heuristic_predictions.jsonl").read_text().splitlines()
    assert len(lines) == 40 and "pred" in json.loads(lines[0])
