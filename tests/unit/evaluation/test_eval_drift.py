"""Tests for experiments/eval_drift.py. All generators and legalizers here are fakes with known behaviour, and every
record they produce lives in pytest's tmp_path: they test the harness, they are not results."""

import csv
import random

import pytest

from experiments import eval_drift as ed
from modules.evaluation import aggregate as agg
from modules.evaluation.records import load_records, write_record
from shared.mocks.mock_circuit_graph import make_mock_circuit_graph
from shared.schemas.placement import GenerationMetadata, PlacementEntry, PlacementJSON

PROV = {"git_commit": "test", "checkpoint_path": None, "checkpoint_sha256": None, "hardware": "test"}


def graph_with_die(w=100.0, h=100.0):
    g = make_mock_circuit_graph()
    return g.model_copy(update={"die": g.die.model_copy(update={"width": w, "height": h})})


def placement_of(graph, xy, legalized=False):
    return PlacementJSON(
        design_name=graph.design_name,
        placements=[PlacementEntry(node_id=n.node_id, x=xy[n.node_id][0], y=xy[n.node_id][1], orientation="N") for n in graph.nodes],
        generation_metadata=GenerationMetadata(model_variant="fake", seed=0, is_legalized=legalized),
    )


def scatter(graph, seed):
    rng = random.Random(seed)
    return {n.node_id: (rng.uniform(0, graph.die.width), rng.uniform(0, graph.die.height)) for n in graph.nodes}


def good_generate(graph, frozen, guidance, seed):
    """Moves every node it is allowed to move, copies frozen entries verbatim (like the real generator)."""
    xy = scatter(graph, seed)
    placement = placement_of(graph, xy)
    by_id = {f.node_id: f for f in frozen}
    placement.placements = [by_id.get(p.node_id, p) for p in placement.placements]
    return placement


def identity_legalize(placement, graph):
    return placement, {"hpwl": 1.0, "congestion_overflow": 0.5, "legality_violations": 0, "runtime_seconds": 0.1}


# --------------------------------------------------------------------------------------------------- arithmetic
def test_displacement_is_normalized_per_axis_on_a_non_square_die():
    a, b = PlacementEntry(node_id=0, x=0, y=0, orientation="N"), PlacementEntry(node_id=0, x=100, y=0, orientation="N")
    assert ed.normalized_displacement(a, b, 1000.0, 200.0) == pytest.approx(0.1)
    c = PlacementEntry(node_id=0, x=0, y=100, orientation="N")
    assert ed.normalized_displacement(a, c, 1000.0, 200.0) == pytest.approx(0.5)


def test_threshold_is_strictly_greater_than():
    g = graph_with_die()
    base = {n.node_id: (50.0, 50.0) for n in g.nodes}
    moved = dict(base)
    moved[0], moved[1] = (51.0, 50.0), (51.01, 50.0)  # exactly 0.01 and just over, on a 100 wide die
    frac, ids = ed.drift_between(placement_of(g, base), placement_of(g, moved), {0, 1, 2, 3}, 100.0, 100.0)
    assert ids == [1] and frac == 0.25


def test_empty_never_touched_set_has_zero_drift():
    g = graph_with_die()
    p = placement_of(g, scatter(g, 0))
    assert ed.drift_between(p, p, set(), 100.0, 100.0) == (0.0, [])


def test_exact_changes_has_no_tolerance():
    g = graph_with_die()
    xy = scatter(g, 1)
    tweaked = dict(xy)
    tweaked[2] = (xy[2][0] + 1e-9, xy[2][1])
    assert ed.exact_changes(placement_of(g, xy), placement_of(g, tweaked), [0, 1, 2]) == [2]


# --------------------------------------------------------------------------------------------------- edit generator
def test_every_generated_edit_is_valid_and_reproducible():
    g = graph_with_die()
    for seed in range(200):
        c = ed.generate_edit(g, random.Random(seed))
        ed.validate_edit(c, g)
        assert c.constraint_type != ed.ConstraintType.UNCLEAR and not c.requires_clarification()
        again = ed.generate_edit(g, random.Random(seed))
        assert c.affected_node_ids == again.affected_node_ids and c.reference == again.reference


def test_edit_generator_covers_node_and_region_references():
    g = graph_with_die()
    kinds = {ed.generate_edit(g, random.Random(s)).reference.type.value for s in range(60)}
    assert kinds == {"NODE", "REGION"}


def test_regions_are_inside_the_die():
    g = graph_with_die(300.0, 120.0)
    for s in range(100):
        c = ed.generate_edit(g, random.Random(s))
        if c.reference.type.value == "REGION":
            r = c.reference.value
            assert 0 <= r.x_min < r.x_max <= 300.0 and 0 <= r.y_min < r.y_max <= 120.0


def test_validate_edit_rejects_inconsistent_constraints():
    g = graph_with_die()
    c = ed.generate_edit(g, random.Random(0))
    with pytest.raises(ValueError, match="complement"):
        ed.validate_edit(c.model_copy(update={"frozen_node_ids": c.frozen_node_ids[:-1]}), g)
    with pytest.raises(ValueError, match="empty or out-of-range"):
        ed.validate_edit(c.model_copy(update={"affected_node_ids": []}), g)


# --------------------------------------------------------------------------------------------------- arms
def run_both(graph, generate_fn, legalize_fn, n_edits=3, seed=0):
    return ed.run_design_seed(graph, seed, n_edits, generate_fn, legalize_fn, "test", "drift_unit", "fake", PROV)


def by_method(records):
    return {r.method: r for r in records}


def test_real_freeze_mechanism_gives_zero_drift_and_no_freeze_gives_large_drift():
    g = graph_with_die()
    recs = by_method(run_both(g, good_generate, identity_legalize))
    f, nf = recs["drift_freeze"], recs["drift_no_freeze"]
    assert f.verification_status == "verified" and f.unexpected_moves == []
    assert f.drift_cumulative == 0.0 and f.drift_step_raw_mean == 0.0 and f.drift_step_legalized_mean == 0.0
    assert nf.verification_status == "verified" and nf.drift_cumulative > 0.5
    assert nf.drift_step_raw_mean > 0.5  # the ablation shows what the freeze buys


def test_both_arms_share_the_same_baseline_and_edits():
    g = graph_with_die()
    recs = by_method(run_both(g, good_generate, identity_legalize))
    f, nf = recs["drift_freeze"], recs["drift_no_freeze"]
    assert [s["n_affected"] for s in f.drift_per_step] == [s["n_affected"] for s in nf.drift_per_step]
    assert f.drift_cumulative_n_never_touched == nf.drift_cumulative_n_never_touched


def test_a_generator_that_moves_a_frozen_node_is_caught_and_excluded(tmp_path):
    g = graph_with_die()

    def leaky(graph, frozen, guidance, seed):
        p = good_generate(graph, frozen, guidance, seed)
        if frozen:  # nudge one frozen node by far less than the drift threshold
            victim = frozen[0].node_id
            p.placements = [q.model_copy(update={"x": q.x + 1e-6}) if q.node_id == victim else q for q in p.placements]
        return p

    recs = by_method(run_both(g, leaky, identity_legalize))
    f = recs["drift_freeze"]
    assert f.drift_step_raw_mean == 0.0  # below the 0.01 threshold, so drift alone would NOT have flagged it
    assert f.unexpected_moves and all(set(m) == {"step", "node_id"} for m in f.unexpected_moves)
    assert f.verification_status.startswith("invalid: generator moved")
    assert recs["drift_no_freeze"].unexpected_moves == []  # nothing is guaranteed in the ablation arm

    for r in recs.values():
        write_record(tmp_path, r)
    loaded, malformed = load_records(tmp_path)
    rows, excluded = agg.select_reportable(loaded, malformed, allowed_seeds=range(10))
    assert {lr.record.method for lr in rows} == {"drift_no_freeze"}
    assert any("invalid: generator moved" in e.reason for e in excluded)


def test_legalizer_displacement_of_frozen_nodes_shows_up_after_legalization_only():
    g = graph_with_die()

    def shifting_legalize(placement, graph):
        moved = [p.model_copy(update={"x": min(p.x + 5.0, graph.die.width)}) for p in placement.placements]
        return placement.model_copy(update={"placements": moved}), {
            "hpwl": 1.0, "congestion_overflow": 0.5, "legality_violations": 0, "runtime_seconds": 0.1}

    f = by_method(run_both(g, good_generate, shifting_legalize))["drift_freeze"]
    assert f.drift_step_raw_mean == 0.0 and f.unexpected_moves == []
    assert f.drift_step_legalized_mean > 0.5 and f.verification_status == "verified"


def test_slow_creep_is_invisible_per_step_but_visible_cumulatively():
    g = graph_with_die()
    edits = [ed.generate_edit(g, random.Random(s)) for s in range(2)]
    # pick edits that leave at least one node never touched across both steps
    never = set(n.node_id for n in g.nodes) - set(edits[0].affected_node_ids) - set(edits[1].affected_node_ids)
    assert never, "fixture assumption: 8 nodes, small affected sets"

    def creeping_legalize(placement, graph):  # 0.6 % of the die per step, under the 1 % threshold
        moved = [p.model_copy(update={"x": p.x + 0.6}) for p in placement.placements]
        return placement.model_copy(update={"placements": moved}), {
            "hpwl": 1.0, "congestion_overflow": 0.5, "legality_violations": 0, "runtime_seconds": 0.1}

    base = placement_of(g, {n.node_id: (10.0, 10.0) for n in g.nodes})
    res = ed.run_arm("freeze", g, base, edits, 0, good_generate, creeping_legalize)
    assert all(s.drift_legalized == 0.0 for s in res.steps)  # each step alone is under the threshold
    assert res.cumulative_drift == 1.0 and res.n_cumulative_never_touched == len(never)  # 1.2 % over two steps


def test_cumulative_set_excludes_every_node_touched_in_any_step():
    g = graph_with_die()
    edits = [ed.generate_edit(g, random.Random(s)) for s in (3, 4, 5)]
    touched = set().union(*[set(e.affected_node_ids) for e in edits])
    base = placement_of(g, scatter(g, 0))
    res = ed.run_arm("freeze", g, base, edits, 0, good_generate, identity_legalize)
    assert res.n_cumulative_never_touched == len(g.nodes) - len(touched)


def test_unavailable_legalizer_gives_unverified_records_with_the_reason():
    g = graph_with_die()

    def no_tool(placement, graph):
        raise RuntimeError("DREAMPlace not installed")

    recs = run_both(g, good_generate, no_tool)
    assert len(recs) == 2
    for r in recs:
        assert r.verification_status == "unavailable: RuntimeError: DREAMPlace not installed"
        assert r.hpwl is None and r.drift_cumulative is None


def test_legalizer_leaving_violations_makes_the_record_invalid():
    g = graph_with_die()

    def dirty(placement, graph):
        return placement, {"hpwl": 1.0, "congestion_overflow": 0.5, "legality_violations": 4, "runtime_seconds": 0.1}

    for r in run_both(g, good_generate, dirty):
        assert r.verification_status.startswith("invalid: legalized layout")


def test_generator_returning_wrong_node_ids_is_an_error_not_a_number():
    g = graph_with_die()

    def short(graph, frozen, guidance, seed):
        p = good_generate(graph, frozen, guidance, seed)
        return p.model_copy(update={"placements": p.placements[:-1]})

    with pytest.raises(ValueError, match="do not match the graph"):
        run_both(g, short, identity_legalize)


# --------------------------------------------------------------------------------------------------- end to end
def test_records_follow_the_result_contract_and_aggregate_with_the_drift_metric(tmp_path):
    results, out = tmp_path / "results", tmp_path / "results" / "_tables"
    g = graph_with_die()
    for seed in range(5):
        for r in ed.run_design_seed(g, seed, 3, good_generate, identity_legalize, "test", "drift_unit", "fake", PROV):
            path = write_record(results, r)
    assert path.name == "result_mock_toy_design_seed4.json" and path.parent.name == "drift_unit_no_freeze"
    assert len(list(results.rglob("result_*.json"))) == 10  # 5 seeds x 2 arms, none overwritten
    rc = agg.main(["--results", str(results), "--out", str(out), "--compare", "drift_freeze:drift_no_freeze",
                   "--metric", "drift_cumulative"])
    assert rc == 0
    comp = list(csv.reader(open(out / "comparisons.csv", newline="")))
    assert comp[1][0] == "drift_freeze vs drift_no_freeze" and comp[1][1] == "drift_cumulative"
    assert comp[1][3] == "5" and "fewer than 2" not in ",".join(comp[1])  # 5 paired (design, seed) samples
    assert not (out / "runtime.csv").exists()  # multi-edit runtimes are not mixed into the E8 runtime table
