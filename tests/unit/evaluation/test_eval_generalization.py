"""Tests for experiments/eval_generalization.py with fake generators and legalizers. Records are synthetic
fixtures in tmp_path, not results."""

import pytest

from experiments import eval_generalization as eg
from modules.evaluation.records import LoadedRecord, ResultRecord, write_record
from shared.mocks.mock_circuit_graph import make_mock_circuit_graph
from shared.schemas.placement import GenerationMetadata, PlacementEntry, PlacementJSON

PROV = {"git_commit": "t", "checkpoint_path": None, "checkpoint_sha256": None, "hardware": "t"}
TRAIN = ["ibm01", "ibm02", "ibm03"]
TEST = ["ibm17", "ibm18"]


# ------------------------------------------------------------------------------------------------ leakage
def test_leakage_into_test_chips_raises():
    with pytest.raises(eg.LeakageError, match="ibm17"):
        eg.check_no_leakage(["ibm01", "ibm17"], TEST, ["ariane"])


def test_leakage_of_ariane_raises():
    with pytest.raises(eg.LeakageError, match="ariane"):
        eg.check_no_leakage(["ibm01", "ariane"], TEST, ["ariane"])


def test_checkpoint_without_recorded_train_designs_is_refused():
    for missing in (None, []):
        with pytest.raises(eg.LeakageError, match="does not record"):
            eg.check_no_leakage(missing, TEST, ["ariane"])


def test_clean_checkpoint_passes():
    eg.check_no_leakage(TRAIN, TEST, ["ariane"])


def test_real_config_split_has_no_overlap_and_the_current_training_run_is_clean():
    import yaml
    from pathlib import Path

    cfg = yaml.safe_load(open(Path(eg.REPO_ROOT) / "config" / "shared_config.yaml"))["dataset_split"]
    assert not set(cfg["train_chips"]) & set(cfg["test_chips"])
    from experiments.train_generator import TRAIN_DESIGNS

    eg.check_no_leakage(TRAIN_DESIGNS, cfg["test_chips"], cfg["macro_designs"])


def test_split_assignment():
    out = eg.assign_splits(["ibm01", "ibm13", "ibm17"], ["ibm01", "ibm02", "ibm13"], ["ibm17"], ["ibm01", "ibm02"])
    assert out == {"ibm01": "train", "ibm13": "supplementary", "ibm17": "test"}
    with pytest.raises(ValueError, match="macro"):
        eg.assign_splits(["ariane"], ["ibm01"], ["ibm17"], ["ibm01"], ["ariane"])
    with pytest.raises(ValueError, match="neither"):
        eg.assign_splits(["nonsense"], ["ibm01"], ["ibm17"], ["ibm01"])


# ------------------------------------------------------------------------------------------------ run
def fake_generate(graph, frozen, guidance, seed):
    return PlacementJSON(
        design_name=graph.design_name,
        placements=[PlacementEntry(node_id=n.node_id, x=1.0, y=1.0, orientation="N") for n in graph.nodes],
        generation_metadata=GenerationMetadata(model_variant="fake", seed=seed),
    )


def ok_legalize(placement, graph):
    return placement, {"hpwl": 120.0, "congestion_overflow": 0.1, "legality_violations": 0, "runtime_seconds": 0.5}


def test_ratio_and_inference_time_are_recorded():
    g = make_mock_circuit_graph()
    r = eg.run_design_seed(g, 0, "test", fake_generate, ok_legalize, 100.0, "gen_x", "gen_dehnn", "fake", PROV)
    assert r.verification_status == "verified" and r.hpwl_ratio == pytest.approx(1.2)
    assert r.inference_seconds >= 0 and r.num_nodes == len(g.nodes) and r.split == "test"


def test_no_reference_means_no_ratio_not_a_made_up_one():
    r = eg.run_design_seed(make_mock_circuit_graph(), 0, "test", fake_generate, ok_legalize, None, "e", "m", "f", PROV)
    assert r.hpwl_ratio is None


def test_missing_legalizer_gives_an_unverified_record_that_still_has_the_inference_time():
    def none(p, g):
        raise RuntimeError("no DREAMPlace")

    r = eg.run_design_seed(make_mock_circuit_graph(), 0, "test", fake_generate, none, 100.0, "e", "m", "f", PROV)
    assert r.verification_status.startswith("unavailable: RuntimeError") and r.hpwl is None
    assert r.inference_seconds is not None and r.hpwl_ratio is None


# ------------------------------------------------------------------------------------------------ summary
def rows_from(ratios):
    """ratios: {(design, split): [ratio per seed]}"""
    out = []
    for (design, split), vals in ratios.items():
        for seed, v in enumerate(vals):
            rec = ResultRecord(
                experiment_name="e", module="generator", method="gen_dehnn", design_name=design, split=split,
                seed=seed, hpwl=v * 100, congestion_overflow=0.1, legality_violations=0, runtime_seconds=1.0,
                verification_status="verified", hpwl_ratio=v, inference_seconds=1.0 + seed, num_nodes=100 * (len(design)),
            )
            out.append(LoadedRecord(path=None, record=rec))
    return out


def test_gap_is_test_minus_train_over_design_means():
    rows = rows_from({("a", "train"): [1.0] * 6, ("b", "train"): [1.2] * 6, ("c", "test"): [1.5] * 6, ("d", "test"): [1.7] * 6})
    s = eg.summarize_gap(rows, "gen_dehnn")
    assert s.train_mean == pytest.approx(1.1) and s.test_mean == pytest.approx(1.6) and s.gap == pytest.approx(0.5)
    assert s.gap_ci95[0] <= s.gap <= s.gap_ci95[1] and s.n_seeds == 6
    assert s.paired_p == pytest.approx(0.03125) and s.paired_verdict == "gap significant"


def test_five_seeds_are_reported_as_underpowered_not_as_a_verdict():
    rows = rows_from({("a", "train"): [1.0] * 5, ("c", "test"): [2.0] * 5})
    s = eg.summarize_gap(rows, "gen_dehnn")
    assert s.paired_p == pytest.approx(0.0625) and s.paired_verdict.startswith("underpowered")
    assert "very wide" in s.note


def test_identical_train_and_test_ratios_give_no_gap():
    rows = rows_from({("a", "train"): [1.0] * 6, ("c", "test"): [1.0] * 6})
    s = eg.summarize_gap(rows, "gen_dehnn")
    assert s.gap == 0.0 and s.paired_verdict == "identical"


def test_supplementary_designs_and_missing_ratios_stay_out_of_the_gap():
    rows = rows_from({("a", "train"): [1.0] * 6, ("c", "test"): [2.0] * 6, ("s", "supplementary"): [9.0] * 6})
    assert eg.summarize_gap(rows, "gen_dehnn").gap == pytest.approx(1.0)
    none = rows_from({("a", "train"): [1.0] * 6})
    assert eg.summarize_gap(none, "gen_dehnn").note.startswith("need at least one train and one test")


def test_bootstrap_is_reproducible():
    rows = rows_from({("a", "train"): [1.0] * 6, ("b", "train"): [1.4] * 6, ("c", "test"): [1.5] * 6, ("d", "test"): [2.1] * 6})
    assert eg.summarize_gap(rows, "gen_dehnn", 3).gap_ci95 == eg.summarize_gap(rows, "gen_dehnn", 3).gap_ci95


def test_inference_time_table_is_ordered_by_size_and_formatted():
    rows = rows_from({("aa", "train"): [1.0] * 3, ("bbbb", "test"): [1.0] * 3})
    table = eg.inference_time_table(rows, "gen_dehnn")
    assert [t[0] for t in table] == ["aa", "bbbb"] and table[0][2] == pytest.approx(2.0)
    text = eg.format_summary(eg.summarize_gap(rows, "gen_dehnn"), table)
    assert "zero-shot inference time" in text and "aa" in text


def test_records_round_trip_through_the_aggregator(tmp_path):
    from modules.evaluation import aggregate as agg

    for lr in rows_from({("ibm01", "train"): [1.0] * 5, ("ibm17", "test"): [1.4] * 5}):
        write_record(tmp_path / "results", lr.record)
    rc = agg.main(["--results", str(tmp_path / "results"), "--out", str(tmp_path / "t"), "--metric", "hpwl"])
    assert rc == 0 and (tmp_path / "t" / "generalization_hpwl.csv").exists()
