"""Tests for modules/evaluation/aggregate.py and records.py using hand-made records.

Every record below is a synthetic TEST FIXTURE written into pytest's tmp_path. Nothing here is, or may be
mistaken for, a result: fixtures never go under experiments/results/ (sachi.md S1.4)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as scipy_stats

from modules.evaluation import aggregate as agg
from modules.evaluation.records import ResultRecord, load_records, reportable_reason, write_record
from modules.evaluation.stats import SignificanceTest

CONFIG = agg.load_config()


def rec(method="gen_dehnn", design="d1", seed=0, hpwl=100.0, cong=1.0, runtime=2.0, status="verified", legality=0,
        split="test", experiment=None, **extra):
    return ResultRecord(
        experiment_name=experiment or f"generator_{method}_{design}_seed{seed}", module="generator", method=method,
        design_name=design, split=split, seed=seed, hpwl=hpwl, congestion_overflow=cong, legality_violations=legality,
        runtime_seconds=runtime, verification_status=status, **extra,
    )


def write_all(tmp_path, records):
    for r in records:
        write_record(tmp_path, r)
    return tmp_path


def rows_of(tmp_path):
    loaded, malformed = load_records(tmp_path)
    return agg.select_reportable(loaded, malformed, allowed_seeds=range(10))


def test_unverified_and_illegal_records_are_excluded_with_reasons(tmp_path):
    write_all(tmp_path, [
        rec(seed=0), rec(seed=1, status="unavailable: DREAMPlace not installed"), rec(seed=2, legality=3),
        rec(seed=3, hpwl=None), rec(seed=4, legality=None),
    ])
    rows, excluded = rows_of(tmp_path)
    assert [lr.record.seed for lr in rows] == [0]
    reasons = {e.seed: e.reason for e in excluded}
    assert "unavailable" in reasons["1"] and "legality_violations != 0 (3)" in reasons["2"]
    assert "hpwl missing" in reasons["3"] and "legality_violations missing" in reasons["4"]
    assert len(list(tmp_path.rglob("result_*.json"))) == 5  # nothing deleted from disk


def test_malformed_files_are_listed_not_dropped(tmp_path):
    write_all(tmp_path, [rec()])
    bad = tmp_path / "junk"
    bad.mkdir()
    (bad / "result_x_seed0.json").write_text("{not json")
    (bad / "result_y_seed0.json").write_text(json.dumps({"method": "gen_dehnn"}))
    rows, excluded = rows_of(tmp_path)
    assert len(rows) == 1
    texts = sorted(e.reason for e in excluded)
    assert any("unreadable JSON" in t for t in texts) and any("invalid fields" in t for t in texts)


def test_duplicates_exclude_every_copy(tmp_path):
    write_all(tmp_path, [rec(seed=0, experiment="run_a"), rec(seed=0, experiment="run_b", hpwl=999.0), rec(seed=1)])
    rows, excluded = rows_of(tmp_path)
    assert [lr.record.seed for lr in rows] == [1]
    assert len([e for e in excluded if "duplicate" in e.reason]) == 2


def test_seeds_outside_the_project_and_extended_sets_are_excluded(tmp_path):
    write_all(tmp_path, [rec(seed=4), rec(seed=9), rec(seed=10)])
    loaded, malformed = load_records(tmp_path)
    allowed = CONFIG["seeds"]["project_seeds"] + CONFIG["seeds"]["extended_seeds"]
    rows, excluded = agg.select_reportable(loaded, malformed, allowed_seeds=allowed)
    assert sorted(lr.record.seed for lr in rows) == [4, 9] and "seed 10" in excluded[0].reason


def test_config_has_the_extended_seeds_from_decision_d12():
    assert CONFIG["seeds"]["extended_seeds"] == [5, 6, 7, 8, 9] and CONFIG["seeds"]["project_seeds"] == [0, 1, 2, 3, 4]


def test_cell_is_mean_std_over_seeds_or_marked_n_below_5(tmp_path):
    write_all(tmp_path, [rec(seed=s, hpwl=h) for s, h in enumerate([10.0, 12.0, 14.0, 16.0, 18.0])]
              + [rec(method="dreamplace", seed=s, hpwl=5.0) for s in range(4)])
    rows, _ = rows_of(tmp_path)
    vals = agg.values_by_method_design(rows, "hpwl")
    full = agg._cell(vals[("gen_dehnn", "d1")], 5)
    assert full.enough and full.mean == pytest.approx(14.0) and full.std == pytest.approx(np.std([10, 12, 14, 16, 18], ddof=1))
    assert full.text() == "14 ± 3.16"
    assert agg._cell(vals[("dreamplace", "d1")], 5).text() == "n<5"


def test_wilcoxon_comparison_matches_scipy_on_the_paired_vectors(tmp_path):
    a = [100, 102, 98, 105, 99, 101, 97, 103]
    b = [110, 109, 108, 112, 107, 111, 106, 113]
    recs = [rec(method="gen_dehnn", design=f"d{i // 4}", seed=i % 4, hpwl=v) for i, v in enumerate(a)]
    recs += [rec(method="dreamplace", design=f"d{i // 4}", seed=i % 4, hpwl=v) for i, v in enumerate(b)]
    write_all(tmp_path, recs)
    rows, _ = rows_of(tmp_path)
    c = agg.compare_pair(rows, "gen_dehnn", "dreamplace", "hpwl")
    assert c.n_pairs == 8 and c.n_designs == 2 and c.pairing_unit == "(design, seed)"
    assert c.p_value == pytest.approx(scipy_stats.wilcoxon(a, b).pvalue)
    assert c.significant and c.better == "gen_dehnn"
    assert not c.headline_ok and "20" in c.note  # D12: 8 pairs is not a headline comparison


def test_five_pairs_can_never_be_called_better_even_if_one_method_wins_every_pair(tmp_path):
    recs = [rec(method="gen_dehnn", seed=s, hpwl=100 + s) for s in range(5)]
    recs += [rec(method="dreamplace", seed=s, hpwl=200 + s) for s in range(5)]
    write_all(tmp_path, recs)
    rows, _ = rows_of(tmp_path)
    c = agg.compare_pair(rows, "gen_dehnn", "dreamplace", "hpwl")
    assert c.p_value == pytest.approx(0.0625)
    assert not c.significant and c.better is None and "unreachable" in c.note


def test_six_pairs_with_a_clean_sweep_reach_the_smallest_p(tmp_path):
    recs = [rec(method="gen_dehnn", design=f"d{s}", seed=0, hpwl=100 + s) for s in range(6)]
    recs += [rec(method="dreamplace", design=f"d{s}", seed=0, hpwl=200 + s) for s in range(6)]
    write_all(tmp_path, recs)
    rows, _ = rows_of(tmp_path)
    c = agg.compare_pair(rows, "gen_dehnn", "dreamplace", "hpwl")
    assert c.p_value == pytest.approx(2 / 2**6) and c.significant and c.better == "gen_dehnn"


def test_the_better_method_is_the_one_with_the_lower_metric_not_method_a(tmp_path):
    recs = [rec(method="gen_dehnn", design=f"d{s}", seed=0, hpwl=300 + s) for s in range(7)]
    recs += [rec(method="dreamplace", design=f"d{s}", seed=0, hpwl=100 + s) for s in range(7)]
    write_all(tmp_path, recs)
    rows, _ = rows_of(tmp_path)
    assert agg.compare_pair(rows, "gen_dehnn", "dreamplace", "hpwl").better == "dreamplace"


def test_pairs_use_only_design_seed_combinations_present_for_both_methods(tmp_path):
    write_all(tmp_path, [rec(method="a", seed=0), rec(method="a", seed=1), rec(method="a", seed=2),
                         rec(method="b", seed=1), rec(method="b", seed=2), rec(method="b", seed=3)])
    rows, _ = rows_of(tmp_path)
    keys, va, vb = agg.paired_vectors(rows, "a", "b", "hpwl")
    assert keys == [("d1", 1), ("d1", 2)]


def test_identical_methods_and_tiny_inputs_do_not_crash(tmp_path):
    write_all(tmp_path, [rec(method="a", seed=s) for s in range(3)] + [rec(method="b", seed=s) for s in range(3)])
    rows, _ = rows_of(tmp_path)
    same = agg.compare_pair(rows, "a", "b", "hpwl")
    assert same.p_value == 1.0 and same.better is None and "identical" in same.note
    assert "fewer than 2" in agg.compare_pair(rows, "a", "missing_method", "hpwl").note


def test_paired_t_test_can_be_selected(tmp_path):
    recs = [rec(method="a", design=f"d{s}", seed=0, hpwl=10 + s * 0.1) for s in range(6)]
    recs += [rec(method="b", design=f"d{s}", seed=0, hpwl=20 + s * 0.3) for s in range(6)]
    write_all(tmp_path, recs)
    rows, _ = rows_of(tmp_path)
    c = agg.compare_pair(rows, "a", "b", "hpwl", test=SignificanceTest.PAIRED_T_TEST)
    assert c.test == "paired_t_test" and c.significant and c.better == "a"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_end_to_end_cli_writes_tables_excluded_list_and_comparisons(tmp_path):
    results, out = tmp_path / "results", tmp_path / "results" / "_tables"
    recs = []
    for method, base in (("gen_dehnn", 100.0), ("gen_gcn", 120.0), ("dreamplace", 110.0)):
        for design in ("d1", "d2"):
            for seed in range(6):
                recs.append(rec(method=method, design=design, seed=seed, hpwl=base + seed + (5 if design == "d2" else 0),
                                split="train" if design == "d1" else "test"))
    recs.append(rec(method="gen_dehnn", design="d3", seed=0, status="unavailable: no OpenROAD"))
    write_all(results, recs)
    rc = agg.main(["--results", str(results), "--out", str(out), "--compare", "gen_dehnn:dreamplace", "--metric", "hpwl"])
    assert rc == 0
    names = {p.name for p in out.iterdir()}
    assert {"excluded.csv", "comparisons.csv", "comparisons.md", "encoder_comparison_hpwl.csv", "runtime.md",
            "generator_vs_baselines_hpwl.md", "generalization_hpwl.csv"} <= names
    excluded = read_csv(out / "excluded.csv")
    assert excluded[0] == ["path", "experiment_name", "method", "design_name", "seed", "reason"]
    assert len(excluded) == 2 and "unavailable" in excluded[1][5]
    comp = read_csv(out / "comparisons.csv")
    assert comp[1][0] == "gen_dehnn vs dreamplace" and comp[1][3] == "12" and "gen_dehnn is better" in comp[1][9]
    gen = read_csv(out / "generalization_hpwl.csv")
    row = next(r for r in gen if r[0] == "gen_dehnn")
    assert row[1] == "102.5" and row[3] == "107.5" and row[5] == "+5"  # train d1 mean 102.5, test d2 mean 107.5


def test_second_run_does_not_read_its_own_output_as_records(tmp_path):
    results, out = tmp_path / "results", tmp_path / "results" / "_tables"
    write_all(results, [rec(seed=s) for s in range(5)])
    agg.main(["--results", str(results), "--out", str(out)])
    (out / "result_fake_seed0.json").write_text("{}")  # junk inside _tables must be ignored
    loaded, malformed = load_records(results)
    assert len(loaded) == 5 and not malformed


def test_cells_below_the_seed_minimum_show_n_below_5_in_the_table(tmp_path):
    write_all(tmp_path, [rec(method="gen_dehnn", seed=s) for s in range(3)])
    rows, _ = rows_of(tmp_path)
    header, table = agg.pivot_table(rows, ["gen_dehnn"], "hpwl", 5)
    assert table[0] == ["d1", "n<5"] and table[-1][1] == "-"


def test_runtime_table_orders_by_design_size_when_given(tmp_path):
    write_all(tmp_path, [rec(design="big", seed=0, runtime=9.0), rec(design="small", seed=0, runtime=1.0)])
    rows, _ = rows_of(tmp_path)
    header, table = agg.runtime_table(rows, 1, {"small": 100, "big": 1_000_000})
    assert header[:2] == ["design", "num_nodes"] and [r[0] for r in table] == ["small", "big"]


def test_reportable_reason_is_none_for_a_clean_verified_record():
    assert reportable_reason(rec()) is None
    assert "unavailable" in reportable_reason(rec(status="unavailable: x"))
