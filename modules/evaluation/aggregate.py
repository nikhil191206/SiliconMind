"""Aggregation and statistics pipeline (sachi.md S1.4, decision D12).

    python -m modules.evaluation.aggregate --results experiments/results --out experiments/results/_tables \\
        --compare gen_dehnn:dreamplace --compare gen_dehnn:rl_maskableppo --metric hpwl

Reads every `result_*.json` (parent.md section 4.9), drops what may not be reported, groups the rest by
(method, design), and writes CSV + Markdown tables plus the list of everything excluded.

What is excluded, and listed with a reason in `excluded.csv` (the files stay on disk as an audit trail):
  * verification_status != "verified" or legality_violations != 0 (or a required metric missing);
  * files that are not valid records;
  * seeds outside the project seeds (0-4) and extended seeds (5-9) in config/shared_config.yaml;
  * duplicates: if one (method, design, seed) has more than one record, ALL of them are excluded. Picking one
    would be a silent choice between runs; the owner has to delete or rename the stale file.

Statistics:
  * a (method, design) cell is mean +/- std (ddof=1) over seeds, or "n<5" when it has fewer than
    `evaluation.min_seeds_per_config` seeds;
  * `--compare A:B` pairs A and B on (design, seed) (decision D12: seeds x chips, so a comparison has one pair per
    shared design and seed) and calls `modules.evaluation.stats.compare_methods` (Wilcoxon by default);
  * a method is called "better" only when p < 0.05. With n paired samples the smallest two-sided Wilcoxon p is
    2 / 2^n, so n = 5 can never reach 0.05 (minimum 0.0625) and n must be at least 6; such comparisons are printed
    with the reason and never called better. Headline comparisons need >= 20 pairs (D12) and are flagged otherwise.
All three metrics (hpwl, congestion_overflow, runtime_seconds) are lower-is-better.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.evaluation.records import (  # noqa: E402
    METRIC_FIELDS,
    LoadedRecord,
    reportable_reason,
    load_records,
)
from modules.evaluation.stats import SignificanceTest, compare_methods  # noqa: E402

ENCODER_METHODS = ("gen_gcn", "gen_gat", "gen_dehnn", "gen_deepgate4", "gen_hybrid")
BASELINE_METHODS = ("dreamplace", "rl_maskableppo", "sa_tilos")
# Metrics a harness adds as extra record keys (lower is better, like the three required ones). Used with --metric.
EXTRA_METRICS = ("drift_cumulative", "drift_step_raw_mean", "drift_step_legalized_mean")
DRIFT_METHOD_PREFIX = "drift_"
ALPHA = 0.05
HEADLINE_MIN_PAIRS = 20
MIN_PAIRS_TO_REACH_ALPHA = 6  # 2 / 2**5 = 0.0625 > 0.05
CONFIG_PATH = REPO_ROOT / "config" / "shared_config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------------------
# Selecting what may be reported
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Excluded:
    path: str
    experiment_name: str
    method: str
    design_name: str
    seed: str
    reason: str


def select_reportable(
    loaded: Sequence[LoadedRecord],
    malformed: Sequence,
    allowed_seeds: Optional[Iterable[int]] = None,
    metric: Optional[str] = None,
) -> Tuple[List[LoadedRecord], List[Excluded]]:
    """Returns (rows that may be reported, everything excluded with its reason)."""
    excluded: List[Excluded] = [Excluded(str(m.path), "", "", "", "", m.reason) for m in malformed]
    allowed = set(allowed_seeds) if allowed_seeds is not None else None

    by_key: Dict[Tuple[str, str, int], List[LoadedRecord]] = defaultdict(list)
    for lr in loaded:
        r = lr.record
        by_key[(r.method, r.design_name, r.seed)].append(lr)

    rows: List[LoadedRecord] = []
    for key, group in sorted(by_key.items()):
        if len(group) > 1:
            for lr in group:
                r = lr.record
                excluded.append(Excluded(str(lr.path), r.experiment_name, r.method, r.design_name, str(r.seed),
                                         f"duplicate (method, design, seed): {len(group)} records, none used"))
            continue
        lr = group[0]
        r = lr.record
        reason = None
        if allowed is not None and r.seed not in allowed:
            reason = f"seed {r.seed} is not a project or extended seed"
        else:
            reason = reportable_reason(r, metric)
        if reason:
            excluded.append(Excluded(str(lr.path), r.experiment_name, r.method, r.design_name, str(r.seed), reason))
        else:
            rows.append(lr)
    return rows, excluded


# --------------------------------------------------------------------------------------------------------------
# Cells and tables
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Cell:
    n: int
    mean: Optional[float]
    std: Optional[float]
    seeds: List[int]
    min_seeds: int

    @property
    def enough(self) -> bool:
        return self.n >= self.min_seeds

    def text(self) -> str:
        if self.n == 0:
            return "-"
        if not self.enough:
            return f"n<{self.min_seeds}"
        return f"{self.mean:.6g} ± {self.std:.3g}"


def _cell(values_by_seed: Dict[int, float], min_seeds: int) -> Cell:
    seeds = sorted(values_by_seed)
    vals = [values_by_seed[s] for s in seeds]
    if not vals:
        return Cell(0, None, None, [], min_seeds)
    return Cell(len(vals), float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, seeds, min_seeds)


def values_by_method_design(rows: Sequence[LoadedRecord], metric: str) -> Dict[Tuple[str, str], Dict[int, float]]:
    out: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(dict)
    for lr in rows:
        r = lr.record
        out[(r.method, r.design_name)][r.seed] = float(getattr(r, metric))
    return out


def pivot_table(
    rows: Sequence[LoadedRecord], methods: Sequence[str], metric: str, min_seeds: int
) -> Tuple[List[str], List[List[str]]]:
    """Rows = designs, columns = methods, cell = mean +/- std over seeds. The last row averages each method's
    per-design means over the designs it has a complete (>= min_seeds) cell for."""
    vals = values_by_method_design(rows, metric)
    designs = sorted({d for (m, d) in vals if m in methods})
    header = ["design"] + list(methods)
    table = []
    for d in designs:
        table.append([d] + [_cell(vals.get((m, d), {}), min_seeds).text() for m in methods])
    avg_row = ["mean over designs"]
    for m in methods:
        means = [c.mean for d in designs if (c := _cell(vals.get((m, d), {}), min_seeds)).enough]
        avg_row.append(f"{np.mean(means):.6g} (n_designs={len(means)})" if means else "-")
    table.append(avg_row)
    return header, table


def generalization_table(rows: Sequence[LoadedRecord], metric: str, min_seeds: int) -> Tuple[List[str], List[List[str]]]:
    """E4: per method, the metric on train chips vs held-out test chips. Each design contributes its seed-mean."""
    per: Dict[Tuple[str, str], Dict[str, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for lr in rows:
        r = lr.record
        if r.split in ("train", "test"):
            per[(r.method, r.split)][r.design_name][r.seed] = float(getattr(r, metric))
    methods = sorted({m for (m, _) in per})
    header = ["method", "train: mean over designs", "train n_designs", "test: mean over designs", "test n_designs", "gap (test - train)"]
    out = []
    for m in methods:
        means = {}
        for split in ("train", "test"):
            cells = [_cell(v, min_seeds) for v in per.get((m, split), {}).values()]
            means[split] = [c.mean for c in cells if c.enough]
        tr, te = means["train"], means["test"]
        gap = f"{np.mean(te) - np.mean(tr):+.6g}" if tr and te else "-"
        out.append([m, f"{np.mean(tr):.6g}" if tr else "-", str(len(tr)), f"{np.mean(te):.6g}" if te else "-", str(len(te)), gap])
    return header, out


def runtime_table(
    rows: Sequence[LoadedRecord], min_seeds: int, design_sizes: Optional[Dict[str, int]] = None
) -> Tuple[List[str], List[List[str]]]:
    """E8: runtime per (method, design); with a design->node-count map, rows are ordered by size and the count is shown."""
    vals = values_by_method_design(rows, "runtime_seconds")
    methods = sorted({m for (m, _) in vals})
    designs = sorted({d for (_, d) in vals}, key=lambda d: ((design_sizes or {}).get(d, math.inf), d))
    header = (["design", "num_nodes"] if design_sizes else ["design"]) + methods
    out = []
    for d in designs:
        lead = [d, str(design_sizes.get(d, "?"))] if design_sizes else [d]
        out.append(lead + [_cell(vals.get((m, d), {}), min_seeds).text() for m in methods])
    return header, out


# --------------------------------------------------------------------------------------------------------------
# Paired comparison
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Comparison:
    method_a: str
    method_b: str
    metric: str
    pairing_unit: str
    n_pairs: int
    n_designs: int
    mean_a: Optional[float] = None
    mean_b: Optional[float] = None
    test: Optional[str] = None
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    significant: bool = False
    better: Optional[str] = None  # method name, only when p < 0.05 and the pairing can reach it
    headline_ok: bool = False
    note: str = ""


def paired_vectors(rows: Sequence[LoadedRecord], a: str, b: str, metric: str):
    vals = values_by_method_design(rows, metric)
    keys = sorted(
        (d, s) for (m, d), by_seed in vals.items() if m == a for s in by_seed if s in vals.get((b, d), {})
    )
    return keys, [vals[(a, d)][s] for d, s in keys], [vals[(b, d)][s] for d, s in keys]


def compare_pair(
    rows: Sequence[LoadedRecord], a: str, b: str, metric: str,
    test: SignificanceTest = SignificanceTest.WILCOXON, alpha: float = ALPHA,
) -> Comparison:
    keys, va, vb = paired_vectors(rows, a, b, metric)
    cmp = Comparison(a, b, metric, "(design, seed)", len(keys), len({d for d, _ in keys}))
    if len(keys) < 2:
        cmp.note = "fewer than 2 paired samples; no test run"
        return cmp
    cmp.mean_a, cmp.mean_b = float(np.mean(va)), float(np.mean(vb))
    cmp.test = test.value
    if all(x == y for x, y in zip(va, vb)):
        cmp.p_value, cmp.statistic, cmp.note = 1.0, 0.0, "all paired values identical"
        return cmp
    res = compare_methods(va, vb, test=test, alpha=alpha)
    cmp.statistic, cmp.p_value = res.statistic, res.p_value
    cmp.significant = bool(res.p_value < alpha)
    notes = []
    if test == SignificanceTest.WILCOXON and len(keys) < MIN_PAIRS_TO_REACH_ALPHA:
        cmp.significant = False
        notes.append(f"n={len(keys)} pairs: the smallest two-sided Wilcoxon p is {2 / 2 ** len(keys):.4f}, "
                     f"so p<{alpha} is unreachable; need >= {MIN_PAIRS_TO_REACH_ALPHA}")
    if cmp.significant:
        cmp.better = a if res.mean_a < res.mean_b else b if res.mean_b < res.mean_a else None
    cmp.headline_ok = len(keys) >= HEADLINE_MIN_PAIRS
    if not cmp.headline_ok:
        notes.append(f"{len(keys)} pairs < {HEADLINE_MIN_PAIRS}: not enough for a headline comparison (D12)")
    cmp.note = "; ".join(notes)
    return cmp


# --------------------------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------------------------


def write_table(out_dir: Path, name: str, header: Sequence[str], rows: Sequence[Sequence[str]], title: str, caption: str = "") -> None:
    with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = [f"# {title}", ""]
    if caption:
        lines += [caption, ""]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---" for _ in header) + "|")
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_excluded(out_dir: Path, excluded: Sequence[Excluded]) -> None:
    with open(out_dir / "excluded.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "experiment_name", "method", "design_name", "seed", "reason"])
        for e in excluded:
            w.writerow([e.path, e.experiment_name, e.method, e.design_name, e.seed, e.reason])


def _fmt(v: Optional[float]) -> str:
    return "" if v is None else f"{v:.6g}"


def comparison_rows(comparisons: Sequence[Comparison]) -> List[List[str]]:
    out = []
    for c in comparisons:
        verdict = f"{c.better} is better (p<{ALPHA})" if c.better else "no better claim"
        out.append([f"{c.method_a} vs {c.method_b}", c.metric, c.pairing_unit, str(c.n_pairs), str(c.n_designs),
                    _fmt(c.mean_a), _fmt(c.mean_b), c.test or "", _fmt(c.p_value), verdict,
                    "yes" if c.headline_ok else "no", c.note])
    return out


COMPARISON_HEADER = ["comparison", "metric", "pairing unit", "n pairs", "n designs", "mean A", "mean B", "test",
                     "p", "verdict", "headline (>=20 pairs)", "note"]


def aggregate(
    results_dir: Path, out_dir: Path, compare: Sequence[Tuple[str, str]] = (), metric: str = "hpwl",
    test: SignificanceTest = SignificanceTest.WILCOXON, design_sizes: Optional[Dict[str, int]] = None,
    config: Optional[dict] = None,
) -> dict:
    config = config or load_config()
    min_seeds = int(config["evaluation"]["min_seeds_per_config"])
    seeds_cfg = config["seeds"]
    allowed = list(seeds_cfg["project_seeds"]) + list(seeds_cfg.get("extended_seeds", []))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded, malformed = load_records(results_dir)
    rows, excluded = select_reportable(loaded, malformed, allowed_seeds=allowed)
    write_excluded(out_dir, excluded)

    methods_present = sorted({lr.record.method for lr in rows})
    enc = [m for m in ENCODER_METHODS if m in methods_present]
    gen_vs_base = [m for m in BASELINE_METHODS if m in methods_present] + [
        m for m in methods_present if m.startswith("gen_") and m not in BASELINE_METHODS
    ]
    note = f"Cells are mean ± std over seeds; 'n<{min_seeds}' marks cells with fewer than {min_seeds} verified seeds. Lower is better."
    written = []
    if enc:
        for mt in ("hpwl", "congestion_overflow"):
            h, t = pivot_table(rows, enc, mt, min_seeds)
            write_table(out_dir, f"encoder_comparison_{mt}", h, t, f"Encoder comparison (E3): {mt}", note)
            written.append(f"encoder_comparison_{mt}")
    if gen_vs_base:
        for mt in ("hpwl", "congestion_overflow"):
            h, t = pivot_table(rows, gen_vs_base, mt, min_seeds)
            write_table(out_dir, f"generator_vs_baselines_{mt}", h, t, f"Generator vs DREAMPlace vs RL/SA (E1/E2): {mt}", note)
            written.append(f"generator_vs_baselines_{mt}")
    # Extra metrics (e.g. drift_cumulative from experiments/eval_drift.py) exist only on some records, so tables
    # and comparisons for them use just the reportable records that carry the metric.
    metric_rows = [lr for lr in rows if getattr(lr.record, metric, None) is not None]
    h, t = generalization_table(metric_rows, metric, min_seeds)
    if t:
        write_table(out_dir, f"generalization_{metric}", h, t, f"Generalization, train vs held-out chips (E4): {metric}", note)
        written.append(f"generalization_{metric}")
    # a drift study runs several edits per record, so its runtime is not comparable with a single placement run
    h, t = runtime_table([lr for lr in rows if not lr.record.method.startswith(DRIFT_METHOD_PREFIX)], min_seeds, design_sizes)
    if t:
        write_table(out_dir, "runtime", h, t, "Runtime and scalability (E8): runtime_seconds", note)
        written.append("runtime")

    comparisons = [compare_pair(metric_rows, a, b, metric, test) for a, b in compare]
    if comparisons:
        write_table(out_dir, "comparisons", COMPARISON_HEADER, comparison_rows(comparisons),
                    f"Paired comparisons ({metric})", f"Pairing unit: (design, seed). Test: {test.value}. 'better' only when p<{ALPHA}.")
        written.append("comparisons")

    return {"n_records": len(loaded) + len(malformed), "n_reportable": len(rows), "n_excluded": len(excluded),
            "tables": written, "comparisons": comparisons}


def _parse_compare(values: Sequence[str]) -> List[Tuple[str, str]]:
    pairs = []
    for v in values:
        if v.count(":") != 1:
            raise SystemExit(f"--compare expects METHOD_A:METHOD_B, got {v!r}")
        a, b = v.split(":")
        pairs.append((a, b))
    return pairs


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="e.g. experiments/results")
    ap.add_argument("--out", type=Path, required=True, help="e.g. experiments/results/_tables")
    ap.add_argument("--compare", action="append", default=[], metavar="A:B", help="method pair to test, repeatable")
    ap.add_argument("--metric", choices=METRIC_FIELDS + EXTRA_METRICS, default="hpwl", help="metric for --compare and the generalization table")
    ap.add_argument("--test", choices=[t.value for t in SignificanceTest], default=None,
                    help="default: evaluation.significance_test from the config")
    ap.add_argument("--design-sizes", type=Path, default=None, help="JSON {design: num_nodes} for the runtime table")
    args = ap.parse_args(argv)

    config = load_config()
    test = SignificanceTest(args.test or config["evaluation"]["significance_test"])
    sizes = json.loads(args.design_sizes.read_text()) if args.design_sizes else None
    result = aggregate(args.results, args.out, _parse_compare(args.compare), args.metric, test, sizes, config)

    print(f"{result['n_records']} records read, {result['n_reportable']} reportable, {result['n_excluded']} excluded "
          f"(see {Path(args.out) / 'excluded.csv'})")
    for name in result["tables"]:
        print(f"  wrote {Path(args.out) / (name + '.md')}")
    for c in result["comparisons"]:
        if c.better:
            verdict = f"{c.better} is better"
        else:
            verdict = "no better claim"
        p = "n/a" if c.p_value is None else f"{c.p_value:.4g}"
        print(f"  {c.method_a} vs {c.method_b} [{c.metric}] n={c.n_pairs} pairs: p={p} -> {verdict}"
              + (f"  ({c.note})" if c.note else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
