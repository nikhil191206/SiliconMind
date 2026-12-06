"""S1.3 - generalization to held-out chips (E4).

Runs one trained generator checkpoint on chips it trained on and chips it never saw, then reports the gap.

What it does
  1. Leakage check first. The checkpoint must record its `train_designs`, and none of the designs used as held-out
     test (`dataset_split.test_chips`) or reserved for macro work (`dataset_split.macro_designs`, i.e. ariane) may
     be among them. A leak raises `LeakageError` before any number is produced.
  2. Each design gets a split label: `train` (in config train_chips AND in the checkpoint's train_designs), `test`
     (in config test_chips), or `supplementary` (a config train chip this checkpoint did not train on, so it is
     neither a seen chip nor a designated test chip). Supplementary rows are kept but left out of the gap.
  3. For each (design, seed): encode + generate (timed as zero-shot inference), legalize and score. One result
     record per run (parent.md 4.9) with extra keys `inference_seconds` and `hpwl_ratio`.

Why `hpwl_ratio`
  Raw HPWL differs by orders of magnitude between chips, so "test HPWL minus train HPWL" says nothing. The gap is
  computed on hpwl / (HPWL of the design's real reference placement), which is comparable across chips. When no real
  reference placement exists for a design (the cache only has real references for the ISPD02 designs) the ratio is
  None for that design and it is left out of the gap, and the summary says so.

The gap statistics
  * gap = mean over test designs of the per-design mean ratio, minus the same over train designs.
  * 95% bootstrap interval resamples DESIGNS (not seeds), because design-to-design variation dominates.
  * A paired test is run per seed on (mean ratio over train designs, mean ratio over test designs) with
    modules.evaluation.stats.compare_methods. With fewer than 6 seeds a Wilcoxon test cannot reach p < 0.05
    (n = 5 gives a minimum p of 0.0625), so the summary marks it "underpowered" instead of reporting a verdict.
    Train and test chips are different chips, so this pairing is by seed only; read it with the interval, not alone.

The generator and legalizer are injected so the unit tests run on fakes; the CLI wires in the real ones.

Usage:
    python -m experiments.eval_generalization --checkpoint experiments/results/<run>/checkpoint.pt \
        --seeds 0 1 2 3 4
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.eval_drift import GenerateFn, LegalizeFn, _git_commit, _sha256
from modules.evaluation.records import LoadedRecord, ResultRecord, write_record
from modules.evaluation.stats import compare_methods
from shared.schemas.circuit_graph import CircuitGraph

REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_SEEDS_FOR_WILCOXON_VERDICT = 6
BOOTSTRAP_RESAMPLES = 2000


class LeakageError(RuntimeError):
    """The checkpoint was trained on a design that is supposed to be held out. No result may be reported."""


def check_no_leakage(
    checkpoint_train_designs: Optional[Sequence[str]], test_chips: Sequence[str], macro_designs: Sequence[str] = ()
) -> None:
    if not checkpoint_train_designs:
        raise LeakageError(
            "the checkpoint does not record its train_designs, so held-out status cannot be verified. "
            "Retrain with experiments/train_generator.py, which stores them."
        )
    seen = set(checkpoint_train_designs)
    leaked_test = sorted(seen & set(test_chips))
    leaked_macro = sorted(seen & set(macro_designs))
    if leaked_test or leaked_macro:
        raise LeakageError(
            f"checkpoint was trained on held-out design(s): test_chips {leaked_test}, macro_designs {leaked_macro}. "
            "Generalization numbers from this checkpoint would be invalid."
        )


def assign_splits(
    designs: Sequence[str], train_chips: Sequence[str], test_chips: Sequence[str],
    checkpoint_train_designs: Sequence[str], macro_designs: Sequence[str] = (),
) -> Dict[str, str]:
    """design -> train / test / supplementary. Unknown or macro designs are an error, not a silent default."""
    seen, out = set(checkpoint_train_designs), {}
    for d in designs:
        if d in macro_designs:
            raise ValueError(f"{d} is a macro design, reserved outside the train/test split")
        if d in test_chips:
            out[d] = "test"
        elif d in train_chips:
            out[d] = "train" if d in seen else "supplementary"
        else:
            raise ValueError(f"{d} is in neither train_chips nor test_chips of config/shared_config.yaml")
    return out


# ----------------------------------------------------------------------------------------------------------------
# running
# ----------------------------------------------------------------------------------------------------------------
def run_design_seed(
    graph: CircuitGraph, seed: int, split: str, generate_fn: GenerateFn, legalize_fn: LegalizeFn,
    reference_hpwl: Optional[float], experiment_name: str, method: str, model_variant: str,
    provenance: Dict[str, Optional[str]],
) -> ResultRecord:
    from modules.generator.types import GuidanceConfig

    t0 = time.perf_counter()
    raw = generate_fn(graph, [], GuidanceConfig(), seed)
    inference_seconds = time.perf_counter() - t0
    status, metrics = "verified", {}
    try:
        _, metrics = legalize_fn(raw, graph)
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden: DREAMPlace/OpenROAD may be absent
        status = f"unavailable: {type(exc).__name__}: {exc}"
    ratio = None
    if metrics.get("hpwl") is not None and reference_hpwl:
        ratio = metrics["hpwl"] / reference_hpwl
    return ResultRecord(
        experiment_name=experiment_name, module="generator", method=method, design_name=graph.design_name,
        split=split, seed=seed, hpwl=metrics.get("hpwl"), congestion_overflow=metrics.get("congestion_overflow"),
        legality_violations=None if "legality_violations" not in metrics else int(metrics["legality_violations"]),
        runtime_seconds=metrics.get("runtime_seconds"), verification_status=status, model_variant=model_variant,
        git_commit=provenance.get("git_commit") or "", checkpoint_path=provenance.get("checkpoint_path"),
        checkpoint_sha256=provenance.get("checkpoint_sha256"), hardware=provenance.get("hardware") or "",
        notes="zero-shot: no per-design fine-tuning; inference_seconds excludes legalization",
        inference_seconds=inference_seconds, num_nodes=len(graph.nodes), hpwl_ratio=ratio,
        reference_hpwl=reference_hpwl,
    )


# ----------------------------------------------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class GapSummary:
    method: str
    n_train_designs: int
    n_test_designs: int
    n_seeds: int
    train_mean: Optional[float] = None
    test_mean: Optional[float] = None
    gap: Optional[float] = None
    gap_ci95: Optional[Tuple[float, float]] = None
    paired_p: Optional[float] = None
    paired_verdict: str = ""
    note: str = ""


def _design_means(rows: Sequence[LoadedRecord], method: str, split: str) -> Dict[str, Dict[int, float]]:
    out: Dict[str, Dict[int, float]] = {}
    for lr in rows:
        r = lr.record
        ratio = getattr(r, "hpwl_ratio", None)
        if r.method == method and r.split == split and ratio is not None:
            out.setdefault(r.design_name, {})[r.seed] = float(ratio)
    return out


def summarize_gap(rows: Sequence[LoadedRecord], method: str, bootstrap_seed: int = 0) -> GapSummary:
    train, test = _design_means(rows, method, "train"), _design_means(rows, method, "test")
    seeds = sorted(set.intersection(*[set(v) for v in list(train.values()) + list(test.values())])) if train and test else []
    s = GapSummary(method, len(train), len(test), len(seeds))
    if not train or not test:
        s.note = "need at least one train and one test design with hpwl_ratio"
        return s
    tr = np.array([np.mean(list(v.values())) for v in train.values()])
    te = np.array([np.mean(list(v.values())) for v in test.values()])
    s.train_mean, s.test_mean, s.gap = float(tr.mean()), float(te.mean()), float(te.mean() - tr.mean())
    rng = np.random.default_rng(bootstrap_seed)
    gaps = [
        rng.choice(te, len(te)).mean() - rng.choice(tr, len(tr)).mean() for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    s.gap_ci95 = (float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5)))
    if len(seeds) < 2:
        s.note = "fewer than 2 seeds common to every design; no paired test"
        return s
    a = [float(np.mean([train[d][sd] for d in train])) for sd in seeds]
    b = [float(np.mean([test[d][sd] for d in test])) for sd in seeds]
    if a == b:
        s.paired_p, s.paired_verdict = 1.0, "identical"
        return s
    res = compare_methods(a, b)
    s.paired_p = float(res.p_value)
    if len(seeds) < MIN_SEEDS_FOR_WILCOXON_VERDICT:
        s.paired_verdict = f"underpowered: {len(seeds)} seeds cannot reach p < 0.05 with a Wilcoxon test"
    else:
        s.paired_verdict = "gap significant" if res.significant else "no significant gap"
    if len(train) < 3 or len(test) < 3:
        s.note = f"only {len(train)} train and {len(test)} test design(s): the interval is very wide"
    return s


def inference_time_table(rows: Sequence[LoadedRecord], method: str) -> List[Tuple[str, int, float, float]]:
    """(design, num_nodes, mean seconds, std seconds) over seeds, ordered by size."""
    per: Dict[str, List[float]] = {}
    size: Dict[str, int] = {}
    for lr in rows:
        r = lr.record
        t = getattr(r, "inference_seconds", None)
        if r.method == method and t is not None:
            per.setdefault(r.design_name, []).append(float(t))
            size[r.design_name] = int(getattr(r, "num_nodes", 0) or 0)
    return sorted(
        ((d, size[d], float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for d, v in per.items()),
        key=lambda x: x[1],
    )


def format_summary(s: GapSummary, times: Sequence[Tuple[str, int, float, float]]) -> str:
    lines = [f"Generalization gap ({s.method}), hpwl / reference hpwl, lower is better",
             f"  train designs {s.n_train_designs}, test designs {s.n_test_designs}, common seeds {s.n_seeds}"]
    if s.gap is not None:
        lo, hi = s.gap_ci95
        lines += [f"  train mean {s.train_mean:.4f}, test mean {s.test_mean:.4f}, gap {s.gap:+.4f} "
                  f"(95% bootstrap over designs: {lo:+.4f} to {hi:+.4f})"]
    if s.paired_p is not None:
        lines.append(f"  paired by seed: p = {s.paired_p:.4f} ({s.paired_verdict})")
    if s.note:
        lines.append(f"  note: {s.note}")
    if times:
        lines.append("  zero-shot inference time (encode + generate, no legalization):")
        lines += [f"    {d:22s} {n:>9d} nodes  {m:8.2f} s +/- {sd:.2f}" for d, n, m, sd in times]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------------
# CLI wiring (needs a checkpoint, cached graphs and DREAMPlace/OpenROAD; not covered by unit tests)
# ----------------------------------------------------------------------------------------------------------------
def real_reference_hpwl(design: str, graph: CircuitGraph) -> Optional[float]:
    """HPWL of the design's real reference placement, or None when the repo has none for it."""
    try:
        from experiments.train_generator import load_design
        from shared.metrics.hpwl import compute_hpwl

        _, placement = load_design(design)
        return float(compute_hpwl(placement, graph))
    except Exception:  # noqa: BLE001 - superblue designs etc. have no real reference placement in the cache
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    import yaml

    from experiments.eval_constraint_parser import default_graph_loader
    from experiments.eval_drift import build_real_fns

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--designs", nargs="*", default=None, help="default: checkpoint train designs + all test_chips")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "results")
    ap.add_argument("--experiment-name", default="generalization_gen_dehnn")
    ap.add_argument("--method", default="gen_dehnn")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(REPO_ROOT / "config" / "shared_config.yaml", encoding="utf-8"))["dataset_split"]
    generate_fn, legalize_fn, meta = build_real_fns(args.checkpoint, args.device)
    trained_on = meta.get("train_designs")
    check_no_leakage(trained_on, cfg["test_chips"], cfg.get("macro_designs", []))

    designs = args.designs or list(trained_on) + list(cfg["test_chips"])
    splits = assign_splits(designs, cfg["train_chips"], cfg["test_chips"], trained_on, cfg.get("macro_designs", []))
    provenance = {"git_commit": _git_commit(), "checkpoint_path": str(args.checkpoint),
                  "checkpoint_sha256": _sha256(args.checkpoint), "hardware": args.device}
    written: List[LoadedRecord] = []
    for design in designs:
        graph = default_graph_loader(design)
        ref = real_reference_hpwl(design, graph)
        for seed in args.seeds:
            rec = run_design_seed(graph, seed, splits[design], generate_fn, legalize_fn, ref,
                                  args.experiment_name, args.method, "flow_matching", provenance)
            path = write_record(args.out, rec)
            written.append(LoadedRecord(path, rec))
            print(f"{design:20s} seed{seed} [{splits[design]}] {rec.verification_status[:50]} "
                  f"inference {rec.inference_seconds:.2f}s -> {path}")
    ok = [lr for lr in written if lr.record.verification_status == "verified"]
    print(format_summary(summarize_gap(ok, args.method), inference_time_table(written, args.method)))
    print("Paired generator-vs-baseline tests and the train/test table: python -m modules.evaluation.aggregate "
          f"--results {args.out} --out {args.out}/_tables --compare {args.method}:dreamplace --metric hpwl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
