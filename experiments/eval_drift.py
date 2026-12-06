"""S1.2 - drift evaluation for the edit loop (freeze mechanism).

Question answered: when the user edits a layout through a natural-language constraint, how many of the nodes the
edit never touched still end up somewhere else?

Definitions (fixed here so every number in the report uses the same ones):
  * A step's `never_touched` set is every node that is not in the constraint's `affected_node_ids`. This includes
    the reference node of a NODE reference, because it is frozen too (`frozen_node_ids` is the exact complement of
    `affected_node_ids`).
  * A node has "moved" if its displacement, normalized by the die (hypot(dx / die.width, dy / die.height)),
    is larger than DRIFT_THRESHOLD = 0.01.
  * Drift = (never-touched nodes that moved) / (never-touched nodes).
  * It is measured twice per step: on the raw generator output ("before legalization") and on the legalized
    output ("after legalization"). The legalizer may move frozen nodes, so the second number is the one the user
    actually sees.
  * Cumulative drift is the headline. A run applies `--edits` constraints in a row, each one editing the
    previous legalized layout. A node is cumulatively never-touched if it is in no step's affected set. Its drift is
    its displacement between the baseline layout and the final layout. Single-step drift can hide slow creep.

Arms (same baseline, same edit sequence, same seeds, so they pair exactly on (design, seed)):
  * `freeze`     : frozen_placements come from constraint_to_generation_inputs, the real mechanism.
  * `no_freeze`  : the same guidance, but frozen_placements is empty. This is the ablation that shows what the
                   freeze mechanism buys.

`unexpected_moves`: in the freeze arm the generator copies frozen entries verbatim, so any difference between a
frozen node's input and its raw output is a generator bug, not drift. Those node ids are listed per record. A
non-empty list marks the record `invalid:` so the aggregator excludes it. The record file is kept for audit.

The generator and the legalizer are injected (`generate_fn`, `legalize_fn`). The unit tests use fakes, the CLI wires
in the real ones. Records follow parent.md 4.9 (module "generator") with extra `drift_*` keys, written with
modules.evaluation.records so the aggregator reads them as-is.

Usage:
    python -m experiments.eval_drift --checkpoint experiments/results/<run>/checkpoint.pt \
        --designs ibm01 ibm02 --seeds 0 1 2 3 4 --edits 5
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from modules.evaluation.records import ResultRecord, write_record
from modules.generator.freeze import constraint_to_generation_inputs
from modules.generator.types import FrozenNode, GuidanceConfig
from shared.schemas.circuit_graph import CircuitGraph
from shared.schemas.constraint import (
    ConstraintObject,
    ConstraintReference,
    ConstraintType,
    ReferenceType,
    RegionBoundingBox,
    Strength,
)
from shared.schemas.placement import GenerationMetadata, PlacementEntry, PlacementJSON

REPO_ROOT = Path(__file__).resolve().parent.parent
DRIFT_THRESHOLD = 0.01
ARM_FREEZE = "freeze"
ARM_NO_FREEZE = "no_freeze"
ARMS = (ARM_FREEZE, ARM_NO_FREEZE)
METHOD_PREFIX = "drift_"
EDIT_TYPES = (
    ConstraintType.MOVE_AWAY_FROM,
    ConstraintType.MOVE_TOWARD,
    ConstraintType.FORBID_ADJACENT,
    ConstraintType.FORBID_REGION,
    ConstraintType.PREFER_REGION,
)

GenerateFn = Callable[[CircuitGraph, List[FrozenNode], GuidanceConfig, int], PlacementJSON]
# returns (legalized placement, metrics dict with hpwl, congestion_overflow, legality_violations, runtime_seconds)
LegalizeFn = Callable[[PlacementJSON, CircuitGraph], Tuple[PlacementJSON, Dict[str, float]]]


# ----------------------------------------------------------------------------------------------------------------
# drift arithmetic
# ----------------------------------------------------------------------------------------------------------------
def _by_id(placement: PlacementJSON) -> Dict[int, PlacementEntry]:
    return {p.node_id: p for p in placement.placements}


def normalized_displacement(a: PlacementEntry, b: PlacementEntry, die_width: float, die_height: float) -> float:
    return math.hypot((a.x - b.x) / die_width, (a.y - b.y) / die_height)


def drift_between(
    before: PlacementJSON,
    after: PlacementJSON,
    never_touched: Set[int],
    die_width: float,
    die_height: float,
    threshold: float = DRIFT_THRESHOLD,
) -> Tuple[float, List[int]]:
    """(fraction of never_touched nodes displaced by more than `threshold`, ids of those nodes). An empty
    never_touched set gives 0.0 (nothing to drift)."""
    if not never_touched:
        return 0.0, []
    b, a = _by_id(before), _by_id(after)
    missing = [n for n in never_touched if n not in b or n not in a]
    if missing:
        raise ValueError(f"nodes missing from a placement being compared: {sorted(missing)[:5]}")
    moved = sorted(
        n for n in never_touched if normalized_displacement(b[n], a[n], die_width, die_height) > threshold
    )
    return len(moved) / len(never_touched), moved


def exact_changes(before: PlacementJSON, after: PlacementJSON, node_ids: Sequence[int]) -> List[int]:
    """Node ids whose x, y or orientation differ AT ALL (no tolerance). Used for the freeze guarantee, which is
    bit-identity by construction."""
    b, a = _by_id(before), _by_id(after)
    return sorted(
        n for n in node_ids if (b[n].x, b[n].y, b[n].orientation) != (a[n].x, a[n].y, a[n].orientation)
    )


# ----------------------------------------------------------------------------------------------------------------
# edit generator
# ----------------------------------------------------------------------------------------------------------------
def generate_edit(
    graph: CircuitGraph, rng: random.Random, max_affected: int = 3, region_fraction: float = 0.25
) -> ConstraintObject:
    """One programmatic edit. It depends only on the graph and `rng`, never on a placement, so both arms and every
    step see identical edits for the same seed. Regions are in die units because the generator passes them through
    to guidance unchanged."""
    ids = [n.node_id for n in graph.nodes]
    if len(ids) < 3:
        raise ValueError("need at least 3 nodes to build an edit with an affected set and a reference")
    k = rng.randint(1, min(max_affected, len(ids) - 1))
    ctype = rng.choice(EDIT_TYPES)
    if ctype in (ConstraintType.FORBID_REGION, ConstraintType.PREFER_REGION):
        affected = sorted(rng.sample(ids, k))
        w, h = graph.die.width, graph.die.height
        rw, rh = region_fraction * w, region_fraction * h
        x0, y0 = rng.uniform(0, w - rw), rng.uniform(0, h - rh)
        reference = ConstraintReference(
            type=ReferenceType.REGION, value=RegionBoundingBox(x_min=x0, y_min=y0, x_max=x0 + rw, y_max=y0 + rh)
        )
    else:
        chosen = rng.sample(ids, k + 1)
        affected, ref_node = sorted(chosen[:k]), chosen[k]
        reference = ConstraintReference(type=ReferenceType.NODE, value=ref_node)
    affected_set = set(affected)
    return ConstraintObject(
        source_request=f"programmatic drift edit: {ctype.value} on {affected}",
        frozen_node_ids=[i for i in ids if i not in affected_set],
        affected_node_ids=affected,
        constraint_type=ctype,
        reference=reference,
        strength=Strength.SOFT,
        confidence=1.0,
    )


def validate_edit(constraint: ConstraintObject, graph: CircuitGraph) -> None:
    """The edit generator must never produce an inconsistent constraint, or the drift numbers mean nothing."""
    ids = {n.node_id for n in graph.nodes}
    affected, frozen = set(constraint.affected_node_ids), set(constraint.frozen_node_ids)
    if not affected or not affected <= ids:
        raise ValueError("edit has an empty or out-of-range affected set")
    if affected & frozen or (affected | frozen) != ids:
        raise ValueError("frozen_node_ids must be the exact complement of affected_node_ids")
    ref = constraint.reference
    if ref.type == ReferenceType.NODE and (ref.value in affected or ref.value not in ids):
        raise ValueError("NODE reference must be a valid node that is not in the affected set")


# ----------------------------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class StepResult:
    step: int
    affected: List[int]
    drift_raw: float
    drift_legalized: float
    moved_after_legalization: List[int]
    unexpected_moves: List[int]


@dataclass
class ArmResult:
    arm: str
    steps: List[StepResult] = field(default_factory=list)
    cumulative_drift: Optional[float] = None
    cumulative_moved: List[int] = field(default_factory=list)
    n_cumulative_never_touched: int = 0
    final_metrics: Optional[Dict[str, float]] = None
    total_runtime_seconds: float = 0.0
    unavailable_reason: Optional[str] = None

    @property
    def unexpected_moves(self) -> List[Tuple[int, int]]:
        return [(s.step, n) for s in self.steps for n in s.unexpected_moves]


def _check_output(placement: PlacementJSON, graph: CircuitGraph, where: str) -> None:
    got = sorted(p.node_id for p in placement.placements)
    want = sorted(n.node_id for n in graph.nodes)
    if got != want:
        raise ValueError(f"{where}: placement node ids do not match the graph ({len(got)} vs {len(want)} entries)")


def run_arm(
    arm: str,
    graph: CircuitGraph,
    baseline: PlacementJSON,
    edits: Sequence[ConstraintObject],
    seed: int,
    generate_fn: GenerateFn,
    legalize_fn: LegalizeFn,
    threshold: float = DRIFT_THRESHOLD,
) -> ArmResult:
    """Apply `edits` in order. Each edit starts from the previous step's legalized layout."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    W, H = graph.die.width, graph.die.height
    result = ArmResult(arm=arm)
    current = baseline
    touched: Set[int] = set()
    all_ids = {n.node_id for n in graph.nodes}
    started = time.perf_counter()

    for step, constraint in enumerate(edits):
        validate_edit(constraint, graph)
        frozen, guidance = constraint_to_generation_inputs(constraint, current, graph)
        passed_frozen = frozen if arm == ARM_FREEZE else []
        raw = generate_fn(graph, passed_frozen, guidance, seed + step)
        _check_output(raw, graph, f"step {step} raw output")

        never_touched = all_ids - set(constraint.affected_node_ids)
        drift_raw, _ = drift_between(current, raw, never_touched, W, H, threshold)
        unexpected = exact_changes(current, raw, [f.node_id for f in passed_frozen]) if arm == ARM_FREEZE else []

        try:
            legalized, metrics = legalize_fn(raw, graph)
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden: the external tool is optional
            result.unavailable_reason = f"{type(exc).__name__}: {exc}"
            result.steps.append(StepResult(step, list(constraint.affected_node_ids), drift_raw, float("nan"), [], unexpected))
            break
        _check_output(legalized, graph, f"step {step} legalized output")
        drift_leg, moved = drift_between(current, legalized, never_touched, W, H, threshold)
        result.steps.append(
            StepResult(step, list(constraint.affected_node_ids), drift_raw, drift_leg, moved, unexpected)
        )
        touched |= set(constraint.affected_node_ids)
        current = legalized
        result.final_metrics = metrics

    result.total_runtime_seconds = time.perf_counter() - started
    if result.unavailable_reason is None and result.steps:
        never = all_ids - touched
        result.n_cumulative_never_touched = len(never)
        result.cumulative_drift, result.cumulative_moved = drift_between(baseline, current, never, W, H, threshold)
    return result


def make_record(
    arm_result: ArmResult,
    graph: CircuitGraph,
    seed: int,
    split: str,
    experiment_name: str,
    model_variant: str,
    n_edits: int,
    provenance: Dict[str, Optional[str]],
) -> ResultRecord:
    """parent.md 4.9 record for one (arm, design, seed). Unverified in every case where the number cannot be
    trusted, so the aggregator leaves it out."""
    m = arm_result.final_metrics or {}
    unexpected = arm_result.unexpected_moves
    if arm_result.unavailable_reason:
        status = f"unavailable: {arm_result.unavailable_reason}"
    elif unexpected:
        status = f"invalid: generator moved {len(unexpected)} frozen node(s) in the raw output (generator bug, not drift)"
    elif m.get("legality_violations") not in (0, 0.0):
        status = "invalid: legalized layout still has legality violations"
    else:
        status = "verified"
    steps = arm_result.steps
    raw_vals = [s.drift_raw for s in steps]
    leg_vals = [s.drift_legalized for s in steps if not math.isnan(s.drift_legalized)]
    return ResultRecord(
        # one folder per arm: a result file is named by (design, seed) only, so two arms sharing a folder would
        # overwrite each other
        experiment_name=f"{experiment_name}_{arm_result.arm}",
        module="generator",
        method=METHOD_PREFIX + arm_result.arm,
        design_name=graph.design_name,
        split=split,
        seed=seed,
        hpwl=m.get("hpwl"),
        congestion_overflow=m.get("congestion_overflow"),
        legality_violations=None if "legality_violations" not in m else int(m["legality_violations"]),
        runtime_seconds=arm_result.total_runtime_seconds,
        verification_status=status,
        model_variant=model_variant,
        git_commit=provenance.get("git_commit") or "",
        checkpoint_path=provenance.get("checkpoint_path"),
        checkpoint_sha256=provenance.get("checkpoint_sha256"),
        hardware=provenance.get("hardware") or "",
        notes=f"drift study, {n_edits} sequential edits, threshold {DRIFT_THRESHOLD} of the die",
        # extra keys, ignored by the aggregator unless asked for as a metric
        drift_threshold=DRIFT_THRESHOLD,
        drift_cumulative=arm_result.cumulative_drift,
        drift_cumulative_n_never_touched=arm_result.n_cumulative_never_touched,
        drift_cumulative_moved=len(arm_result.cumulative_moved),
        drift_step_raw_mean=sum(raw_vals) / len(raw_vals) if raw_vals else None,
        drift_step_legalized_mean=sum(leg_vals) / len(leg_vals) if leg_vals else None,
        drift_per_step=[
            {"step": s.step, "raw": s.drift_raw, "legalized": None if math.isnan(s.drift_legalized) else s.drift_legalized,
             "n_affected": len(s.affected)}
            for s in steps
        ],
        unexpected_moves=[{"step": s, "node_id": n} for s, n in unexpected],
    )


def run_design_seed(
    graph: CircuitGraph,
    seed: int,
    n_edits: int,
    generate_fn: GenerateFn,
    legalize_fn: LegalizeFn,
    split: str,
    experiment_name: str,
    model_variant: str,
    provenance: Dict[str, Optional[str]],
    arms: Sequence[str] = ARMS,
) -> List[ResultRecord]:
    """Both arms share one baseline and one edit sequence, so they pair on (design, seed)."""
    edit_rng = random.Random(f"{graph.design_name}:{seed}:edits")
    edits = [generate_edit(graph, edit_rng) for _ in range(n_edits)]
    raw_baseline = generate_fn(graph, [], GuidanceConfig(), seed)
    _check_output(raw_baseline, graph, "baseline")
    try:
        baseline, _ = legalize_fn(raw_baseline, graph)
    except Exception as exc:  # noqa: BLE001
        reason = f"{type(exc).__name__}: {exc}"
        return [
            make_record(ArmResult(arm=a, unavailable_reason=reason), graph, seed, split, experiment_name,
                        model_variant, n_edits, provenance)
            for a in arms
        ]
    return [
        make_record(
            run_arm(a, graph, baseline, edits, seed, generate_fn, legalize_fn),
            graph, seed, split, experiment_name, model_variant, n_edits, provenance,
        )
        for a in arms
    ]


# ----------------------------------------------------------------------------------------------------------------
# real wiring (not exercised by unit tests: needs a checkpoint, real graphs and DREAMPlace/OpenROAD)
# ----------------------------------------------------------------------------------------------------------------
def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_real_fns(checkpoint: Path, device: str = "cpu") -> Tuple[GenerateFn, LegalizeFn, dict]:
    from modules.evaluation.legalizer import legalize_and_score
    from modules.generator.checkpoint_io import load_trained_pipeline

    encoder, generator, meta = load_trained_pipeline(checkpoint, device=device)
    cache: Dict[str, object] = {}

    def generate_fn(graph, frozen, guidance, seed):
        if graph.design_name not in cache:
            cache[graph.design_name] = encoder.encode(graph)
        return generator.generate(cache[graph.design_name], graph, frozen_placements=frozen or None,
                                  guidance_terms=guidance, seed=seed)

    def legalize_fn(placement, graph):
        legalized, metrics = legalize_and_score(placement, graph)
        return legalized, {
            "hpwl": metrics.hpwl, "congestion_overflow": metrics.congestion_overflow,
            "legality_violations": metrics.legality_violations, "runtime_seconds": metrics.runtime_seconds,
        }

    return generate_fn, legalize_fn, meta


def _split_for(design: str, train_designs: Optional[Sequence[str]]) -> str:
    return "train" if train_designs and design in train_designs else "test"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--designs", nargs="+", required=True, help="design names, e.g. ibm01 ibm02")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--edits", type=int, default=5, help="sequential edits per run (cumulative drift)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "results")
    ap.add_argument("--experiment-name", default="drift_edit_loop")
    args = ap.parse_args(argv)

    from experiments.train_generator import load_design  # real ISPD graphs from the cache

    generate_fn, legalize_fn, meta = build_real_fns(args.checkpoint, args.device)
    provenance = {
        "git_commit": _git_commit(), "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint), "hardware": args.device,
    }
    written = 0
    for design in args.designs:
        graph, _ = load_design(design)
        split = _split_for(design, meta.get("train_designs"))
        for seed in args.seeds:
            for rec in run_design_seed(graph, seed, args.edits, generate_fn, legalize_fn, split,
                                       args.experiment_name, "flow_matching", provenance):
                path = write_record(args.out, rec)
                written += 1
                print(f"{rec.method:18s} {design} seed{seed}: {rec.verification_status[:60]} -> {path}")
    print(f"{written} record(s) written. Aggregate with: python -m modules.evaluation.aggregate "
          f"--results {args.out} --out {args.out}/_tables "
          f"--compare drift_freeze:drift_no_freeze --metric drift_cumulative")
    return 0


if __name__ == "__main__":
    sys.exit(main())
