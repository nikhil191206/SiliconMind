"""Constraint-parser precision/recall harness (E7, sachi.md S1.1).

Scores `modules/llm_interaction/constraint_parser.py` against the hand-labeled set in `data/labeled/`.

    # deterministic heuristic parser on the dev set (no API key, no network)
    python -m experiments.eval_constraint_parser --split dev --path heuristic

    # live LLM on the dev set, 3 repeats at temperature 0, before/after the grounded prompt
    python -m experiments.eval_constraint_parser --split dev --path llm --prompt-version v0
    python -m experiments.eval_constraint_parser --split dev --path llm --prompt-version v1

    # final test run, once, after the parser/prompt/model code is tagged llm-freeze-v1 (sachi.md S2.1)
    python -m experiments.eval_constraint_parser --split test --path llm --final

Rules enforced here (sachi.md hard rules):
  * the held-out test split runs only with --final, only if the git tag `llm-freeze-v1` exists, and only if the
    file still matches the SHA-256 recorded in data/labeled/constraint_pairs_test.sha256;
  * the LLM path never falls back to the heuristic parser. A failed call is retried, then recorded as an error and
    reported; the run exits non-zero unless --allow-errors is given. Heuristic and LLM results go to separate
    files and are labelled with their path;
  * the live model varies run to run on borderline phrasing even at temperature 0, so the LLM path runs
    --repeats times (default 3) and reports mean +/- std over repeats.

Metrics (each with a 95 % bootstrap CI over examples; UNCLEAR is a class):
  per-class precision/recall/F1 for constraint_type, macro-F1 (classes with support) and micro-F1 (= accuracy);
  affected_node_ids set precision/recall (micro over rows, so ids predicted for a row that should be UNCLEAR are
  false positives) and exact-set-match rate; reference exact match (node/net ids equal, regions IoU >= 0.5 in die
  fractions) on rows where a reference is expected; strength accuracy on those rows; clarification-trigger
  precision/recall/F1 (positive = constraint.requires_clarification()); and confidence calibration (mean confidence
  on correct vs incorrect parses). A parse is "correct" when type, affected set and reference all match (an
  UNCLEAR row is correct when the parser asks for clarification).
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.llm_interaction.constraint_parser import (  # noqa: E402
    DEFAULT_PROMPT_VERSION,
    LLMParseError,
    ParseOutcome,
    _fallback_parse_heuristic,
    parse_constraint_traced,
)
from shared.schemas.circuit_graph import CircuitGraph  # noqa: E402
from shared.schemas.constraint import ConstraintObject, ConstraintType, ReferenceType, RegionBoundingBox  # noqa: E402
from shared.schemas.placement import PlacementJSON  # noqa: E402

CONSTRAINT_TYPES = [t.value for t in ConstraintType]
FREEZE_TAG = "llm-freeze-v1"
IOU_THRESHOLD = 0.5
DEFAULT_LABELED_DIR = REPO_ROOT / "data" / "labeled"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results" / "llm_constraint_dev"


class DesignGraphNotFoundError(FileNotFoundError):
    """The real graph for a labeled design is not in data/processed/. Run `python -m data.processed.build_cache`."""


class TestSplitNotAllowedError(RuntimeError):
    """Raised when the held-out test split is requested outside the S2.1 final-run conditions."""

    __test__ = False  # not a pytest test class


# --------------------------------------------------------------------------------------------------------------
# Labeled data
# --------------------------------------------------------------------------------------------------------------


def load_labeled(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_tag_exists(tag: str) -> bool:
    try:
        out = subprocess.run(
            ["git", "tag", "--list", tag], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return tag in out.stdout.split()


def git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def check_test_split_allowed(
    final: bool, labeled_dir: Path, tag_exists: Callable[[str], bool] = git_tag_exists
) -> None:
    """Gate for --split test. Raises TestSplitNotAllowedError unless every condition holds."""
    if not final:
        raise TestSplitNotAllowedError("the test split runs only with --final (sachi.md S2.1); use --split dev while iterating")
    if not tag_exists(FREEZE_TAG):
        raise TestSplitNotAllowedError(
            f"git tag {FREEZE_TAG!r} does not exist. Freeze the prompt/model/parser code and tag it first "
            f"(git tag {FREEZE_TAG}); the test set is touched once, after the freeze."
        )
    test_path = Path(labeled_dir) / "constraint_pairs_test.jsonl"
    hash_path = Path(labeled_dir) / "constraint_pairs_test.sha256"
    recorded = hash_path.read_text().split()[0].strip() if hash_path.exists() else None
    actual = sha256_file(test_path)
    if recorded != actual:
        raise TestSplitNotAllowedError(
            f"{test_path.name} no longer matches the frozen SHA-256 ({recorded} recorded, {actual} actual)"
        )


# --------------------------------------------------------------------------------------------------------------
# Context (graph + placement) for each labeled row
# --------------------------------------------------------------------------------------------------------------


def default_graph_loader(design: str) -> CircuitGraph:
    matches = sorted((REPO_ROOT / "data" / "processed").glob(f"*/{design}.json"))
    if not matches:
        raise DesignGraphNotFoundError(
            f"no cached graph for {design!r} under data/processed/*/{design}.json; "
            "run `python -m data.processed.build_cache` after downloading the datasets (data/README.md)"
        )
    return CircuitGraph.model_validate_json(matches[0].read_text(encoding="utf-8"))


def default_placement_loader(design: str, placement_ref: str, graph: CircuitGraph) -> Tuple[PlacementJSON, str]:
    """Returns (placement, source_label). A real placement file wins; otherwise a deterministic grid placement of the
    real graph, labelled so it cannot be mistaken for a real one."""
    path = REPO_ROOT / "data" / "processed" / "placements" / design / f"{placement_ref}.json"
    if path.exists():
        return PlacementJSON.model_validate_json(path.read_text(encoding="utf-8")), f"file:{placement_ref}"
    from shared.mocks.mock_placement import make_mock_placement

    return make_mock_placement(graph), "grid_stand_in"


class ContextProvider:
    def __init__(
        self,
        graph_loader: Optional[Callable[[str], CircuitGraph]] = None,
        placement_loader: Optional[Callable[[str, str, CircuitGraph], Tuple[PlacementJSON, str]]] = None,
        require_real_placement: bool = False,
    ):
        self._graph_loader = graph_loader or default_graph_loader
        self._placement_loader = placement_loader or default_placement_loader
        self._require_real = require_real_placement
        self._graphs: Dict[str, CircuitGraph] = {}
        self._placements: Dict[Tuple[str, str], Tuple[PlacementJSON, str]] = {}

    def get(self, design: str, placement_ref: str) -> Tuple[CircuitGraph, PlacementJSON, str]:
        if design not in self._graphs:
            self._graphs[design] = self._graph_loader(design)
        graph = self._graphs[design]
        key = (design, placement_ref)
        if key not in self._placements:
            self._placements[key] = self._placement_loader(design, placement_ref, graph)
        placement, source = self._placements[key]
        if self._require_real and source == "grid_stand_in":
            raise FileNotFoundError(
                f"--require-real-placement: no data/processed/placements/{design}/{placement_ref}.json"
            )
        return graph, placement, source


def validate_against_graphs(rows: Sequence[dict], provider: ContextProvider) -> List[str]:
    """Checks every labeled id against the real graphs. Returns a list of problems (empty = consistent)."""
    problems: List[str] = []
    for r in rows:
        graph, _, _ = provider.get(r["design"], r["context"]["placement_ref"])
        n_nodes, n_nets = graph.num_nodes, graph.num_hyperedges
        exp = r["expected"]
        if exp["constraint_type"] == "UNCLEAR":
            if "outside the design" in r.get("notes", "") and all(i < n_nodes for i in r["context"]["node_ids"]):
                problems.append(f"{r['id']}: marked 'outside the design' but all ids exist in {r['design']} ({n_nodes} nodes)")
            continue
        for nid in exp["affected_node_ids"]:
            if not 0 <= nid < n_nodes:
                problems.append(f"{r['id']}: affected id {nid} not in {r['design']} ({n_nodes} nodes)")
        ref = exp["reference"]
        if ref["type"] == "NODE" and not 0 <= ref["value"] < n_nodes:
            problems.append(f"{r['id']}: reference node {ref['value']} not in {r['design']}")
        if ref["type"] == "EDGE" and not 0 <= ref["value"] < n_nets:
            problems.append(f"{r['id']}: reference net {ref['value']} not in {r['design']} ({n_nets} nets)")
    return problems


# --------------------------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------------------------


def _iou(a: Dict[str, float], b: Dict[str, float]) -> float:
    ix = max(0.0, min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"]))
    iy = max(0.0, min(a["y_max"], b["y_max"]) - max(a["y_min"], b["y_min"]))
    inter = ix * iy
    area_a = max(0.0, a["x_max"] - a["x_min"]) * max(0.0, a["y_max"] - a["y_min"])
    area_b = max(0.0, b["x_max"] - b["x_min"]) * max(0.0, b["y_max"] - b["y_min"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def reference_matches(expected_ref: dict, predicted: ConstraintObject, die_width: float, die_height: float) -> bool:
    pred_ref = predicted.reference
    if pred_ref.type.value != expected_ref["type"]:
        return False
    if expected_ref["type"] == "REGION":
        if not isinstance(pred_ref.value, RegionBoundingBox):
            return False
        pred_box = {
            "x_min": pred_ref.value.x_min / die_width,
            "x_max": pred_ref.value.x_max / die_width,
            "y_min": pred_ref.value.y_min / die_height,
            "y_max": pred_ref.value.y_max / die_height,
        }
        return _iou(pred_box, expected_ref["value"]) >= IOU_THRESHOLD
    return isinstance(pred_ref.value, int) and pred_ref.value == expected_ref["value"]


def score_example(example: dict, predicted: ConstraintObject, die_width: float, die_height: float) -> dict:
    exp = example["expected"]
    exp_type = exp["constraint_type"]
    pred_type = predicted.constraint_type.value
    exp_set, pred_set = set(exp["affected_node_ids"]), set(predicted.affected_node_ids)

    ref_applicable = exp_type != "UNCLEAR"
    ref_correct = reference_matches(exp["reference"], predicted, die_width, die_height) if ref_applicable else None
    strength_correct = (predicted.strength.value == exp["strength"]) if ref_applicable else None
    pred_clar = predicted.requires_clarification()
    exp_clar = bool(exp["requires_clarification"])

    if exp_type == "UNCLEAR":
        fully_correct = pred_clar
    else:
        fully_correct = pred_type == exp_type and exp_set == pred_set and bool(ref_correct)

    return {
        "id": example["id"],
        "expected_type": exp_type,
        "pred_type": pred_type,
        "type_correct": exp_type == pred_type,
        "affected_tp": len(exp_set & pred_set),
        "affected_fp": len(pred_set - exp_set),
        "affected_fn": len(exp_set - pred_set),
        "affected_exact": exp_set == pred_set,
        "reference_applicable": ref_applicable,
        "reference_correct": ref_correct,
        "strength_applicable": ref_applicable,
        "strength_correct": strength_correct,
        "expected_clarification": exp_clar,
        "predicted_clarification": pred_clar,
        "confidence": float(predicted.confidence),
        "fully_correct": bool(fully_correct),
    }


def _ratio(num: float, den: float) -> Optional[float]:
    return num / den if den > 0 else None


def _f1(p: Optional[float], r: Optional[float]) -> Optional[float]:
    if p is None or r is None:
        return None
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def compute_metrics(scores: Sequence[dict]) -> Dict[str, Optional[float]]:
    n = len(scores)
    m: Dict[str, Optional[float]] = {"n": float(n)}
    if n == 0:
        return m

    f1_by_class = []
    for cls in CONSTRAINT_TYPES:
        tp = sum(1 for s in scores if s["expected_type"] == cls and s["pred_type"] == cls)
        fp = sum(1 for s in scores if s["expected_type"] != cls and s["pred_type"] == cls)
        fn = sum(1 for s in scores if s["expected_type"] == cls and s["pred_type"] != cls)
        p, r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        f1 = _f1(p, r)
        support = tp + fn
        if support > 0 and f1 is None:  # class present but never predicted: precision undefined, recall 0
            f1 = 0.0
        m[f"precision/{cls}"], m[f"recall/{cls}"], m[f"f1/{cls}"] = p, r, f1
        if support > 0 and f1 is not None:
            f1_by_class.append(f1)
    m["type_macro_f1"] = float(np.mean(f1_by_class)) if f1_by_class else None
    m["type_micro_f1"] = sum(1 for s in scores if s["type_correct"]) / n

    tp = sum(s["affected_tp"] for s in scores)
    fp = sum(s["affected_fp"] for s in scores)
    fn = sum(s["affected_fn"] for s in scores)
    m["affected_precision"] = _ratio(tp, tp + fp)
    m["affected_recall"] = _ratio(tp, tp + fn)
    m["affected_exact_match"] = sum(1 for s in scores if s["affected_exact"]) / n

    ref_rows = [s for s in scores if s["reference_applicable"]]
    m["reference_exact_match"] = _ratio(sum(1 for s in ref_rows if s["reference_correct"]), len(ref_rows))
    m["strength_accuracy"] = _ratio(sum(1 for s in ref_rows if s["strength_correct"]), len(ref_rows))

    ctp = sum(1 for s in scores if s["expected_clarification"] and s["predicted_clarification"])
    cfp = sum(1 for s in scores if not s["expected_clarification"] and s["predicted_clarification"])
    cfn = sum(1 for s in scores if s["expected_clarification"] and not s["predicted_clarification"])
    cp, cr = _ratio(ctp, ctp + cfp), _ratio(ctp, ctp + cfn)
    m["clarification_precision"], m["clarification_recall"] = cp, cr
    m["clarification_f1"] = _f1(cp, cr) if cp is not None and cr is not None else (0.0 if ctp == 0 and (cfp or cfn) else None)

    correct = [s["confidence"] for s in scores if s["fully_correct"]]
    incorrect = [s["confidence"] for s in scores if not s["fully_correct"]]
    m["confidence_mean_correct"] = float(np.mean(correct)) if correct else None
    m["confidence_mean_incorrect"] = float(np.mean(incorrect)) if incorrect else None
    m["confidence_gap"] = (
        m["confidence_mean_correct"] - m["confidence_mean_incorrect"]
        if correct and incorrect
        else None
    )
    m["fully_correct_rate"] = len(correct) / n
    return m


def summarize(
    per_repeat_scores: Sequence[Sequence[dict]], n_boot: int = 1000, seed: int = 0
) -> Dict[str, Dict[str, Optional[float]]]:
    """Point estimate (mean over repeats), std over repeats, and a 95 % percentile bootstrap CI over examples.

    Each bootstrap draw resamples the example indices once and applies them to every repeat, then averages the
    metric over repeats, so the interval reflects example sampling error of the repeat-averaged metric."""
    per_repeat = [compute_metrics(s) for s in per_repeat_scores]
    keys = [k for k in per_repeat[0] if k != "n"]

    def _mean(vals: List[Optional[float]]) -> Optional[float]:
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    summary: Dict[str, Dict[str, Optional[float]]] = {}
    for k in keys:
        vals = [pm[k] for pm in per_repeat if pm.get(k) is not None]
        summary[k] = {
            "mean": _mean([pm.get(k) for pm in per_repeat]),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }

    n = len(per_repeat_scores[0])
    if n_boot > 0 and n > 0:
        rng = np.random.default_rng(seed)
        draws: Dict[str, List[float]] = {k: [] for k in keys}
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            boot = [compute_metrics([rep[i] for i in idx]) for rep in per_repeat_scores]
            for k in keys:
                v = _mean([b.get(k) for b in boot])
                if v is not None:
                    draws[k].append(v)
        for k in keys:
            summary[k]["ci95"] = (
                [float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5))] if draws[k] else None
            )
    return summary


# --------------------------------------------------------------------------------------------------------------
# Running a parser over the labeled rows
# --------------------------------------------------------------------------------------------------------------


def make_parse_fn(
    path: str, prompt_version: str, model: Optional[str], retries: int, backoff_seconds: float, sleep_fn=time.sleep
) -> Callable[[str, PlacementJSON, CircuitGraph], ParseOutcome]:
    if path == "heuristic":

        def _heuristic(text, placement, graph):
            return ParseOutcome(constraint=_fallback_parse_heuristic(text, placement, graph), path="heuristic")

        return _heuristic

    def _llm(text, placement, graph):
        last: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                outcome = parse_constraint_traced(
                    text, placement, graph=graph, model=model, prompt_version=prompt_version,
                    allow_heuristic_fallback=False,
                )
                return outcome
            except LLMParseError as exc:
                last = exc
                if attempt < retries:
                    sleep_fn(backoff_seconds * (2**attempt))
        raise LLMParseError(f"after {retries + 1} attempts: {last}")

    return _llm


def run_split(
    rows: Sequence[dict],
    provider: ContextProvider,
    parse_fn: Callable[[str, PlacementJSON, CircuitGraph], ParseOutcome],
    sleep_seconds: float = 0.0,
    sleep_fn=time.sleep,
) -> Tuple[List[dict], List[dict]]:
    """One pass over the rows. Returns (scores for rows that parsed, records for every row incl. errors)."""
    scores, records = [], []
    for r in rows:
        graph, placement, source = provider.get(r["design"], r["context"]["placement_ref"])
        record = {"id": r["id"], "placement_source": source}
        try:
            outcome = parse_fn(r["request"], placement, graph)
        except LLMParseError as exc:
            record["error"] = str(exc)
            records.append(record)
            continue
        finally:
            if sleep_seconds:
                sleep_fn(sleep_seconds)
        score = score_example(r, outcome.constraint, graph.die.width, graph.die.height)
        scores.append(score)
        c = outcome.constraint
        record.update(
            {
                "path": outcome.path,
                "model": outcome.model,
                "provider": outcome.provider,
                "pred": {
                    "constraint_type": c.constraint_type.value,
                    "affected_node_ids": c.affected_node_ids,
                    "reference": json.loads(c.reference.model_dump_json()),
                    "strength": c.strength.value,
                    "confidence": c.confidence,
                },
                "fully_correct": score["fully_correct"],
                "latency_seconds": outcome.latency_seconds,
                "prompt_tokens": outcome.prompt_tokens,
                "completion_tokens": outcome.completion_tokens,
            }
        )
        records.append(record)
    return scores, records


def slug(text: Optional[str]) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "-" for ch in (text or "default"))


def evaluate(
    rows: Sequence[dict],
    provider: ContextProvider,
    path: str,
    repeats: int,
    prompt_version: str,
    model: Optional[str],
    n_boot: int,
    seed: int,
    retries: int,
    backoff_seconds: float,
    sleep_seconds: float,
    allow_errors: bool,
) -> dict:
    parse_fn = make_parse_fn(path, prompt_version, model, retries, backoff_seconds)
    per_repeat_scores: List[List[dict]] = []
    all_records: List[dict] = []
    n_errors = 0
    for rep in range(repeats):
        scores, records = run_split(rows, provider, parse_fn, sleep_seconds=sleep_seconds)
        errors = len(rows) - len(scores)
        n_errors += errors
        for rec in records:
            rec["repeat"] = rep
        all_records.extend(records)
        per_repeat_scores.append(scores)
    if path == "llm" and any(r.get("path") not in (None, "llm") for r in all_records):
        raise RuntimeError("a heuristic result reached the LLM path; refusing to mix them (sachi.md hard rule)")
    if n_errors and not allow_errors:
        raise RuntimeError(
            f"{n_errors} call(s) failed after retries; no metrics written. Re-run, raise --retries/--sleep-seconds "
            "for rate limits, or pass --allow-errors to score the examples that did parse."
        )
    # Bootstrap resamples example indices jointly across repeats, so every repeat must cover the same examples.
    common = sorted(set.intersection(*[{s["id"] for s in sc} for sc in per_repeat_scores])) if per_repeat_scores else []
    by_id = [{s["id"]: s for s in sc} for sc in per_repeat_scores]
    aligned = [[bid[i] for i in common] for bid in by_id]
    metrics = summarize(aligned, n_boot=n_boot, seed=seed) if aligned and common else {}

    lat = [r["latency_seconds"] for r in all_records if r.get("latency_seconds") is not None]
    ptok = [r["prompt_tokens"] for r in all_records if r.get("prompt_tokens") is not None]
    ctok = [r["completion_tokens"] for r in all_records if r.get("completion_tokens") is not None]
    models_seen = sorted({r["model"] for r in all_records if r.get("model")})
    providers_seen = sorted({r["provider"] for r in all_records if r.get("provider")})
    return {
        "path": path,
        "prompt_version": prompt_version if path == "llm" else None,
        "model": models_seen[0] if len(models_seen) == 1 else (models_seen or None),
        "provider": providers_seen[0] if len(providers_seen) == 1 else (providers_seen or None),
        "repeats": repeats,
        "n_examples": len(rows),
        "n_scored_examples": len(common),
        "n_errors": n_errors,
        "bootstrap": {"n_resamples": n_boot, "seed": seed, "interval": "95% percentile"},
        "placement_sources": dict(Counter(r["placement_source"] for r in all_records)),
        "metrics": metrics,
        "per_repeat_metrics": [compute_metrics(sc) for sc in per_repeat_scores],
        "latency_seconds_mean": float(np.mean(lat)) if lat else None,
        "prompt_tokens_total": int(sum(ptok)) if ptok else None,
        "completion_tokens_total": int(sum(ctok)) if ctok else None,
    }, all_records


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------


def _fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def print_summary(result: dict) -> None:
    print(f"\npath={result['path']} prompt={result['prompt_version']} model={result.get('model')} provider={result.get('provider')} "
          f"examples={result['n_scored_examples']}/{result['n_examples']} repeats={result['repeats']} "
          f"errors={result['n_errors']} placement_sources={result['placement_sources']}")
    headline = [
        "type_micro_f1", "type_macro_f1", "affected_precision", "affected_recall", "affected_exact_match",
        "reference_exact_match", "strength_accuracy", "clarification_precision", "clarification_recall",
        "clarification_f1", "confidence_mean_correct", "confidence_mean_incorrect", "fully_correct_rate",
    ]
    for k in headline:
        m = result["metrics"].get(k)
        if not m:
            continue
        ci = m.get("ci95")
        ci_txt = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "[n/a]"
        print(f"  {k:28s} {_fmt(m['mean'])} +/- {_fmt(m['std'])}  95% CI {ci_txt}")
    print("  per-class F1:", {c: _fmt(result["metrics"].get(f"f1/{c}", {}).get("mean")) for c in CONSTRAINT_TYPES})


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--path", choices=["heuristic", "llm"], required=True)
    ap.add_argument("--prompt-version", choices=["v0", "v1"], default=DEFAULT_PROMPT_VERSION)
    ap.add_argument("--model", default=None, help="LLM model id (default: LLM_MODEL env var or the provider default)")
    ap.add_argument("--repeats", type=int, default=None, help="default 3 for --path llm, 1 for heuristic")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--backoff-seconds", type=float, default=2.0)
    ap.add_argument("--sleep-seconds", type=float, default=0.0, help="pause after every call (provider rate limits)")
    ap.add_argument("--allow-errors", action="store_true")
    ap.add_argument("--final", action="store_true", help="required for --split test (sachi.md S2.1)")
    ap.add_argument("--require-real-placement", action="store_true")
    ap.add_argument("--validate-against-cache", action="store_true", help="check labeled ids against data/processed graphs and exit")
    ap.add_argument("--labeled-dir", type=Path, default=DEFAULT_LABELED_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--max-examples", type=int, default=None, help="debug only; results are labelled with the subset size")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    labeled_dir = Path(args.labeled_dir)

    if args.split == "test":
        check_test_split_allowed(args.final, labeled_dir)
    rows = load_labeled(labeled_dir / f"constraint_pairs_{args.split}.jsonl")
    if args.max_examples:
        rows = rows[: args.max_examples]

    provider = ContextProvider(require_real_placement=args.require_real_placement)

    if args.validate_against_cache:
        problems = validate_against_graphs(rows, provider)
        print("\n".join(problems) if problems else f"all {len(rows)} {args.split} rows consistent with the cached graphs")
        return 1 if problems else 0

    repeats = args.repeats or (3 if args.path == "llm" else 1)
    if args.path == "llm":
        import shared.env  # noqa: F401  (loads .env)

    result, records = evaluate(
        rows, provider, args.path, repeats, args.prompt_version, args.model, args.bootstrap, args.seed,
        args.retries, args.backoff_seconds, args.sleep_seconds, args.allow_errors,
    )
    result["split"] = args.split
    result["dataset_sha256"] = sha256_file(labeled_dir / f"constraint_pairs_{args.split}.jsonl")
    result["git_commit"] = git_commit()
    result["max_examples"] = args.max_examples

    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "experiments" / "results" / ("llm_constraint_final" if args.split == "test" else "llm_constraint_dev")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"constraint_eval_{args.split}_{args.path}" + (
        f"_{slug(result['model'] if isinstance(result['model'], str) else args.model)}_{args.prompt_version}"
        if args.path == "llm" else ""
    )
    (out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out_dir / f"{stem}_predictions.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print_summary(result)
    print(f"\nwrote {out_dir / (stem + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
