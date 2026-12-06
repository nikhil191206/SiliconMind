"""Result-record contract (parent.md section 4.9): reading, validating and writing
`experiments/results/<experiment_name>/result_<design_name>_seed<seed>.json`.

One JSON file per (method, design, seed). A record whose `verification_status` is not "verified", or whose
`legality_violations` is not 0, stays on disk as an audit trail but is never reportable. The aggregator
(`modules/evaluation/aggregate.py`) and the experiment harnesses (`experiments/eval_*.py`) share this module so the
contract is checked in one place.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError

MODULES = ("encoder", "generator", "evaluation", "llm", "backend")
SPLITS = ("train", "test", "macro", "supplementary")
METRIC_FIELDS = ("hpwl", "congestion_overflow", "runtime_seconds")
RESULT_GLOB = "result_*.json"
SKIPPED_DIRS = ("_tables",)  # derived output of the aggregator, never an input


class ResultRecord(BaseModel):
    """parent.md 4.9. Extra keys are allowed (a harness may add its own, e.g. `drift`) and ignored by the aggregator."""

    model_config = ConfigDict(extra="allow")

    experiment_name: str
    module: str
    method: str
    design_name: str
    split: str
    seed: int
    hpwl: Optional[float] = None
    congestion_overflow: Optional[float] = None
    legality_violations: Optional[int] = None
    runtime_seconds: Optional[float] = None
    verification_status: str
    model_variant: str = ""
    sampling_steps: Optional[int] = None
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    git_commit: str = ""
    wandb_run_id: Optional[str] = None
    hardware: str = ""
    notes: str = ""


@dataclass
class LoadedRecord:
    path: Path
    record: ResultRecord


@dataclass
class MalformedRecord:
    path: Path
    reason: str


def iter_result_files(results_dir: Path) -> Iterator[Path]:
    results_dir = Path(results_dir)
    for path in sorted(results_dir.rglob(RESULT_GLOB)):
        rel_parts = path.relative_to(results_dir).parts
        if any(part in SKIPPED_DIRS for part in rel_parts):
            continue
        yield path


def load_records(results_dir: Path) -> Tuple[List[LoadedRecord], List[MalformedRecord]]:
    """Reads every result_*.json under results_dir (not under _tables/). Files that cannot be parsed or do not meet
    the contract are returned separately so the aggregator can list them as excluded instead of dropping them."""
    loaded: List[LoadedRecord] = []
    malformed: List[MalformedRecord] = []
    for path in iter_result_files(results_dir):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            malformed.append(MalformedRecord(path, f"malformed: unreadable JSON ({exc})"))
            continue
        try:
            loaded.append(LoadedRecord(path, ResultRecord.model_validate(data)))
        except ValidationError as exc:
            fields = ", ".join(sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()}))
            malformed.append(MalformedRecord(path, f"malformed: invalid fields ({fields})"))
    return loaded, malformed


def reportable_reason(record: ResultRecord, metric: Optional[str] = None) -> Optional[str]:
    """None when the record may appear in a table, otherwise the reason it may not."""
    if record.verification_status != "verified":
        return f"verification_status != verified ({record.verification_status})"
    if record.legality_violations is None:
        return "legality_violations missing on a verified record"
    if record.legality_violations != 0:
        return f"legality_violations != 0 ({record.legality_violations})"
    for name in ((metric,) if metric else METRIC_FIELDS):
        if getattr(record, name) is None:
            return f"{name} missing"
    return None


def write_record(results_dir: Path, record: ResultRecord) -> Path:
    """Writes results_dir/<experiment_name>/result_<design_name>_seed<seed>.json (parent.md 4.9)."""
    folder = Path(results_dir) / record.experiment_name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"result_{record.design_name}_seed{record.seed}.json"
    path.write_text(json.dumps(record.model_dump(), indent=2), encoding="utf-8")
    return path
