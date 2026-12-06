"""Validates data/labeled/*.jsonl (sachi.md S1.1 acceptance): every line against the schemas, coverage rules,
and the frozen SHA-256 of the test set."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from shared.schemas.constraint import (
    ConstraintObject,
    ConstraintReference,
    ConstraintType,
    ReferenceType,
    RegionBoundingBox,
    Strength,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LABELED = REPO_ROOT / "data" / "labeled"
CONFIG = yaml.safe_load((REPO_ROOT / "config" / "shared_config.yaml").read_text(encoding="utf-8"))

# Upper bound for ids that must exist and lower bound for ids that must not (README.md, "Label conventions").
VALID_ID_BELOW = {"ibm01": 12_000, "ibm02": 19_000, "ariane": 133}
INVALID_ID_FROM = {"ibm01": 100_000, "ibm02": 100_000, "ariane": 200}
EDGE_ID_BELOW = {"ibm01": 13_000, "ibm02": 19_000}


def _load(name):
    return [json.loads(line) for line in (LABELED / name).read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def dev():
    return _load("constraint_pairs_dev.jsonl")


@pytest.fixture(scope="module")
def test_rows():
    return _load("constraint_pairs_test.jsonl")


def _allowed_designs():
    split = CONFIG["dataset_split"]
    return set(split["train_chips"]) | set(split["test_chips"]) | set(split["macro_designs"])


def _to_constraint(row) -> ConstraintObject:
    """Builds a real ConstraintObject from `expected`, so every label is checked against the project schema."""
    exp = row["expected"]
    if exp["constraint_type"] == "UNCLEAR":
        return ConstraintObject(
            source_request=row["request"], frozen_node_ids=[], affected_node_ids=[],
            constraint_type=ConstraintType.UNCLEAR,
            reference=ConstraintReference(type=ReferenceType.NODE, value=0), strength=Strength.SOFT, confidence=0.3,
        )
    ref = exp["reference"]
    if ref["type"] == "REGION":
        v = ref["value"]
        value = RegionBoundingBox(x_min=v["x_min"], y_min=v["y_min"], x_max=v["x_max"], y_max=v["y_max"])
    else:
        value = ref["value"]
    return ConstraintObject(
        source_request=row["request"], frozen_node_ids=[], affected_node_ids=exp["affected_node_ids"],
        constraint_type=ConstraintType(exp["constraint_type"]),
        reference=ConstraintReference(type=ReferenceType(ref["type"]), value=value),
        strength=Strength(exp["strength"]), confidence=1.0,
    )


@pytest.mark.parametrize("name", ["constraint_pairs_dev.jsonl", "constraint_pairs_test.jsonl"])
def test_every_line_matches_the_row_format(name):
    rows = _load(name)
    ids = set()
    for r in rows:
        assert set(r) == {"id", "design", "request", "context", "expected", "notes"}, r["id"]
        assert r["id"] not in ids, f"duplicate id {r['id']}"
        ids.add(r["id"])
        assert r["design"] in _allowed_designs(), f"{r['id']}: {r['design']} is not a real design from shared_config.yaml"
        assert isinstance(r["request"], str) and r["request"].strip()
        assert set(r["context"]) == {"node_ids", "placement_ref"}
        assert all(isinstance(i, int) for i in r["context"]["node_ids"])
        assert isinstance(r["context"]["placement_ref"], str) and r["context"]["placement_ref"]
        exp = r["expected"]
        assert set(exp) == {"constraint_type", "affected_node_ids", "reference", "strength", "requires_clarification"}
        assert exp["constraint_type"] in ConstraintType.__members__

        constraint = _to_constraint(r)  # schema validation of the label itself
        if exp["constraint_type"] == "UNCLEAR":
            assert exp["affected_node_ids"] == [] and exp["reference"] is None and exp["strength"] is None
            assert exp["requires_clarification"] is True
        else:
            assert exp["requires_clarification"] is False
            assert exp["affected_node_ids"], f"{r['id']}: clear row needs at least one affected node"
            assert exp["strength"] in ("HARD", "SOFT")
            assert not constraint.requires_clarification()
            ref = exp["reference"]
            if ref["type"] == "REGION":
                v = ref["value"]
                assert v["units"] == "die_fraction"
                assert 0 <= v["x_min"] < v["x_max"] <= 1 and 0 <= v["y_min"] < v["y_max"] <= 1
            elif ref["type"] == "NODE":
                assert ref["value"] not in exp["affected_node_ids"], f"{r['id']}: reference is also affected"
            # every id the label relies on is written in the request
            assert set(exp["affected_node_ids"]) <= set(r["context"]["node_ids"]), r["id"]


@pytest.mark.parametrize("name", ["constraint_pairs_dev.jsonl", "constraint_pairs_test.jsonl"])
def test_ids_stay_inside_or_outside_the_real_design_as_labelled(name):
    for r in _load(name):
        d, exp = r["design"], r["expected"]
        if exp["constraint_type"] == "UNCLEAR":
            if "outside the design" in r["notes"]:
                assert any(i >= INVALID_ID_FROM[d] for i in r["context"]["node_ids"]), r["id"]
            continue
        for nid in exp["affected_node_ids"]:
            assert 0 <= nid < VALID_ID_BELOW[d], f"{r['id']}: {nid} may not exist in {d}"
        ref = exp["reference"]
        if ref["type"] == "NODE":
            assert 0 <= ref["value"] < VALID_ID_BELOW[d], r["id"]
        if ref["type"] == "EDGE":
            assert d in EDGE_ID_BELOW and 0 <= ref["value"] < EDGE_ID_BELOW[d], r["id"]


def test_test_set_alone_meets_the_minimum_size(test_rows):
    assert len(test_rows) >= CONFIG["evaluation"]["llm_constraint_labeled_set_min_size"]


def test_dev_and_test_do_not_share_requests(dev, test_rows):
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()  # noqa: E731
    shared = {norm(r["request"]) for r in dev} & {norm(r["request"]) for r in test_rows}
    assert not shared, f"requests appear in both dev and test: {shared}"


@pytest.mark.parametrize("fixture_name", ["dev", "test_rows"])
def test_coverage_of_types_strengths_and_references(request, fixture_name):
    rows = request.getfixturevalue(fixture_name)
    types = {r["expected"]["constraint_type"] for r in rows}
    assert types == set(ConstraintType.__members__), f"missing types: {set(ConstraintType.__members__) - types}"
    clear = [r for r in rows if r["expected"]["constraint_type"] != "UNCLEAR"]
    assert {r["expected"]["strength"] for r in clear} == {"HARD", "SOFT"}
    assert {r["expected"]["reference"]["type"] for r in clear} == {"NODE", "REGION", "EDGE"}
    unclear_share = sum(r["expected"]["requires_clarification"] for r in rows) / len(rows)
    assert unclear_share >= 0.25, f"only {unclear_share:.1%} ambiguous/UNCLEAR rows"


def test_test_set_covers_the_required_phrasing_variety(test_rows):
    reqs = [r["request"] for r in test_rows]
    assert any(re.search(r"\bo\d+\b", q) for q in reqs), "no DEF-style o<id> references"
    assert any(re.search(r"node_\d+", q) for q in reqs), "no node_<id> references"
    assert any(re.search(r"\bmacro \d+", q, re.I) for q in reqs), "no 'macro <id>' references"
    assert any("bare ids" in r["notes"] for r in test_rows), "no bare-id rows"
    assert any(re.search(r"(corner|edge|half|center|middle)", q) for q in reqs), "no regional phrases"
    assert any(re.search(r"(don't|do not|never|not|no |stop|avoid)", q, re.I) for q in reqs), "no negations"
    assert sum(1 for r in test_rows if "typo" in r["notes"]) >= 2, "too few typo rows"
    assert sum(1 for r in test_rows if "outside the design" in r["notes"]) >= 3, "too few unresolvable-id rows"
    assert sum(1 for r in test_rows if len(r["expected"]["affected_node_ids"]) >= 2) >= 2, "too few multi-node rows"


def test_test_set_matches_its_frozen_hash():
    recorded = (LABELED / "constraint_pairs_test.sha256").read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256((LABELED / "constraint_pairs_test.jsonl").read_bytes()).hexdigest()
    assert actual == recorded, (
        "constraint_pairs_test.jsonl changed after the freeze. If that was deliberate, record the old hash, the new "
        "hash, the reason and the date in data/labeled/README.md and update constraint_pairs_test.sha256."
    )
    assert recorded in (LABELED / "README.md").read_text(encoding="utf-8"), "README.md does not record the frozen hash"


def test_labeled_files_are_tracked_by_git_not_ignored():
    try:
        out = subprocess.run(
            ["git", "check-ignore", "-v", "data/labeled/constraint_pairs_dev.jsonl", "data/labeled/constraint_pairs_test.jsonl"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git not available")
    if out.returncode not in (0, 1):
        pytest.skip(f"not a git checkout ({out.stderr.strip()})")
    assert out.returncode == 1 and out.stdout == "", f".gitignore ignores the labeled files: {out.stdout}"
