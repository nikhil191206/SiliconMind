"""Natural-Language Constraint Parser — TECHNICAL.md Section 4.D / Section 3.4.

Owned by Person D.
Translates a designer's plain-language layout critique into a structured
ConstraintObject (Section 3.4) for Person B's placement-edit mechanism.

Hard Rule (Section 3.4 / 1.7):
If constraint_type == UNCLEAR or confidence < 0.6, requires_clarification()
returns True — Person B's generator MUST NOT be called in this case.
"""

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from shared.schemas.circuit_graph import CircuitGraph, NodeType
from shared.schemas.constraint import (
    ConstraintObject,
    ConstraintReference,
    ConstraintType,
    ReferenceType,
    RegionBoundingBox,
    Strength,
)
from shared.schemas.placement import PlacementJSON


def _fallback_parse_heuristic(
    nl_text: str, current_placement: PlacementJSON, graph: Optional[CircuitGraph] = None
) -> ConstraintObject:
    """Deterministic heuristic parser for offline/test fallback.

    Parses natural language phrases like:
      - "Move node_0 away from node_1"
      - "Move SRAM_0 away from the left edge"
      - "Move MACRO_0 closer to MACRO_1"
      - "Move node_2 to region 10 10 50 50"
      - "Move that block" (ambiguous -> UNCLEAR)
    """
    text_lower = nl_text.lower().strip()
    all_node_ids = [p.node_id for p in current_placement.placements]

    # Check for ambiguous requests without explicit target node or macro reference.
    # Digit-extraction pattern note: a plain `\b(\d+)\b` does NOT match the "0" in
    # "node_0" — `_` counts as a word character, so there is no \b boundary between
    # "node_" and "0". That silently turned "move node_0 away from node_1" into a
    # self-referential "move node 0 away from node 0" (both digits vanished, so it
    # fell back to the first placed node for both the affected node and its own
    # reference), which produced a zero-distance guidance target end-to-end through
    # generation. Matching on "not immediately preceded by a letter or digit"
    # instead treats `_`/`#`/whitespace/start-of-string as valid separators, so
    # "node_0", "SRAM_0", "macro#1", and a bare "10" all extract correctly.
    _ID_PATTERN = r"(?<![a-zA-Z0-9])(\d+)"
    ambiguous_triggers = ["move that", "move it", "change something", "too close", "fix placement", "optimize"]
    has_explicit_id = bool(re.search(_ID_PATTERN, text_lower))

    if any(trigger in text_lower for trigger in ambiguous_triggers) and not has_explicit_id:
        return ConstraintObject(
            source_request=nl_text,
            frozen_node_ids=all_node_ids,
            affected_node_ids=[],
            constraint_type=ConstraintType.UNCLEAR,
            reference=ConstraintReference(type=ReferenceType.NODE, value=all_node_ids[0] if all_node_ids else 0),
            strength=Strength.SOFT,
            confidence=0.3,
        )

    # Extract node numbers mentioned in text. Only the FIRST valid node id is
    # the node being moved (`affected_nodes`) — a second id in phrasing like
    # "move node_0 away from node_1" is the reference point, not something
    # else being moved, and must stay out of affected_nodes so it's frozen
    # like every other untouched node (see digits[1] used as ref_val below;
    # collecting every matching digit here previously put the reference node
    # in both affected_nodes and, incorrectly, never in frozen_node_ids).
    digits = [int(m) for m in re.findall(_ID_PATTERN, text_lower)]

    affected_nodes: List[int] = []
    for d in digits:
        if d in all_node_ids:
            affected_nodes = [d]
            break

    if not affected_nodes:
        # If no digits matched node IDs, default to first node if available or mark UNCLEAR
        if all_node_ids:
            affected_nodes = [all_node_ids[0]]
        else:
            return ConstraintObject(
                source_request=nl_text,
                frozen_node_ids=[],
                affected_node_ids=[],
                constraint_type=ConstraintType.UNCLEAR,
                reference=ConstraintReference(type=ReferenceType.NODE, value=0),
                strength=Strength.SOFT,
                confidence=0.4,
            )

    # Determine constraint type and reference
    c_type = ConstraintType.MOVE_AWAY_FROM
    ref_type = ReferenceType.NODE
    ref_val: Union[int, RegionBoundingBox] = affected_nodes[0]
    confidence = 0.85

    if "toward" in text_lower or "closer" in text_lower or "near" in text_lower:
        c_type = ConstraintType.MOVE_TOWARD
        if len(digits) >= 2 and digits[1] in all_node_ids:
            ref_val = digits[1]
    elif "away" in text_lower or "far" in text_lower or "distance" in text_lower:
        c_type = ConstraintType.MOVE_AWAY_FROM
        if len(digits) >= 2 and digits[1] in all_node_ids:
            ref_val = digits[1]
    elif "forbid region" in text_lower or "avoid region" in text_lower:
        c_type = ConstraintType.FORBID_REGION
        ref_type = ReferenceType.REGION
        ref_val = RegionBoundingBox(x_min=0.0, y_min=0.0, x_max=200.0, y_max=200.0)
    elif "prefer region" in text_lower or "place in region" in text_lower:
        c_type = ConstraintType.PREFER_REGION
        ref_type = ReferenceType.REGION
        ref_val = RegionBoundingBox(x_min=100.0, y_min=100.0, x_max=500.0, y_max=500.0)
    elif "adjacent" in text_lower or "touching" in text_lower:
        c_type = ConstraintType.FORBID_ADJACENT
        if len(digits) >= 2 and digits[1] in all_node_ids:
            ref_val = digits[1]

    strength = Strength.HARD if ("must" in text_lower or "hard" in text_lower or "strict" in text_lower) else Strength.SOFT

    # Freeze every node EXCEPT the affected nodes
    frozen_nodes = [nid for nid in all_node_ids if nid not in affected_nodes]

    return ConstraintObject(
        source_request=nl_text,
        frozen_node_ids=frozen_nodes,
        affected_node_ids=affected_nodes,
        constraint_type=c_type,
        reference=ConstraintReference(type=ref_type, value=ref_val),
        strength=strength,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# LLM-backed path
# ---------------------------------------------------------------------------

PROMPT_VERSION_V0 = "v0"  # original prompt: only the first 20 placement nodes are shown to the LLM
PROMPT_VERSION_V1 = "v1"  # grounded prompt: nodes named in the request + macros + extremes + a size/position summary
DEFAULT_PROMPT_VERSION = PROMPT_VERSION_V1

# Upper bound on how many nodes are listed explicitly in the v1 prompt. About 30 tokens per node, so this
# keeps the context block around 2k tokens whether the design has 133 nodes or 900,000.
MAX_PROMPT_NODES = 60
# Cap on node ids lifted out of the request text, so a request that pastes a long id list cannot exhaust the budget.
MAX_MENTIONED_IDS = 20

_ID_PATTERN = r"(?<![a-zA-Z0-9])(\d+)"

_REGION_CONVENTIONS = (
    "Region conventions (die-relative fractions, 0 = left/bottom, 1 = right/top): a 'corner' is a 0.25 x 0.25 box "
    "in that corner; an 'edge' (left/right/top/bottom) is a band 0.10 wide along that side; 'center' or 'middle' "
    "is the box 0.35..0.65 on both axes; a 'half' (left half, top half, ...) is 0.5 of the die. Return "
    "reference_region in ABSOLUTE die units (multiply the fractions by the die width/height)."
)


@dataclass
class ParseOutcome:
    """A parse result plus where it came from. The evaluation harness needs the provenance because LLM-path and
    heuristic-path numbers must never be mixed (sachi.md hard rules); the backend needs it to say which parser
    answered a request instead of silently substituting one for the other."""

    constraint: ConstraintObject
    path: str  # "llm" or "heuristic"
    model: Optional[str] = None
    provider: Optional[str] = None
    prompt_version: Optional[str] = None
    llm_error: Optional[str] = None  # set when an LLM call was attempted and failed
    latency_seconds: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class LLMParseError(RuntimeError):
    """The LLM was reachable (credentials resolved) but the call or its output was unusable.
    Raised instead of silently substituting the heuristic parser when allow_heuristic_fallback=False."""


def _mentioned_node_ids(nl_text: str, valid_ids: set) -> List[int]:
    seen: List[int] = []
    for m in re.findall(_ID_PATTERN, nl_text.lower()):
        nid = int(m)
        if nid in valid_ids and nid not in seen:
            seen.append(nid)
        if len(seen) >= MAX_MENTIONED_IDS:
            break
    return seen


def build_grounding_context(
    nl_text: str,
    current_placement: PlacementJSON,
    graph: Optional[CircuitGraph] = None,
    max_nodes: int = MAX_PROMPT_NODES,
) -> dict:
    """Builds the design context shown to the LLM (prompt v1).

    The v0 prompt listed `placements[:20]`. On a real chip (1e4..1e6 nodes) those 20 are an arbitrary prefix, so a
    request about node 4021 or "the macro near the top" could not be grounded. v1 instead lists, in priority order:
      1. nodes whose ids appear in the request text,
      2. every MACRO node (largest area first),
      3. extreme nodes (closest to die centre, leftmost, rightmost, topmost, bottommost),
      4. the largest remaining nodes by area,
    capped at `max_nodes`, plus a size/position summary of the whole design and the valid id range, so the model can
    tell a missing id from a real one.
    """
    entries = {p.node_id: p for p in current_placement.placements}
    all_ids = sorted(entries)
    node_by_id = {n.node_id: n for n in graph.nodes} if graph is not None else {}
    die_w = graph.die.width if graph is not None else None
    die_h = graph.die.height if graph is not None else None

    def area(nid: int) -> float:
        n = node_by_id.get(nid)
        return n.width * n.height if n is not None else 0.0

    chosen: List[int] = []

    def add(nid: int) -> None:
        if nid in entries and nid not in chosen and len(chosen) < max_nodes:
            chosen.append(nid)

    for nid in _mentioned_node_ids(nl_text, set(all_ids)):
        add(nid)
    if node_by_id:
        macros = sorted((nid for nid in all_ids if node_by_id[nid].type == NodeType.MACRO), key=lambda i: -area(i))
        for nid in macros[: max_nodes // 2]:
            add(nid)
    if all_ids:
        cx = (die_w / 2.0) if die_w else sum(e.x for e in entries.values()) / len(entries)
        cy = (die_h / 2.0) if die_h else sum(e.y for e in entries.values()) / len(entries)
        add(min(all_ids, key=lambda i: (entries[i].x - cx) ** 2 + (entries[i].y - cy) ** 2))
        add(min(all_ids, key=lambda i: entries[i].x))
        add(max(all_ids, key=lambda i: entries[i].x))
        add(min(all_ids, key=lambda i: entries[i].y))
        add(max(all_ids, key=lambda i: entries[i].y))
    if node_by_id:
        for nid in sorted(all_ids, key=lambda i: -area(i)):
            if len(chosen) >= max_nodes:
                break
            add(nid)
    if not node_by_id:  # no graph: fall back to a prefix so the prompt is never empty
        for nid in all_ids:
            add(nid)

    listed = []
    for nid in chosen:
        item = {"node_id": nid, "x": round(entries[nid].x, 3), "y": round(entries[nid].y, 3)}
        node = node_by_id.get(nid)
        if node is not None:
            item.update({"type": node.type.value, "width": round(node.width, 3), "height": round(node.height, 3)})
        listed.append(item)

    xs = [e.x for e in entries.values()]
    ys = [e.y for e in entries.values()]
    summary = {
        "num_nodes": len(all_ids),
        "valid_node_id_range": [all_ids[0], all_ids[-1]] if all_ids else None,
        "placement_x_range": [round(min(xs), 3), round(max(xs), 3)] if xs else None,
        "placement_y_range": [round(min(ys), 3), round(max(ys), 3)] if ys else None,
    }
    if node_by_id:
        summary["num_macros"] = sum(1 for n in node_by_id.values() if n.type == NodeType.MACRO)
        summary["num_std_cells"] = sum(1 for n in node_by_id.values() if n.type == NodeType.STD_CELL)
        summary["num_nets"] = graph.num_hyperedges
    return {
        "die": {"width": die_w, "height": die_h} if graph is not None else None,
        "summary": summary,
        "listed_nodes": listed,
    }


def _build_prompt_v0(nl_text: str, current_placement: PlacementJSON, graph: Optional[CircuitGraph]) -> str:
    nodes_info = [{"node_id": p.node_id, "x": p.x, "y": p.y} for p in current_placement.placements[:20]]
    die_info = {"width": graph.die.width, "height": graph.die.height} if graph is not None else None
    return (
        "You are a VLSI placement constraint parser. Translate the following user natural-language "
        "placement request into a structured JSON constraint object.\n"
        f"Available placement nodes (sample): {json.dumps(nodes_info)}\n"
        f"Die area: {json.dumps(die_info)}\n"
        f"User request: '{nl_text}'\n\n" + _OUTPUT_SPEC
    )


def _build_prompt_v1(nl_text: str, current_placement: PlacementJSON, graph: Optional[CircuitGraph]) -> str:
    ctx = build_grounding_context(nl_text, current_placement, graph)
    return (
        "You are a VLSI placement constraint parser. Translate the following user natural-language "
        "placement request into a structured JSON constraint object.\n"
        f"Design summary: {json.dumps(ctx['summary'])}\n"
        f"Die area: {json.dumps(ctx['die'])}\n"
        f"Relevant placement nodes (not the full list; the request's own node ids, macros, extreme nodes and "
        f"the largest nodes): {json.dumps(ctx['listed_nodes'])}\n"
        f"{_REGION_CONVENTIONS}\n"
        "Rules: node ids must lie inside valid_node_id_range. If the request names a node id that is outside that "
        "range, names no node you can identify, gives no direction or target, contradicts itself, or is not a "
        "placement request, return constraint_type UNCLEAR, an empty affected_node_ids list and confidence below "
        "0.6. Never guess a node. The node being moved goes in affected_node_ids; the node it is measured against "
        "is the reference and must NOT also be listed in affected_node_ids. Use HARD only for explicit obligation "
        "language (must, never, strictly, required, at all costs); otherwise SOFT.\n"
        f"User request: '{nl_text}'\n\n" + _OUTPUT_SPEC
    )


_OUTPUT_SPEC = (
    "Output JSON with these exact keys:\n"
    "- affected_node_ids: list of int node_ids specified to move\n"
    "- constraint_type: one of ['MOVE_AWAY_FROM', 'MOVE_TOWARD', 'FORBID_ADJACENT', 'FORBID_REGION', 'PREFER_REGION', 'UNCLEAR']\n"
    "- reference_type: one of ['NODE', 'REGION', 'EDGE']\n"
    "- reference_node_id: int node_id if reference_type is NODE, int net_id if reference_type is EDGE, else null\n"
    "- reference_region: {\"x_min\": float, \"y_min\": float, \"x_max\": float, \"y_max\": float} if "
    "reference_type is REGION (infer sensible die-relative bounds from the request, e.g. 'top-left "
    "corner' or 'near the edge'), else null\n"
    "- strength: 'HARD' or 'SOFT'\n"
    "- confidence: float between 0.0 and 1.0 (set < 0.6 if ambiguous or unclear)\n"
)


def _enforce_valid_references(
    constraint: ConstraintObject, all_node_ids: List[int], graph: Optional[CircuitGraph]
) -> ConstraintObject:
    """Deterministic guard on LLM output (sachi.md S1.1: an unresolvable reference must yield UNCLEAR or a
    clarification, never a guess).

    - an affected id or NODE reference that is not a node of the design -> UNCLEAR, confidence capped at 0.3
    - an EDGE reference whose net id is not in the graph (when a graph is available) -> same
    - the reference node listed as affected too -> removed from affected (it must stay frozen); if that leaves
      nothing, or the constraint moves a node relative to itself, -> UNCLEAR
    """
    valid = set(all_node_ids)
    ref = constraint.reference
    bad = any(n not in valid for n in constraint.affected_node_ids)
    if ref.type == ReferenceType.NODE and isinstance(ref.value, int) and ref.value not in valid:
        bad = True
    if ref.type == ReferenceType.EDGE and graph is not None and isinstance(ref.value, int):
        if not (0 <= ref.value < graph.num_hyperedges):
            bad = True
    if constraint.constraint_type != ConstraintType.UNCLEAR and not constraint.affected_node_ids:
        bad = True

    affected = list(constraint.affected_node_ids)
    if not bad and ref.type == ReferenceType.NODE and isinstance(ref.value, int) and ref.value in affected:
        affected = [n for n in affected if n != ref.value]
        if not affected:
            bad = True

    if bad:
        return ConstraintObject(
            constraint_id=constraint.constraint_id,
            source_request=constraint.source_request,
            frozen_node_ids=list(all_node_ids),
            affected_node_ids=[],
            constraint_type=ConstraintType.UNCLEAR,
            reference=ConstraintReference(type=ReferenceType.NODE, value=all_node_ids[0] if all_node_ids else 0),
            strength=Strength.SOFT,
            confidence=min(constraint.confidence, 0.3),
        )
    if affected != list(constraint.affected_node_ids):
        return constraint.model_copy(
            update={"affected_node_ids": affected, "frozen_node_ids": [n for n in all_node_ids if n not in affected]}
        )
    return constraint


def _llm_parse(
    nl_text: str,
    current_placement: PlacementJSON,
    graph: Optional[CircuitGraph],
    resolved,
    prompt_version: str,
) -> Tuple[ConstraintObject, dict]:
    """One LLM call. Raises on any API error or unusable output (no fallback here)."""
    if prompt_version == PROMPT_VERSION_V0:
        prompt = _build_prompt_v0(nl_text, current_placement, graph)
    elif prompt_version == PROMPT_VERSION_V1:
        prompt = _build_prompt_v1(nl_text, current_placement, graph)
    else:
        raise ValueError(f"unknown prompt_version {prompt_version!r}; expected 'v0' or 'v1'")

    start = time.perf_counter()
    response = resolved.client.chat.completions.create(
        model=resolved.model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    latency = time.perf_counter() - start
    usage = getattr(response, "usage", None)
    meta = {
        "latency_seconds": latency,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }

    raw_json = response.choices[0].message.content or "{}"
    parsed = json.loads(raw_json)

    affected = [int(n) for n in parsed.get("affected_node_ids", [])]
    all_node_ids = [p.node_id for p in current_placement.placements]
    frozen = [n for n in all_node_ids if n not in affected]

    c_type_str = str(parsed.get("constraint_type", "UNCLEAR")).upper()
    ref_type_str = str(parsed.get("reference_type", "NODE")).upper()

    ref_val: Union[int, RegionBoundingBox]
    if ref_type_str == "REGION" and parsed.get("reference_region"):
        region = parsed["reference_region"]
        ref_val = RegionBoundingBox(
            x_min=float(region["x_min"]),
            y_min=float(region["y_min"]),
            x_max=float(region["x_max"]),
            y_max=float(region["y_max"]),
        )
    else:
        ref_node_id = parsed.get("reference_node_id")
        ref_val = int(ref_node_id) if ref_node_id is not None else (affected[0] if affected else 0)

    confidence = min(1.0, max(0.0, float(parsed.get("confidence", 0.9))))

    constraint = ConstraintObject(
        source_request=nl_text,
        frozen_node_ids=frozen,
        affected_node_ids=affected,
        constraint_type=ConstraintType(c_type_str) if c_type_str in ConstraintType.__members__ else ConstraintType.UNCLEAR,
        reference=ConstraintReference(
            type=ReferenceType(ref_type_str) if ref_type_str in ReferenceType.__members__ else ReferenceType.NODE,
            value=ref_val,
        ),
        strength=Strength.HARD if str(parsed.get("strength")).upper() == "HARD" else Strength.SOFT,
        confidence=confidence,
    )
    if prompt_version == PROMPT_VERSION_V1:
        constraint = _enforce_valid_references(constraint, all_node_ids, graph)
    return constraint, meta


def parse_constraint_traced(
    nl_text: str,
    current_placement: PlacementJSON,
    graph: Optional[CircuitGraph] = None,
    api_key: Optional[str] = None,
    *,
    model: Optional[str] = None,
    prompt_version: Optional[str] = None,
    allow_heuristic_fallback: bool = True,
) -> ParseOutcome:
    """Like parse_constraint, but reports which parser answered.

    allow_heuristic_fallback=True (default, the old behaviour) substitutes the deterministic heuristic when no
    credentials exist or the LLM call fails, and says so in `path`/`llm_error`. With False, a failed LLM call
    raises LLMParseError and missing credentials raise NoLLMCredentialsError, so nothing is substituted silently.
    The evaluation harness uses False for the LLM path.
    """
    from shared.llm_client import NoLLMCredentialsError, resolve_llm_client

    version = prompt_version or os.environ.get("CONSTRAINT_PROMPT_VERSION") or DEFAULT_PROMPT_VERSION

    try:
        resolved = resolve_llm_client(api_key, model=model)
    except NoLLMCredentialsError:
        if not allow_heuristic_fallback:
            raise
        return ParseOutcome(
            constraint=_fallback_parse_heuristic(nl_text, current_placement, graph), path="heuristic"
        )

    try:
        constraint, meta = _llm_parse(nl_text, current_placement, graph, resolved, version)
    except Exception as exc:  # network error, rate limit, malformed JSON, schema error
        if not allow_heuristic_fallback:
            raise LLMParseError(f"{type(exc).__name__}: {exc}") from exc
        return ParseOutcome(
            constraint=_fallback_parse_heuristic(nl_text, current_placement, graph),
            path="heuristic",
            model=resolved.model,
            provider=resolved.provider,
            prompt_version=version,
            llm_error=f"{type(exc).__name__}: {exc}",
        )
    return ParseOutcome(
        constraint=constraint,
        path="llm",
        model=resolved.model,
        provider=resolved.provider,
        prompt_version=version,
        **meta,
    )


def parse_constraint(
    nl_text: str,
    current_placement: PlacementJSON,
    graph: Optional[CircuitGraph] = None,
    api_key: Optional[str] = None,
) -> ConstraintObject:
    """Parses a designer's natural-language critique into a structured ConstraintObject.

    Args:
        nl_text: Designer instruction string.
        current_placement: Verified current placement.
        graph: Optional CircuitGraph for net/node metadata.
        api_key: Optional OpenAI/LLM API key.

    Returns:
        Schema-valid ConstraintObject (Section 3.4).

    Kept for existing callers: it falls back to the heuristic parser on missing credentials or an LLM error. Use
    parse_constraint_traced to find out which parser answered, or to turn the fallback off.
    """
    return parse_constraint_traced(nl_text, current_placement, graph=graph, api_key=api_key).constraint
