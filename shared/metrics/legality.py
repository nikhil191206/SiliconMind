"""Legality violation count — TECHNICAL.md Section 1.4 (amended per Decision D11).

Legality violations = number of PAIRS of placeable nodes whose bounding boxes
overlap with positive area + number of placeable nodes with any portion
outside the die. Must be zero after the legalization step (Section 4.C)
before a placement is ever shown or exported — a non-zero count is an
internal error, not a reportable result.

Why this changed (Decision D11, 2026-12): the original wording counted only
MACRO nodes. Every ISPD02 / ISPD2015 design in this project has zero MACRO
nodes (they are standard-cell-only), so the macro-only count was trivially 0
on 34 of 35 designs no matter how badly cells overlapped — "legality = 0"
meant nothing there. The headline metric now covers ALL nodes.
`compute_macro_legality_violations` keeps the original macro-only count as a
separate, explicitly named number (it is still the meaningful figure for
macro-only designs such as Ariane and is reported alongside).

Implementation: exact counting with a uniform-grid spatial hash, vectorised
in numpy and processed in bounded chunks, so 10^5 - 10^6 nodes are feasible
(the former itertools.combinations() was O(N^2)). Every intersecting pair is
counted exactly once: a pair is attributed to the grid cell that contains the
lower-left corner of the pair's intersection rectangle, which is unique.
Cost grows with the number of *candidate* pairs sharing a grid cell, so a
legalized placement is near-linear, while a deliberately heavily overlapped
placement costs more (but is still exact — no sampling, no capping).

Touching edges (zero-area overlap) are legal, matching standard placement
convention. Geometry conventions (lower-left origin, 90-degree orientations
swap width/height) come from `shared/metrics/geometry.py`.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from shared.metrics.geometry import effective_dims
from shared.schemas.circuit_graph import CircuitGraph, CircuitNode, NodeType
from shared.schemas.placement import PlacementJSON

_MAX_PAIRS_PER_CHUNK = 4_000_000  # bounds peak memory of candidate-pair generation


@dataclass(frozen=True)
class LegalityBreakdown:
    overlapping_pairs: int
    out_of_die_nodes: int
    num_nodes_checked: int

    @property
    def total(self) -> int:
        return self.overlapping_pairs + self.out_of_die_nodes


def _boxes(placement: PlacementJSON, graph: CircuitGraph, node_filter: Optional[Callable[[CircuitNode], bool]]):
    placement_by_id = {p.node_id: p for p in placement.placements}
    xs, ys, ws, hs = [], [], [], []
    for node in graph.nodes:
        if node_filter is not None and not node_filter(node):
            continue
        entry = placement_by_id.get(node.node_id)
        if entry is None:
            raise ValueError(f"placement has no entry for node_id {node.node_id} (design {graph.design_name!r})")
        w, h = effective_dims(node.width, node.height, entry.orientation)
        xs.append(entry.x)
        ys.append(entry.y)
        ws.append(w)
        hs.append(h)
    x0 = np.asarray(xs, dtype=np.float64)
    y0 = np.asarray(ys, dtype=np.float64)
    return x0, y0, x0 + np.asarray(ws, dtype=np.float64), y0 + np.asarray(hs, dtype=np.float64)


def _count_overlapping_pairs(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> int:
    n = x0.shape[0]
    if n < 2:
        return 0

    # Grid cell size: a small multiple of the typical box extent, so a legal
    # layout puts O(1) boxes per cell. Large boxes simply register in many cells.
    typical = float(np.median(np.maximum(x1 - x0, y1 - y0)))
    span = float(max(x1.max() - x0.min(), y1.max() - y0.min(), 1e-12))
    cell = max(typical * 2.0, span / 4096.0, 1e-12)
    gx0, gy0 = float(x0.min()), float(y0.min())
    tol = span * 1e-9

    def cx(v):  # grid column of an x coordinate
        return np.floor((v - gx0) / cell).astype(np.int64)

    def cy(v):
        return np.floor((v - gy0) / cell).astype(np.int64)

    c_x0, c_x1, c_y0, c_y1 = cx(x0), cx(x1), cy(y0), cy(y1)
    nx = int(c_x1.max()) + 2
    wx = c_x1 - c_x0 + 1
    wy = c_y1 - c_y0 + 1
    reps = wx * wy  # number of grid cells each box registers in

    box_ids = np.repeat(np.arange(n, dtype=np.int64), reps)
    # offset of each registration within its box's cell rectangle
    starts = np.cumsum(reps) - reps
    within = np.arange(box_ids.shape[0], dtype=np.int64) - np.repeat(starts, reps)
    wx_rep = np.repeat(wx, reps)
    cell_x = np.repeat(c_x0, reps) + within % wx_rep
    cell_y = np.repeat(c_y0, reps) + within // wx_rep
    cell_id = cell_y * nx + cell_x

    order = np.argsort(cell_id, kind="stable")
    cell_id = cell_id[order]
    box_ids = box_ids[order]
    m = cell_id.shape[0]

    # end index (exclusive) of the group each entry belongs to
    boundaries = np.flatnonzero(np.r_[True, cell_id[1:] != cell_id[:-1], True])
    group_end = np.repeat(boundaries[1:], np.diff(boundaries))
    pos = np.arange(m, dtype=np.int64)
    counts = group_end - pos - 1  # later entries in the same cell

    total = 0
    idx = 0
    while idx < m:
        # extend chunk while its candidate-pair budget allows (always take at least one entry)
        csum = np.cumsum(counts[idx:])
        take = int(np.searchsorted(csum, _MAX_PAIRS_PER_CHUNK, side="right"))
        take = max(take, 1)
        sel = slice(idx, idx + take)
        c = counts[sel]
        n_pairs = int(c.sum())
        idx += take
        if n_pairs == 0:
            continue
        left_pos = np.repeat(pos[sel], c)
        # right entry = left entry + 1 + (running offset within that entry's pair list)
        offs = np.arange(n_pairs, dtype=np.int64) - np.repeat(np.cumsum(c) - c, c)
        right_pos = left_pos + 1 + offs
        a = box_ids[left_pos]
        b = box_ids[right_pos]
        ix0 = np.maximum(x0[a], x0[b])
        iy0 = np.maximum(y0[a], y0[b])
        ix1 = np.minimum(x1[a], x1[b])
        iy1 = np.minimum(y1[a], y1[b])
        # strict: touching edges are legal. `tol` absorbs float64 noise (x + width vs the neighbour's x differ by ~1e-15 for
        # abutting cells, e.g. 20.719 + 0.01 vs 20.729) -- it is ~1e-9 of the layout span, far below any real overlap.
        hit = (ix1 - ix0 > tol) & (iy1 - iy0 > tol)
        if not hit.any():
            continue
        # count each pair once: only in the cell containing the intersection's lower-left corner
        corner_cell = cy(iy0[hit]) * nx + cx(ix0[hit])
        total += int(np.count_nonzero(corner_cell == cell_id[left_pos[hit]]))
    return total


def compute_legality_breakdown(
    placement: PlacementJSON,
    graph: CircuitGraph,
    node_filter: Optional[Callable[[CircuitNode], bool]] = None,
) -> LegalityBreakdown:
    x0, y0, x1, y1 = _boxes(placement, graph, node_filter)
    if x0.shape[0] == 0:
        return LegalityBreakdown(0, 0, 0)
    tol = max(graph.die.width, graph.die.height) * 1e-9  # float64 noise at the die edge (x + width vs die width)
    out_of_die = int(
        np.count_nonzero((x0 < -tol) | (y0 < -tol) | (x1 > graph.die.width + tol) | (y1 > graph.die.height + tol))
    )
    return LegalityBreakdown(
        overlapping_pairs=_count_overlapping_pairs(x0, y0, x1, y1),
        out_of_die_nodes=out_of_die,
        num_nodes_checked=int(x0.shape[0]),
    )


def compute_legality_violations(placement: PlacementJSON, graph: CircuitGraph) -> int:
    """The reportable legality number (all placeable nodes, Decision D11)."""
    return compute_legality_breakdown(placement, graph).total


def compute_macro_legality_violations(placement: PlacementJSON, graph: CircuitGraph) -> int:
    """The original TECHNICAL.md Section 1.4 count: MACRO nodes only. Reported
    separately; vacuous (always 0) on designs without macros."""
    return compute_legality_breakdown(placement, graph, node_filter=lambda n: n.type == NodeType.MACRO).total
