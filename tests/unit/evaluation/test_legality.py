"""Hand-computed legality fixtures — TECHNICAL.md Section 1.4 (amended, Decision D11):
number of node pairs with overlapping bounding boxes + number of nodes with any
portion outside the die boundary, over ALL placeable nodes (macros and standard
cells). The original macro-only count remains available as
`compute_macro_legality_violations`.
"""

import itertools
import json
import random
import time
from pathlib import Path

import pytest

from shared.metrics.legality import (
    compute_legality_breakdown,
    compute_legality_violations,
    compute_macro_legality_violations,
)
from shared.schemas.circuit_graph import CircuitGraph, CircuitHyperedge, CircuitNode, Die, NodeType
from shared.schemas.placement import GenerationMetadata, Orientation, PlacementEntry, PlacementJSON


def _placement(entries: list[PlacementEntry]) -> PlacementJSON:
    return PlacementJSON(
        design_name="legality_toy",
        placements=entries,
        generation_metadata=GenerationMetadata(model_variant="toy", seed=0, is_legalized=False),
    )


def test_overlapping_macro_pair_and_overlapping_std_cell_pair_are_both_counted():
    graph = CircuitGraph(
        design_name="legality_toy",
        nodes=[
            CircuitNode(node_id=0, type=NodeType.MACRO, width=2.0, height=2.0, pin_count=1),
            CircuitNode(node_id=1, type=NodeType.MACRO, width=2.0, height=2.0, pin_count=1),
            CircuitNode(node_id=2, type=NodeType.STD_CELL, width=1.0, height=1.0, pin_count=1),
            CircuitNode(node_id=3, type=NodeType.STD_CELL, width=1.0, height=1.0, pin_count=1),
        ],
        hyperedges=[],
        die=Die(width=100.0, height=100.0),
    )
    placement = _placement(
        [
            PlacementEntry(node_id=0, x=0.0, y=0.0, orientation=Orientation.N),
            PlacementEntry(node_id=1, x=1.0, y=1.0, orientation=Orientation.N),  # overlaps node 0
            PlacementEntry(node_id=2, x=5.0, y=5.0, orientation=Orientation.N),
            PlacementEntry(node_id=3, x=5.0, y=5.0, orientation=Orientation.N),  # exactly overlaps node 2 (std cell)
        ]
    )
    assert compute_legality_violations(placement, graph) == 2  # D11: std-cell overlap now counts
    assert compute_macro_legality_violations(placement, graph) == 1  # original macro-only figure
    assert compute_legality_breakdown(placement, graph).overlapping_pairs == 2


def test_abutting_macros_are_legal():
    graph = CircuitGraph(
        design_name="legality_toy",
        nodes=[
            CircuitNode(node_id=0, type=NodeType.MACRO, width=2.0, height=2.0, pin_count=1),
            CircuitNode(node_id=1, type=NodeType.MACRO, width=2.0, height=2.0, pin_count=1),
        ],
        hyperedges=[],
        die=Die(width=100.0, height=100.0),
    )
    placement = _placement(
        [
            PlacementEntry(node_id=0, x=0.0, y=0.0, orientation=Orientation.N),
            PlacementEntry(node_id=1, x=2.0, y=0.0, orientation=Orientation.N),  # shares edge x=2, zero-area overlap
        ]
    )
    assert compute_legality_violations(placement, graph) == 0


def test_abutting_cells_with_float_noise_are_legal():
    # Real DREAMPlace output (ibm01): 20.719 + 0.01 vs a neighbour at 20.729 differs by ~3.6e-15, which must not count.
    graph = CircuitGraph(
        design_name="legality_toy",
        nodes=[
            CircuitNode(node_id=0, type=NodeType.STD_CELL, width=0.01, height=0.16, pin_count=1),
            CircuitNode(node_id=1, type=NodeType.STD_CELL, width=0.84, height=0.16, pin_count=1),
        ],
        hyperedges=[],
        die=Die(width=23.61, height=23.7),
    )
    placement = _placement(
        [
            PlacementEntry(node_id=0, x=20.719, y=16.16, orientation=Orientation.N),
            PlacementEntry(node_id=1, x=20.729, y=16.16, orientation=Orientation.N),
        ]
    )
    assert compute_legality_violations(placement, graph) == 0
    placement.placements[1].x = 20.725  # a genuine 0.004 overlap is still caught
    assert compute_legality_violations(placement, graph) == 1


def test_macro_outside_die_boundary_counted():
    graph = CircuitGraph(
        design_name="legality_toy",
        nodes=[CircuitNode(node_id=0, type=NodeType.MACRO, width=2.0, height=2.0, pin_count=1)],
        hyperedges=[],
        die=Die(width=10.0, height=10.0),
    )
    placement = _placement([PlacementEntry(node_id=0, x=9.0, y=0.0, orientation=Orientation.N)])  # x_max=11 > 10
    assert compute_legality_violations(placement, graph) == 1


def test_boundary_check_uses_orientation_aware_bounding_box():
    # 8x3 macro in a 10x5 die: legal upright (8<=10, 3<=5), illegal rotated
    # 90 degrees (eff. 3x8, since 8 > die.height=5) — proves the boundary
    # check applies effective_dims, not the raw authored width/height.
    graph = CircuitGraph(
        design_name="legality_toy",
        nodes=[CircuitNode(node_id=0, type=NodeType.MACRO, width=8.0, height=3.0, pin_count=1)],
        hyperedges=[],
        die=Die(width=10.0, height=5.0),
    )
    upright = _placement([PlacementEntry(node_id=0, x=0.0, y=0.0, orientation=Orientation.N)])
    rotated = _placement([PlacementEntry(node_id=0, x=0.0, y=0.0, orientation=Orientation.E)])

    assert compute_legality_violations(upright, graph) == 0
    assert compute_legality_violations(rotated, graph) == 1


def _random_case(n: int, seed: int, die: float = 60.0):
    rng = random.Random(seed)
    nodes, entries = [], []
    for i in range(n):
        w, h = rng.choice([1.0, 2.0, 3.0]), rng.choice([1.0, 2.0])
        nodes.append(CircuitNode(node_id=i, type=NodeType.STD_CELL if i % 5 else NodeType.MACRO, width=w, height=h, pin_count=1))
        entries.append(
            PlacementEntry(
                node_id=i,
                x=rng.uniform(-3.0, die + 1.0),  # some fall outside the die
                y=rng.uniform(-3.0, die + 1.0),
                orientation=rng.choice(list(Orientation)),
            )
        )
    graph = CircuitGraph(design_name="legality_rand", nodes=nodes, hyperedges=[], die=Die(width=die, height=die))
    return graph, _placement(entries)


def _brute_force(placement, graph):
    from shared.metrics.geometry import node_bbox

    node_by_id = {n.node_id: n for n in graph.nodes}
    boxes = []
    for p in placement.placements:
        n = node_by_id[p.node_id]
        boxes.append(node_bbox(p.x, p.y, n.width, n.height, p.orientation))
    out = sum(1 for b in boxes if b[0] < 0 or b[1] < 0 or b[2] > graph.die.width or b[3] > graph.die.height)
    pairs = sum(
        1
        for a, b in itertools.combinations(boxes, 2)
        if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    )
    return pairs + out


@pytest.mark.parametrize("n,seed", [(2, 0), (40, 1), (300, 2), (800, 3)])
def test_grid_counter_matches_brute_force_exactly(n, seed):
    graph, placement = _random_case(n, seed)
    assert compute_legality_violations(placement, graph) == _brute_force(placement, graph)


def test_dense_overlap_still_exact_and_counted_once_per_pair():
    # 30 identical boxes stacked exactly on top of each other: C(30,2) = 435 pairs, each counted once
    nodes = [CircuitNode(node_id=i, type=NodeType.STD_CELL, width=2.0, height=2.0, pin_count=1) for i in range(30)]
    graph = CircuitGraph(design_name="stack", nodes=nodes, hyperedges=[], die=Die(width=10.0, height=10.0))
    placement = _placement([PlacementEntry(node_id=i, x=1.0, y=1.0, orientation=Orientation.N) for i in range(30)])
    assert compute_legality_violations(placement, graph) == 435


def test_large_legal_placement_is_fast_and_zero():
    # 200k unit cells on a perfect lattice: legal, must complete in seconds (the old combinations() approach could not)
    side = 450
    n = side * side
    nodes = [CircuitNode(node_id=i, type=NodeType.STD_CELL, width=1.0, height=1.0, pin_count=1) for i in range(n)]
    graph = CircuitGraph(design_name="lattice", nodes=nodes, hyperedges=[], die=Die(width=float(side), height=float(side)))
    placement = _placement(
        [PlacementEntry(node_id=i, x=float(i % side), y=float(i // side), orientation=Orientation.N) for i in range(n)]
    )
    start = time.perf_counter()
    assert compute_legality_violations(placement, graph) == 0
    assert time.perf_counter() - start < 30.0


_IBM01 = Path(__file__).resolve().parents[3] / "data" / "processed" / "ispd02" / "ibm01.json"


@pytest.mark.skipif(not _IBM01.exists(), reason="real cached ibm01 not present in this checkout (data/processed is gitignored)")
def test_real_ibm01_all_cells_at_origin_is_flagged_by_the_all_node_metric_but_not_the_macro_only_one():
    graph = CircuitGraph(**json.load(open(_IBM01, encoding="utf-8")))
    at_origin = _placement(
        [PlacementEntry(node_id=n.node_id, x=0.0, y=0.0, orientation=Orientation.N) for n in graph.nodes]
    )
    assert compute_macro_legality_violations(at_origin, graph) == 0  # vacuous: ibm01 has no macros (the D11 problem)
    assert compute_legality_violations(at_origin, graph) > 0  # the all-node metric catches it
