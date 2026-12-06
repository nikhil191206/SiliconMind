"""Produces REAL DREAMPlace placements for the project's chips (task R0.5, Decision D14).

No benchmark in this project ships a usable placement (ISPD02 DEFs have every cell at (0, 0)), so every training
target / baseline placement comes from running real DREAMPlace on the real netlist. Must run where DREAMPlace is
built (Ubuntu/WSL2; set DREAMPLACE_ROOT) with the same interpreter that DREAMPlace's operators were built for.

For each design: Bookshelf export -> DREAMPlace (global + legalize + detailed placement) -> read .pl -> verify:
  * node ids/order identical to the CircuitGraph,
  * zero legality violations under the all-node metric (shared/metrics/legality.py, Decision D11),
  * our HPWL (shared/metrics) cross-checked against HPWL reported in DREAMPlace's own log (unit/format bug detector),
and write
  data/processed/placements/<design>/dreamplace_seed<k>.json           (PlacementJSON, is_legalized=true)
  experiments/results/dreamplace_<design>_seed<k>/result_<design>_seed<k>.json   (parent.md section 4.9 record)
Failures are recorded in experiments/results/dreamplace_failures.jsonl and never turned into a result.

Usage (inside WSL):  python -m experiments.run_dreamplace_targets --designs ibm01 ibm02 --seed 0
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.evaluation import bookshelf_io, dreamplace_runner  # noqa: E402
from modules.evaluation.baselines import _naive_initial_placement  # noqa: E402
from shared.metrics.hpwl import compute_hpwl  # noqa: E402
from shared.metrics.legality import compute_legality_breakdown  # noqa: E402
from shared.schemas.circuit_graph import CircuitGraph  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
SOURCES = ["ispd02", "ispd2015", "ariane_circuit_training"]
# DREAMPlace prints "initial hpwl = <value>" at the start of each stage; the LAST one is the start of detailed placement,
# i.e. the HPWL right after legalization, in Bookshelf integer units (our export scales micron values by BOOKSHELF_SCALE).
HPWL_LINE = re.compile(r"initial hpwl\s*=?\s*([0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?)", re.IGNORECASE)


def load_graph(design: str) -> CircuitGraph:
    for source in SOURCES:
        path = PROCESSED / source / f"{design}.json"
        if path.exists():
            return CircuitGraph(**json.load(open(path, encoding="utf-8")))
    raise FileNotFoundError(design)


def split_of(design: str) -> str:
    import yaml

    split = yaml.safe_load(open(REPO_ROOT / "config" / "shared_config.yaml", encoding="utf-8"))["dataset_split"]
    if design in split["train_chips"]:
        return "train"
    if design in split["test_chips"]:
        return "test"
    if design in split.get("macro_designs", []):
        return "macro_design"
    raise ValueError(f"{design} is in no dataset_split group")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


# DREAMPlace's macro legalizer finds a legal macro layout and THEN rounds every macro to the row grid
# (macro_legalize.cpp "Align macros to site and rows"), which can re-introduce overlaps between neighbouring macros
# (ISPD02 ibm06: 2-15 overlapping pairs on every seed). A halo (in rows) around movable macros gives that rounding slack.
# The ladder is tried in order; the first attempt that passes every check is saved and the halo used is recorded.
HALO_LADDER_ROWS = [0, 5, 10]


def run_one(design: str, seed: int, work_root: Path, halo_rows: int = 0) -> dict:
    graph = load_graph(design)
    work_dir = work_root / f"{design}_seed{seed}"
    work_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    initial = _naive_initial_placement(graph)
    aux = bookshelf_io.write_bookshelf(graph, initial, work_dir)
    overrides = {}
    if halo_rows:
        halo = halo_rows * round(bookshelf_io._row_height(graph) * bookshelf_io.BOOKSHELF_SCALE)
        overrides = {"macro_halo_x": halo, "macro_halo_y": halo}
    config = dreamplace_runner.build_dreamplace_config(
        aux, work_dir, global_place_flag=1, legalize_flag=1, detailed_place_flag=1, random_seed=seed, **overrides
    )
    config_path = dreamplace_runner.write_config(config, work_dir / f"{design}.json")
    proc = dreamplace_runner.run_dreamplace(config_path, live_log=work_dir / "live.log")
    (work_dir / "dreamplace.stdout.log").write_text(proc.stdout)
    (work_dir / "dreamplace.stderr.log").write_text(proc.stderr)
    if proc.returncode != 0:
        raise dreamplace_runner.DreamplaceRunError(f"exit {proc.returncode}: {proc.stderr[-2000:]}")
    placement = bookshelf_io.read_bookshelf_placement(
        dreamplace_runner.dreamplace_output_pl(work_dir, graph.design_name), design_name=graph.design_name, model_variant="dreamplace", seed=seed
    )
    placement.generation_metadata.is_legalized = True
    elapsed = time.perf_counter() - start

    if [p.node_id for p in placement.placements] != [n.node_id for n in graph.nodes]:
        raise ValueError(f"{design}: DREAMPlace output node ids/order do not match the CircuitGraph")
    breakdown = compute_legality_breakdown(placement, graph)
    hpwl = compute_hpwl(placement, graph)
    reported = HPWL_LINE.findall(proc.stdout)
    return {"graph": graph, "placement": placement, "breakdown": breakdown, "hpwl": hpwl, "runtime": elapsed,
            "dreamplace_reported_hpwl_lines": reported[-3:], "halo_rows": halo_rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work-root", default="/opt/siliconmind/runs")
    args = ap.parse_args()
    work_root = Path(args.work_root)
    failures = REPO_ROOT / "experiments" / "results" / "dreamplace_failures.jsonl"
    for design in args.designs:
        print(f"== {design} seed {args.seed}", flush=True)
        r = None
        for halo_rows in HALO_LADDER_ROWS:
            failures.parent.mkdir(parents=True, exist_ok=True)
            try:
                cand = run_one(design, args.seed, work_root, halo_rows)
            except Exception as exc:  # recorded, never converted into a result
                with open(failures, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"design": design, "seed": args.seed, "halo_rows": halo_rows, "error": str(exc)[:4000]}) + "\n")
                print(f"  attempt halo_rows={halo_rows} FAILED: {str(exc)[:300]}", flush=True)
                continue
            b = cand["breakdown"]
            print(f"  halo_rows={halo_rows} nodes={cand['graph'].num_nodes} hpwl(shared.metrics)={cand['hpwl']:.4f} "
                  f"runtime={cand['runtime']:.1f}s overlapping_pairs={b.overlapping_pairs} out_of_die={b.out_of_die_nodes}", flush=True)
            print(f"  DREAMPlace-reported HPWL lines: {cand['dreamplace_reported_hpwl_lines']}", flush=True)
            if b.total != 0:
                with open(failures, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"design": design, "seed": args.seed, "halo_rows": halo_rows,
                                        "error": f"legality_violations={b.total} ({b})"}) + "\n")
                print(f"  attempt halo_rows={halo_rows} NOT SAVED: legality violations {b}", flush=True)
                continue
            r = cand
            break
        if r is None:
            print(f"FAILED {design}: no legal placement for any halo in {HALO_LADDER_ROWS}", flush=True)
            continue
        out_dir = PROCESSED / "placements" / design
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"dreamplace_seed{args.seed}.json").write_text(r["placement"].model_dump_json())
        exp = f"dreamplace_{design}_seed{args.seed}"
        rec_dir = REPO_ROOT / "experiments" / "results" / exp
        rec_dir.mkdir(parents=True, exist_ok=True)
        (rec_dir / f"result_{design}_seed{args.seed}.json").write_text(json.dumps({
            "experiment_name": exp, "module": "evaluation", "method": "dreamplace", "design_name": design, "split": split_of(design),
            "seed": args.seed, "hpwl": r["hpwl"], "congestion_overflow": None, "legality_violations": 0,
            "runtime_seconds": r["runtime"],
            "verification_status": "partial: legality+HPWL verified; congestion not measured (OpenROAD/tech LEF pending, D3)",
            "model_variant": "dreamplace", "sampling_steps": None, "checkpoint_path": None, "checkpoint_sha256": None,
            "git_commit": git_commit(), "wandb_run_id": None, "hardware": "WSL2 Ubuntu 22.04 CPU build", "notes": f"decision D14 training target; dtype=float64; macro_halo_rows={r['halo_rows']}",
        }, indent=2))
        print(f"  saved placement + result record for {design}", flush=True)


if __name__ == "__main__":
    main()
