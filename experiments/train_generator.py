"""Trains Person B's flow-matching generator on REAL, VERIFIED target placements (task N0.3, v2).

*** Why v1 was replaced (Decision D14, found 2026-12) ***
v1 trained on the ISPD02 DEF files' "reference placements". Those DEFs mark every standard cell
`PLACED ( 0 0 )` (ibm01: 12,506 of 12,752 components at the origin) - training on them would have taught the
model to put every cell at the origin. No benchmark in this project ships a usable placement, so all targets
now come from real DREAMPlace runs (produced by `modules/evaluation/baselines.run_dreamplace_baseline` +
`legalize_and_score`), stored as PlacementJSON at

    data/processed/placements/<design>/dreamplace_seed<k>.json

(download with `python tools/hf_sync.py download data/processed/placements`). Each file is validated on load:
`is_legalized == true`, node ids/order identical to the CircuitGraph, and zero legality violations under the
all-node metric (shared/metrics/legality.py, Decision D11). A model trained here learns to imitate DREAMPlace;
every results note must say so, and evaluation compares it AGAINST DREAMPlace.

What it does
- Designs: every design in config `dataset_split.train_chips` that has >= 1 valid placement file (or `--designs`).
  test_chips and macro_designs are refused outright (the generalization split is never touched).
- One optimizer step = one (design, placement-file) pair, shuffled per epoch with a seeded RNG, so several real
  placements per chip act as the real-placement augmentation of TECHNICAL 1.14.1.
- Backbone: `--backbone sparse` (default; windowed + inducing-point attention, modules/generator/network_sparse.py)
  or `dense`. `--amp` enables bfloat16 autocast (needed for the largest ISPD02 chips on a 6 GB GPU).
- Encoder: frozen, randomly-initialised DE-HNN (seeded), exactly as v1, until task N1.1 loads the CircuitNet
  pretrained weights and trains encoders jointly. Its weights are checkpointed with the generator.
- LR / schedule: Adam + cosine decay from config `generator_defaults.optimizer` unless `--lr` is given.
- Resumable: `--resume` restores model, optimizer, scheduler, epoch and RNG state. Free GPU sessions die.
- Writes experiments/configs/<experiment_name>.yaml (hyperparameters, designs, git commit, hardware).
- Optional `--hf-upload`: uploads each checkpoint with tools/hf_sync.py (needs HF_TOKEN / HF_REPO_ID).

Checkpoint keys (superset of v1, so backend/checkpoint_io keeps working): backbone_state_dict, encoder_state_dict,
encoder_type, train_designs, epochs_completed, epochs_target, train_loss, seed, plus backbone_type,
backbone_config, optimizer_state_dict, scheduler_state_dict, target_source.

Usage:
    python -m experiments.train_generator --epochs 200 --device cuda --amp
    python -m experiments.train_generator --resume --epochs 200 --device cuda --amp
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import shared.env  # noqa: E402,F401 -- loads .env (WANDB_API_KEY, HF_TOKEN) as a side effect
import torch  # noqa: E402
import yaml  # noqa: E402

from modules.encoders.de_hnn import DEHNNEncoder  # noqa: E402
from modules.generator.flow_matching import FlowMatchingGenerationStrategy  # noqa: E402
from modules.generator.network_sparse import build_backbone  # noqa: E402
from modules.generator.training import TrainerConfig  # noqa: E402
from shared.metrics.hpwl import compute_hpwl  # noqa: E402
from shared.metrics.legality import compute_legality_violations  # noqa: E402
from shared.schemas.circuit_graph import CircuitGraph  # noqa: E402
from shared.schemas.placement import GenerationMetadata, PlacementEntry, PlacementJSON  # noqa: E402

PROCESSED_ROOT = REPO_ROOT / "data" / "processed"
PLACEMENTS_ROOT = PROCESSED_ROOT / "placements"
RESULTS_ROOT = REPO_ROOT / "experiments" / "results"
CONFIGS_ROOT = REPO_ROOT / "experiments" / "configs"
GRAPH_SOURCES = ["ispd02", "ispd2015", "ariane_circuit_training"]

# The designs this script may train on: config dataset_split.train_chips (a run uses those that have a validated
# DREAMPlace target; held-out test_chips and macro_designs are refused in main()). Exposed for the leakage check in
# experiments/eval_generalization.py.
TRAIN_DESIGNS = list(
    yaml.safe_load(open(REPO_ROOT / "config" / "shared_config.yaml", encoding="utf-8"))["dataset_split"]["train_chips"]
)


class InvalidTargetError(ValueError):
    """A placement file is not a valid real training target. Never worked around - the run refuses."""


def load_graph(design: str) -> CircuitGraph:
    for source in GRAPH_SOURCES:
        path = PROCESSED_ROOT / source / f"{design}.json"
        if path.exists():
            return CircuitGraph(**json.load(open(path, encoding="utf-8")))
    raise FileNotFoundError(f"no cached CircuitGraph for {design!r} under data/processed/{{{','.join(GRAPH_SOURCES)}}}")


def discover_placements() -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    if PLACEMENTS_ROOT.exists():
        for design_dir in sorted(p for p in PLACEMENTS_ROOT.iterdir() if p.is_dir()):
            files = sorted(design_dir.glob("dreamplace_seed*.json"))
            if files:
                found[design_dir.name] = files
    return found


def load_valid_target(graph: CircuitGraph, path: Path) -> PlacementJSON:
    placement = PlacementJSON(**json.load(open(path, encoding="utf-8")))
    if not placement.generation_metadata.is_legalized:
        raise InvalidTargetError(f"{path}: is_legalized is false - only legalized real placements are valid targets")
    if [p.node_id for p in placement.placements] != [n.node_id for n in graph.nodes]:
        raise InvalidTargetError(f"{path}: node ids/order do not match CircuitGraph {graph.design_name!r}")
    violations = compute_legality_violations(placement, graph)
    if violations != 0:
        raise InvalidTargetError(f"{path}: {violations} legality violations (all-node metric) - not a valid target")
    return placement


def target_tensor(graph: CircuitGraph, placement: PlacementJSON) -> torch.Tensor:
    """[N, 2] die-normalised coordinates in graph node order, clipped to [0, 1] (the generator's own valid range)."""
    by_id = {p.node_id: p for p in placement.placements}
    xs = [min(max(by_id[n.node_id].x / graph.die.width, 0.0), 1.0) for n in graph.nodes]
    ys = [min(max(by_id[n.node_id].y / graph.die.height, 0.0), 1.0) for n in graph.nodes]
    return torch.tensor([xs, ys], dtype=torch.float32).T.contiguous()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=None, help="override config generator_defaults.optimizer.initial_lr")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--backbone", choices=["sparse", "dense"], default="sparse")
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast")
    ap.add_argument("--designs", nargs="*", default=None, help="restrict to these design names")
    ap.add_argument("--seed-index", type=int, default=0, help="index into config seeds.project_seeds (+extended_seeds)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--hf-upload", action="store_true")
    ap.add_argument("--checkpoint-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=10, help="0 disables the generated-vs-target HPWL probe")
    ap.add_argument("--max-nodes", type=int, default=None, help="skip designs larger than this (explicit, logged; never silent)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(REPO_ROOT / "config" / "shared_config.yaml", encoding="utf-8"))
    seeds = cfg["seeds"]["project_seeds"] + cfg["seeds"].get("extended_seeds", [])
    seed = seeds[args.seed_index]
    split = cfg["dataset_split"]
    forbidden = set(split["test_chips"]) | set(split["macro_designs"])
    allowed = [d for d in split["train_chips"] if d not in forbidden]
    trainer_cfg = TrainerConfig.from_shared_config(num_epochs=args.epochs)
    lr = args.lr if args.lr is not None else trainer_cfg.initial_lr

    available = discover_placements()
    requested = args.designs if args.designs else [d for d in allowed if d in available]
    bad = [d for d in requested if d in forbidden]
    if bad:
        raise SystemExit(f"refusing to train on held-out/macro designs: {bad}")
    missing = [d for d in requested if d not in available]
    if missing:
        raise SystemExit(f"no valid DREAMPlace placement files yet for: {missing} (data/processed/placements/<design>/dreamplace_seed*.json)")
    if not requested:
        raise SystemExit(
            "no training targets found. Targets are real DREAMPlace placements (Decision D14); none exist under "
            f"{PLACEMENTS_ROOT}. Produce them (ragini.md R0.5) or download them (tools/hf_sync.py download "
            "data/processed/placements)."
        )

    torch.manual_seed(seed)
    random.seed(seed)
    print(f"seed={seed} device={args.device} backbone={args.backbone} amp={args.amp} lr={lr}", flush=True)

    # --- load & validate every target (explicit, loud) ---
    graphs, items = {}, []  # items: (design, path)
    skipped = []
    for design in requested:
        graph = load_graph(design)
        if args.max_nodes and graph.num_nodes > args.max_nodes:
            skipped.append((design, graph.num_nodes))
            continue
        graphs[design] = graph
        for path in available[design]:
            load_valid_target(graph, path)  # validates; raises InvalidTargetError
            items.append((design, path))
    for design, n in skipped:
        print(f"EXPLICITLY SKIPPED {design} ({n} nodes > --max-nodes {args.max_nodes})", flush=True)
    train_designs = sorted(graphs)
    print(f"{len(items)} validated (design, placement) pairs over {len(train_designs)} designs: {train_designs}", flush=True)

    encoder = DEHNNEncoder()  # frozen, random-init, seeded above (N1.1 replaces this)
    encodings = {d: encoder.encode(g) for d, g in graphs.items()}  # kept on CPU (large chips do not fit on the GPU)

    device = torch.device(args.device)
    backbone = build_backbone(args.backbone).to(device)
    strategy = FlowMatchingGenerationStrategy(backbone=backbone)
    optimizer = torch.optim.Adam(backbone.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    experiment_name = f"train_generator_dehnn_flowmatching_{args.backbone}_seed{seed}"
    run_dir = RESULTS_ROOT / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"
    start_epoch = 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        backbone.load_state_dict(ck["backbone_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = ck["epochs_completed"]
        random.setstate(ck["python_rng_state"]) if "python_rng_state" in ck else None
        print(f"resumed from epoch {start_epoch}", flush=True)
    elif args.resume:
        print("--resume given but no checkpoint exists yet; starting fresh", flush=True)

    CONFIGS_ROOT.mkdir(parents=True, exist_ok=True)
    (CONFIGS_ROOT / f"{experiment_name}.yaml").write_text(
        yaml.safe_dump(
            {
                "experiment_name": experiment_name, "module": "generator", "seed": seed, "epochs": args.epochs, "lr": lr,
                "schedule": "cosine_decay", "backbone": args.backbone, "amp_bf16": args.amp, "encoder": "DE-HNN frozen random-init",
                "target_source": "dreamplace (real, legalized, verified)", "train_designs": train_designs,
                "num_pairs": len(items), "skipped_designs": [d for d, _ in skipped], "git_commit": git_commit(),
                "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
            },
            sort_keys=False,
        )
    )

    run = None
    if not args.no_wandb:
        import wandb

        run = wandb.init(project=cfg["wandb"]["project"], name=experiment_name, tags=["generator", "flow-matching", args.backbone],
                         config={"seed": seed, "lr": lr, "epochs": args.epochs, "designs": train_designs}, resume="allow")

    def save(epoch_done: int, avg_loss: float) -> None:
        torch.save(
            {
                "backbone_state_dict": backbone.state_dict(), "encoder_state_dict": encoder.model.state_dict(),
                "encoder_type": "DEHNNEncoder", "train_designs": train_designs, "epochs_completed": epoch_done,
                "epochs_target": args.epochs, "train_loss": avg_loss, "seed": seed, "backbone_type": args.backbone,
                "backbone_config": {}, "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "python_rng_state": random.getstate(),
                "target_source": "dreamplace",
            },
            ckpt_path,
        )
        print(f"  saved checkpoint at epoch {epoch_done}/{args.epochs} -> {ckpt_path}", flush=True)
        if args.hf_upload:
            subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "hf_sync.py"), "upload", str(ckpt_path.relative_to(REPO_ROOT))], check=True)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        backbone.train()
        rng = random.Random(seed * 100003 + epoch)  # deterministic per epoch, independent of resume
        order = items[:]
        rng.shuffle(order)
        total = 0.0
        for design, path in order:
            graph = graphs[design]
            target = target_tensor(graph, PlacementJSON(**json.load(open(path, encoding="utf-8")))).to(device)
            enc = encodings[design]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
                loss = strategy.training_loss(enc.node_embeddings.to(device), enc.global_embedding.to(device), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        avg = total / len(order)
        print(f"epoch {epoch}: avg_loss={avg:.6f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time() - t0:.0f}s", flush=True)
        log = {"epoch": epoch, "train_loss": avg, "lr": scheduler.get_last_lr()[0]}

        if args.eval_every and (epoch + 1) % args.eval_every == 0:
            probe = train_designs[0]
            g, enc = graphs[probe], encodings[probe]
            gen = torch.Generator(device=device).manual_seed(0)
            z = strategy.sample(enc.node_embeddings.to(device), enc.global_embedding.to(device), g.num_nodes, num_steps=20, generator=gen)
            gen_pl = PlacementJSON(
                design_name=g.design_name,
                placements=[PlacementEntry(node_id=n.node_id, x=float(z[i, 0].clamp(0, 1)) * g.die.width,
                                           y=float(z[i, 1].clamp(0, 1)) * g.die.height, orientation="N") for i, n in enumerate(g.nodes)],
                generation_metadata=GenerationMetadata(model_variant="probe", seed=0, is_legalized=False),
            )
            ref = load_valid_target(g, available[probe][0])
            log.update({f"probe/{probe}_hpwl_generated": compute_hpwl(gen_pl, g), f"probe/{probe}_hpwl_dreamplace": compute_hpwl(ref, g)})
            print("  probe:", {k: round(v, 3) for k, v in log.items() if k.startswith("probe")}, flush=True)
        if run is not None:
            run.log(log)
        if args.checkpoint_every and ((epoch + 1) % args.checkpoint_every == 0 or epoch + 1 == args.epochs):
            save(epoch + 1, avg)

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
