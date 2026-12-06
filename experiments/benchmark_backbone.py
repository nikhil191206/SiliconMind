"""Measures forward+backward time and peak GPU memory of the dense and sparse placement backbones at the real
chip sizes in this project (task N0.2). Inputs are random tensors of the right shapes: this is a *performance*
measurement, not a quality result. Usage:  python -m experiments.benchmark_backbone [--sizes 12752 70000 ...]
Writes experiments/results/backbone_scaling/scaling.json (a measured record, with hardware string)."""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from modules.generator.network import PlacementBackbone  # noqa: E402
from modules.generator.network_sparse import SparsePlacementBackbone  # noqa: E402
from shared.schemas.encoder_output import D_GLOBAL, D_NODE  # noqa: E402

# ibm01, ibm12, 150k probe, ibm16, ISPD2015 mid/large, mgc_superblue11_a
AMP = False
DEFAULT_SIZES = [12_752, 30_000, 71_076, 150_000, 183_484, 500_000, 925_010]


def run(model, n, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    coords = torch.rand(n, 2, device=device)
    emb = torch.randn(n, D_NODE, device=device)
    glob = torch.randn(D_GLOBAL, device=device)
    t = torch.tensor(0.5, device=device)
    model.train()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
        loss = model(coords, emb, glob, t).float().pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    return time.perf_counter() - start, torch.cuda.max_memory_allocated() / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast")
    ap.add_argument("--dense-max", type=int, default=30_000, help="largest N to try with the dense backbone")
    args = ap.parse_args()
    global AMP
    AMP = args.amp
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.92)  # force a clean OOM instead of Windows' silent shared-memory swapping
    hw = f"{torch.cuda.get_device_name(0)} {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB torch{torch.__version__} cuda{torch.version.cuda}"
    rows = []
    for name, ctor, limit in [("sparse", SparsePlacementBackbone, None), ("dense", PlacementBackbone, args.dense_max)]:
        for n in args.sizes:
            if limit is not None and n > limit:
                continue
            model = ctor().to(device)
            try:
                run(model, n, device)  # warm-up (kernel selection)
                sec, gb = run(model, n, device)
                row = {"backbone": name, "nodes": n, "amp_bf16": AMP, "fwd_bwd_seconds": round(sec, 3), "peak_gb": round(gb, 2), "status": "ok"}
            except torch.cuda.OutOfMemoryError:
                row = {"backbone": name, "nodes": n, "amp_bf16": AMP, "status": "OOM"}
            print(row, flush=True)
            rows.append(row)
            del model
            torch.cuda.empty_cache()
    out = REPO_ROOT / "experiments" / "results" / ("backbone_scaling_bf16" if AMP else "backbone_scaling")
    out.mkdir(parents=True, exist_ok=True)
    (out / "scaling.json").write_text(json.dumps({"hardware": hw, "rows": rows}, indent=2))
    print("hardware:", hw)


if __name__ == "__main__":
    main()
