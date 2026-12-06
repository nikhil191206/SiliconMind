"""Upload/download large project artifacts to/from the team's Hugging Face *dataset* repo (Decision D5).

Large files (checkpoints, placements, raw benchmark archives) are never committed to git. They live in one
Hugging Face dataset repo, with the same relative paths they have in this repository, e.g.
    experiments/results/train_generator_dehnn_flowmatching_seed0/checkpoint.pt
    data/processed/placements/ibm01/dreamplace_seed0.json

Setup (each person, once):
    pip install huggingface_hub
    put  HF_TOKEN=hf_xxx            in your local .env   (write access; never commit)
    put  HF_REPO_ID=<org>/<name>    in your local .env   (the shared dataset repo id, agreed in chat)

Usage (from repo root):
    python tools/hf_sync.py upload   <relative_path> [<relative_path> ...]   # file or directory
    python tools/hf_sync.py download <relative_path> [<relative_path> ...]   # file or directory prefix
    python tools/hf_sync.py list     [<prefix>]
Every upload prints the sha256 of each file so it can be recorded in result records (checkpoint_sha256).
"""

import hashlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import shared.env  # noqa: E402,F401  (loads .env)


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # explicit, no silent fallback
        raise SystemExit("huggingface_hub is not installed: pip install huggingface_hub") from exc
    token, repo_id = os.environ.get("HF_TOKEN"), os.environ.get("HF_REPO_ID")
    if not token or not repo_id:
        raise SystemExit("HF_TOKEN and HF_REPO_ID must be set in .env (see this file's docstring)")
    return HfApi(token=token), repo_id


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload(paths):
    api, repo_id = _api()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    for rel in paths:
        local = REPO_ROOT / rel
        if not local.exists():
            raise SystemExit(f"not found: {local}")
        if local.is_dir():
            api.upload_folder(folder_path=str(local), path_in_repo=Path(rel).as_posix(), repo_id=repo_id, repo_type="dataset")
            print(f"uploaded directory {rel}")
        else:
            api.upload_file(path_or_fileobj=str(local), path_in_repo=Path(rel).as_posix(), repo_id=repo_id, repo_type="dataset")
            print(f"uploaded {rel}  sha256={_sha256(local)}")


def download(paths):
    api, repo_id = _api()
    from huggingface_hub import snapshot_download

    for rel in paths:
        prefix = Path(rel).as_posix().rstrip("/")
        snapshot_download(
            repo_id=repo_id, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=str(REPO_ROOT),
            allow_patterns=[prefix, prefix + "/*", prefix + "/**"],
        )
        print(f"downloaded {rel}")


def list_files(prefix=""):
    api, repo_id = _api()
    for name in api.list_repo_files(repo_id, repo_type="dataset"):
        if name.startswith(prefix):
            print(name)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"upload", "download", "list"}:
        raise SystemExit(__doc__)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "upload" and args:
        upload(args)
    elif cmd == "download" and args:
        download(args)
    elif cmd == "list":
        list_files(args[0] if args else "")
    else:
        raise SystemExit(__doc__)
