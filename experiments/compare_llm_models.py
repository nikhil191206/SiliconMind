"""S1.6 - compare candidate LLMs for the constraint parser on the DEV set.

What this does and does not do
  * It runs the same dev examples, the same prompt version and the same scoring code (experiments/eval_constraint_parser)
    against each model you name, and prints one comparison table: accuracy, clarification precision and recall, latency,
    token use and, if you supply prices, cost.
  * It never touches the frozen test set. There is no --split flag: the split is fixed to dev in the code.
  * It never picks a winner. The table is evidence; the choice is a human decision recorded in
    modules/llm_interaction/NOTES.md (section "Model selection record").
  * Model ids come from the provider's live model list (the OpenAI-compatible `GET /v1/models`, which Groq and OpenAI
    both serve). An id that the provider does not list is refused up front, so a typo or a retired model does not
    become a row of errors. Nothing here hardcodes which models exist.
  * Prices are not built in, because they change. Pass them with --price MODEL=INPUT,OUTPUT in USD per 1M tokens, copied
    from the provider's pricing page on the day you run it. Without a price the cost column says "n/a".

The model the backend and the other scripts use is chosen by the LLM_MODEL environment variable (see
shared/llm_client.py: explicit argument, then LLM_MODEL, then the provider default). After choosing, set LLM_MODEL in
your .env; no code change is needed.

Usage:
    python -m experiments.compare_llm_models --list-models
    python -m experiments.compare_llm_models --models openai/gpt-oss-120b llama-3.3-70b-versatile \
        --price openai/gpt-oss-120b=0.15,0.60 --repeats 3
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from experiments.eval_constraint_parser import (
    REPO_ROOT,
    ContextProvider,
    evaluate,
    git_commit,
    load_labeled,
    sha256_file,
)

SPLIT = "dev"  # fixed on purpose; see the module docstring
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "results" / "llm_constraint_dev"
HEADLINE_METRICS = (
    ("fully_correct_rate", "fully correct"),
    ("type_micro_f1", "type acc."),
    ("affected_exact_match", "affected exact"),
    ("reference_exact_match", "reference exact"),
    ("clarification_precision", "clarif. precision"),
    ("clarification_recall", "clarif. recall"),
)


class UnknownModelError(ValueError):
    pass


def list_provider_models(api_key: Optional[str] = None) -> Tuple[str, List[str]]:
    """(provider, sorted model ids) from the provider's live /v1/models endpoint."""
    import shared.env  # noqa: F401  (loads .env)
    from shared.llm_client import resolve_llm_client

    resolved = resolve_llm_client(api_key)
    ids = sorted(m.id for m in resolved.client.models.list().data)
    return resolved.provider, ids


def parse_prices(values: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    """['model=0.15,0.60'] -> {'model': (0.15, 0.60)}. Splits on the LAST '=' so model ids may contain '='."""
    prices: Dict[str, Tuple[float, float]] = {}
    for v in values:
        if "=" not in v:
            raise argparse.ArgumentTypeError(f"--price expects MODEL=INPUT,OUTPUT, got {v!r}")
        model, _, rest = v.rpartition("=")
        parts = rest.split(",")
        try:
            if len(parts) != 2:
                raise ValueError
            inp, out = float(parts[0]), float(parts[1])
        except ValueError:
            raise argparse.ArgumentTypeError(f"--price expects MODEL=INPUT,OUTPUT with two numbers, got {v!r}") from None
        if inp < 0 or out < 0:
            raise argparse.ArgumentTypeError(f"--price values must be >= 0, got {v!r}")
        prices[model] = (inp, out)
    return prices


def check_models_exist(models: Sequence[str], live_ids: Sequence[str]) -> None:
    missing = [m for m in models if m not in set(live_ids)]
    if missing:
        raise UnknownModelError(
            f"not in the provider's live model list: {missing}. Run with --list-models to see what it offers."
        )


def cost_usd(prompt_tokens: Optional[int], completion_tokens: Optional[int], price: Optional[Tuple[float, float]]) -> Optional[float]:
    if price is None or prompt_tokens is None or completion_tokens is None:
        return None
    return prompt_tokens * price[0] / 1e6 + completion_tokens * price[1] / 1e6


def summarize_model(model: str, result: dict, n_calls: int, price: Optional[Tuple[float, float]]) -> dict:
    metrics = result.get("metrics", {})
    row = {"model": model, "provider": result.get("provider"), "n_scored_examples": result.get("n_scored_examples"),
           "n_errors": result.get("n_errors"), "latency_seconds_mean": result.get("latency_seconds_mean"),
           "prompt_tokens_total": result.get("prompt_tokens_total"),
           "completion_tokens_total": result.get("completion_tokens_total"), "price_per_1m_tokens": price}
    for key, _ in HEADLINE_METRICS:
        m = metrics.get(key) or {}
        row[key] = m.get("mean")
        row[f"{key}_ci95"] = m.get("ci95")
    total = cost_usd(row["prompt_tokens_total"], row["completion_tokens_total"], price)
    row["cost_usd_total"] = total
    row["cost_usd_per_100_requests"] = total / n_calls * 100 if total is not None and n_calls else None
    return row


def run_comparison(
    models: Sequence[str],
    rows: Sequence[dict],
    provider: ContextProvider,
    prices: Dict[str, Tuple[float, float]],
    repeats: int,
    prompt_version: str,
    n_boot: int,
    seed: int,
    retries: int,
    backoff_seconds: float,
    sleep_seconds: float,
    evaluate_fn: Callable = evaluate,
) -> List[dict]:
    """One summary row per model, in the order given. A model whose calls keep failing becomes a row with `error`;
    the others still run."""
    out = []
    for model in models:
        try:
            result, _ = evaluate_fn(rows, provider, "llm", repeats, prompt_version, model, n_boot, seed, retries,
                                    backoff_seconds, sleep_seconds, False)
        except RuntimeError as exc:
            out.append({"model": model, "error": str(exc)})
            continue
        out.append(summarize_model(model, result, len(rows) * repeats, prices.get(model)))
    return out


def _f(v: Optional[float], digits: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def format_markdown(rows: Sequence[dict], meta: dict) -> str:
    head = ["model"] + [label for _, label in HEADLINE_METRICS] + ["latency s", "$ / 100 requests"]
    lines = [
        "# LLM model comparison on the dev set",
        "",
        f"Dev set sha256 `{meta['dataset_sha256'][:16]}`, {meta['n_examples']} examples, {meta['repeats']} repeat(s), "
        f"prompt {meta['prompt_version']}, git {meta['git_commit'] or 'unknown'}. Provider {meta['provider']}.",
        "Accuracy cells are the mean over repeats with a 95% bootstrap interval over examples in brackets. "
        "This table does not choose a model.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] * len(head)) + "|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['model']} | " + " | ".join(["failed"] + [""] * (len(head) - 2)) + " |")
            continue
        cells = [r["model"]]
        for key, _ in HEADLINE_METRICS:
            ci = r.get(f"{key}_ci95")
            cells.append(f"{_f(r[key])} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else _f(r[key]))
        cells += [_f(r["latency_seconds_mean"], 2), _f(r["cost_usd_per_100_requests"], 4)]
        lines.append("| " + " | ".join(cells) + " |")
    failed = [r for r in rows if "error" in r]
    if failed:
        lines += ["", "Failed models:"] + [f"- {r['model']}: {r['error']}" for r in failed]
    lines += ["", "Cost is only shown for models given a --price. Latency is the mean wall time of one parse call, "
              "including retries' waiting, from this machine's network."]
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list-models", action="store_true", help="print the provider's live model ids and exit")
    ap.add_argument("--models", nargs="+", help="model ids to compare (must appear in the live list)")
    ap.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT",
                    help="USD per 1M input,output tokens; repeatable; no defaults on purpose")
    ap.add_argument("--prompt-version", choices=["v0", "v1"], default="v1")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--backoff-seconds", type=float, default=2.0)
    ap.add_argument("--sleep-seconds", type=float, default=0.0, help="pause between calls, for rate limits")
    ap.add_argument("--skip-live-check", action="store_true", help="do not validate ids against the live list")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--labeled-dir", default=str(REPO_ROOT / "data" / "labeled"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    return ap


def main(argv: Optional[Sequence[str]] = None, list_models_fn: Callable = list_provider_models,
         evaluate_fn: Callable = evaluate) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list_models:
        provider_name, ids = list_models_fn()
        print(f"{provider_name}: {len(ids)} models\n" + "\n".join(ids))
        return 0
    if not args.models:
        print("pass --models, or --list-models to see what the provider offers", file=sys.stderr)
        return 2

    prices = parse_prices(args.price)
    priced_not_compared = sorted(set(prices) - set(args.models))
    if priced_not_compared:
        print(f"--price given for models not being compared: {priced_not_compared}", file=sys.stderr)
        return 2

    provider_name = None
    if not args.skip_live_check:
        provider_name, live = list_models_fn()
        check_models_exist(args.models, live)

    labeled = Path(args.labeled_dir) / f"constraint_pairs_{SPLIT}.jsonl"
    rows = load_labeled(labeled)
    if args.max_examples:
        rows = rows[: args.max_examples]

    results = run_comparison(
        args.models, rows, ContextProvider(), prices, args.repeats, args.prompt_version, args.bootstrap, args.seed,
        args.retries, args.backoff_seconds, args.sleep_seconds, evaluate_fn,
    )
    meta = {"split": SPLIT, "dataset_sha256": sha256_file(labeled), "n_examples": len(rows), "repeats": args.repeats,
            "prompt_version": args.prompt_version, "git_commit": git_commit(),
            "provider": provider_name or next((r.get("provider") for r in results if r.get("provider")), "unknown"),
            "note": "evidence only; the model choice is recorded by a person in modules/llm_interaction/NOTES.md"}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_comparison.json").write_text(json.dumps({"meta": meta, "models": results}, indent=2), encoding="utf-8")
    markdown = format_markdown(results, meta)
    (out_dir / "model_comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"wrote {out_dir / 'model_comparison.md'} and model_comparison.json")
    return 0 if all("error" not in r for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
