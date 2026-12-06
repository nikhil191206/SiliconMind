"""Tests for experiments/compare_llm_models.py. The evaluate function and the provider's model list are fakes; the
numbers they return are fixtures that exercise formatting and bookkeeping, not model results."""

import argparse
import json

import pytest

from experiments import compare_llm_models as cmp


def fake_result(rate, prompt_tokens=100_000, completion_tokens=20_000, provider="groq"):
    def m(v):
        return {"mean": v, "std": 0.01, "ci95": [v - 0.05, v + 0.05]}

    return {
        "provider": provider, "n_scored_examples": 40, "n_errors": 0, "latency_seconds_mean": 1.5,
        "prompt_tokens_total": prompt_tokens, "completion_tokens_total": completion_tokens,
        "metrics": {"fully_correct_rate": m(rate), "type_micro_f1": m(rate + 0.1), "affected_exact_match": m(rate),
                    "reference_exact_match": m(rate), "clarification_precision": m(0.9), "clarification_recall": m(0.8)},
    }, []


def test_prices_parse_and_reject_bad_input():
    assert cmp.parse_prices(["a/b=0.15,0.6", "c=1,2"]) == {"a/b": (0.15, 0.6), "c": (1.0, 2.0)}
    for bad in ("nomodel", "m=1", "m=1,2,3", "m=x,y", "m=-1,2"):
        with pytest.raises(argparse.ArgumentTypeError):
            cmp.parse_prices([bad])


def test_unknown_model_ids_are_refused_before_any_call():
    cmp.check_models_exist(["a"], ["a", "b"])
    with pytest.raises(cmp.UnknownModelError, match="typo-model"):
        cmp.check_models_exist(["a", "typo-model"], ["a", "b"])


def test_cost_needs_both_a_price_and_token_counts():
    assert cmp.cost_usd(1_000_000, 500_000, (2.0, 4.0)) == pytest.approx(4.0)
    assert cmp.cost_usd(1_000_000, 500_000, None) is None
    assert cmp.cost_usd(None, 5, (1.0, 1.0)) is None


def test_failed_model_becomes_a_row_and_the_others_still_run():
    def evaluate_fn(rows, provider, path, repeats, prompt_version, model, *rest):
        assert path == "llm"
        if model == "bad":
            raise RuntimeError("3 call(s) failed after retries")
        return fake_result(0.6)

    rows = cmp.run_comparison(["good", "bad", "good2"], [{}] * 4, None, {"good": (1.0, 2.0)}, 2, "v1", 0, 0, 1, 0, 0, evaluate_fn)
    assert [r["model"] for r in rows] == ["good", "bad", "good2"]
    assert "error" in rows[1] and rows[0]["fully_correct_rate"] == pytest.approx(0.6)
    assert rows[0]["cost_usd_total"] == pytest.approx(0.1 + 0.04) and rows[0]["cost_usd_per_100_requests"] == pytest.approx(0.14 / 8 * 100)
    assert rows[2]["cost_usd_total"] is None  # no price given, none invented


def test_there_is_no_way_to_ask_for_the_test_split():
    with pytest.raises(SystemExit):
        cmp.build_arg_parser().parse_args(["--models", "a", "--split", "test"])
    assert cmp.SPLIT == "dev"


def run_main(tmp_path, monkeypatch, argv, live=("m1", "m2"), evaluate_fn=None):
    monkeypatch.setattr(cmp, "ContextProvider", lambda *a, **k: None)
    return cmp.main(argv + ["--out-dir", str(tmp_path)], list_models_fn=lambda: ("groq", list(live)),
                    evaluate_fn=evaluate_fn or (lambda *a, **k: fake_result(0.5 if a[5] == "m1" else 0.7)))


def test_list_models_prints_the_live_ids_and_exits(tmp_path, monkeypatch, capsys):
    assert run_main(tmp_path, monkeypatch, ["--list-models"]) == 0
    out = capsys.readouterr().out
    assert "groq: 2 models" in out and "m1" in out and "m2" in out


def test_main_writes_json_and_markdown_and_names_no_winner(tmp_path, monkeypatch, capsys):
    rc = run_main(tmp_path, monkeypatch, ["--models", "m1", "m2", "--price", "m1=1,2", "--repeats", "2", "--max-examples", "5"])
    assert rc == 0
    data = json.loads((tmp_path / "model_comparison.json").read_text())
    assert [m["model"] for m in data["models"]] == ["m1", "m2"]
    assert data["meta"]["split"] == "dev" and len(data["meta"]["dataset_sha256"]) == 64 and data["meta"]["n_examples"] == 5
    md = (tmp_path / "model_comparison.md").read_text()
    assert "| m1 |" in md and "| m2 |" in md and "This table does not choose a model." in md
    for word in ("winner", "recommended", "best"):
        assert word not in md.lower()
    assert "n/a" in md  # m2 has no price, so no cost


def test_main_refuses_a_model_the_provider_does_not_list(tmp_path, monkeypatch):
    with pytest.raises(cmp.UnknownModelError):
        run_main(tmp_path, monkeypatch, ["--models", "m1", "m9"])
    assert not (tmp_path / "model_comparison.json").exists()


def test_skip_live_check_allows_an_unlisted_id(tmp_path, monkeypatch):
    rc = run_main(tmp_path, monkeypatch, ["--models", "m9", "--skip-live-check", "--max-examples", "3"],
                  evaluate_fn=lambda *a, **k: fake_result(0.4))
    assert rc == 0


def test_price_for_a_model_not_being_compared_is_an_error(tmp_path, monkeypatch, capsys):
    assert run_main(tmp_path, monkeypatch, ["--models", "m1", "--price", "m2=1,2"]) == 2
    assert "not being compared" in capsys.readouterr().err


def test_exit_code_is_nonzero_when_a_model_failed(tmp_path, monkeypatch):
    def evaluate_fn(*a, **k):
        raise RuntimeError("rate limited")

    assert run_main(tmp_path, monkeypatch, ["--models", "m1", "--max-examples", "3"], evaluate_fn=evaluate_fn) == 1
    assert "failed" in (tmp_path / "model_comparison.md").read_text()
