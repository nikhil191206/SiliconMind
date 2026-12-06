# Person D — LLM Interaction: Notes

Status: `parse_constraint` (LLM-backed with a deterministic offline/no-API-key
heuristic fallback) and `generate_diff_report`/`format_diff_summary` are
implemented and unit-tested (`tests/unit/llm_interaction/`).

## Bug found and fixed during A/B/C/D integration (2026-09-18)

**The heuristic fallback parser's digit-extraction regex, `\b(\d+)\b`, could
not match a digit following an underscore** (`_` counts as a word character
in Python's `re`, so there is no `\b` boundary between `node_` and `0`).
Every example in this file's own docstring — `"Move SRAM_0 away from..."`,
`"Move MACRO_0 closer to MACRO_1"` — uses exactly that underscore-joined
form. In practice this meant `"Move node_0 away from node_1"` extracted zero
digits, silently fell back to "first placed node" for both the moved node
*and* its own reference, and produced a self-referential
`MOVE_AWAY_FROM(node, itself)` constraint at high confidence (0.85) —
never flagged as unclear, and instrumental in producing a NaN placement
once it reached `PlacementGenerator.generate()` (see
`modules/generator/NOTES.md` §5 for the other half of that bug).

**Fix:** digit extraction now matches any run of digits **not immediately
preceded by a letter or digit** (`(?<![a-zA-Z0-9])(\d+)`), so `_`, `#`,
whitespace, and start-of-string all count as valid separators —
`"node_0"`, `"SRAM_0"`, `"macro#1"`, and a bare `"10"` (as in the region
phrasing `"region 10 10 50 50"`) all extract correctly.

**A second, related bug in the same function:** every digit that matched a
valid node id was added to `affected_node_ids` — including a second node
mentioned purely as the *reference point* (e.g. the `node_1` in "away from
node_1"). That reference node should stay frozen like everything else it
isn't the one being moved. Fixed: only the first valid node id becomes
`affected_node_ids`; a second one is used only as `ref_val`, as the
`digits[1]`-based reference logic below it already intended.

Neither bug affected the LLM-backed path (used whenever an API key is
configured) — only the deterministic fallback used in tests and in offline/
no-API-key operation.

## Real LLM credentials configured, provider wiring fixed (2026-09-21)

Real `GROQ_API_KEY` and `WANDB_API_KEY` were provided and are stored in the
repo-root `.env` (gitignored, never committed — see `shared/env.py`, loaded
automatically via `import shared.env`'s side effect, and by `tests/conftest.py`
for the test session).

**Bug found while wiring this in:** this module (and `modules/intake/llm_rtl.py`)
only ever checked `OPENAI_API_KEY`/`LLM_API_KEY` and hardcoded a plain
`openai.OpenAI(api_key=...)` client pointed at OpenAI's own endpoint — a
Groq key would have been silently rejected (wrong host entirely) had this
not been caught before ever running for real. Fixed via a shared resolver,
`shared/llm_client.py`, that prefers `GROQ_API_KEY` (via Groq's
OpenAI-compatible endpoint, `https://api.groq.com/openai/v1`) and falls
back to `OPENAI_API_KEY`/`LLM_API_KEY` against the real OpenAI endpoint.
Both modules now import this instead of constructing their own client.

**Model ID verified live, not assumed:** initial research suggested
`llama-3.3-70b-versatile`, but Groq's own docs contradicted each other on
whether it's still active. Queried the real `/v1/models` endpoint with the
real key — confirmed `llama-3.3-70b-versatile` and `llama-3.1-8b-instant`
are both actually gone (deprecated), and `openai/gpt-oss-120b` is live;
confirmed with a real completion call before hardcoding it in
`shared/llm_client.py`.

**A third, previously-undiscovered bug found once the real LLM path was
actually exercised** (not just the heuristic fallback): the LLM-backed
`parse_constraint` branch always parsed `reference_node_id` as an int, even
when `reference_type` was `REGION` — it never constructed a real
`RegionBoundingBox` for `FORBID_REGION`/`PREFER_REGION` results. Fixed:
the prompt now asks for an explicit `reference_region` object
(`x_min`/`y_min`/`x_max`/`y_max`), and the code branches on `reference_type`
to build the correct `ConstraintReference` value. Verified against the live
API (`tests/unit/llm_interaction/test_constraint_parser_live_llm.py`) —
this bug would never have been caught by the heuristic-only test suite,
since the heuristic path already built region boxes correctly (hardcoded
placeholder bounds) and no test had ever actually called the LLM branch.

**Live-LLM test note:** the existing heuristic-path tests
(`test_constraint_parser.py`) now explicitly clear `GROQ_API_KEY`/
`OPENAI_API_KEY`/`LLM_API_KEY` via a fixture — without that, they would
silently start hitting the live API now that real credentials exist,
turning deterministic regression tests into flaky network-dependent ones.
A separate `test_constraint_parser_live_llm.py` exists specifically to
exercise the real path, skipped (not faked) when no credentials are
present. One live-model behavior worth knowing: exact classification of
ambiguous-but-not-UNCLEAR phrasing (e.g. "keep out of" vs. "must never be
placed in" for a region constraint) was observed to vary run-to-run even at
temperature=0 — this is the live model's own judgment call, not a parsing
bug, and the tests are written to check structural correctness (a real,
valid bounding box) rather than pin down the model's exact phrasing
preference.

## Parser evaluation, prompt grounding and model selection (S1.1, S1.6)

### What was added

- `data/labeled/constraint_pairs_dev.jsonl` (40 rows) and `constraint_pairs_test.jsonl` (100 rows). The test file is frozen: its sha256 is in `constraint_pairs_test.sha256`, and `data/labeled/README.md` documents the format, the labelling conventions and the freeze rule. Do not edit the test file after the freeze. Prompt and model decisions are made on the dev set only.
- `experiments/eval_constraint_parser.py` scores a parser path against a labeled split: constraint type (micro and macro F1, per class), affected nodes (precision, recall, exact match), reference match (regions count as correct at IoU 0.5 or more), strength, clarification precision and recall, and how well confidence separates correct from incorrect parses. Intervals are 95% percentile bootstraps over examples, resampled jointly across repeats.
- `parse_constraint_traced` returns a `ParseOutcome` that records which path answered (`llm` or `heuristic`), the model, the prompt version, the latency and token counts, and any LLM error. `parse_constraint` keeps its old signature. The evaluation harness runs the LLM path with `allow_heuristic_fallback=False`, so a failed LLM call is counted as a failure and never replaced by a heuristic answer. Heuristic and LLM numbers are never mixed in one result file.
- Prompt v0 is the original prompt (first 20 nodes). Prompt v1 adds grounding: nodes named in the request, macros, extremes, the largest nodes, a summary with the valid id range, the region conventions and rules for when to answer UNCLEAR. `_enforce_valid_references` is a deterministic guard that turns an out-of-range node id, an unknown net id, an empty affected list or a self-reference into UNCLEAR with confidence 0.3 or less. Select the version with `--prompt-version` or `CONSTRAINT_PROMPT_VERSION`.
- The model is chosen by the `LLM_MODEL` environment variable (shared/llm_client.py: explicit argument, then `LLM_MODEL`, then the provider default). No code change is needed to switch.

### Running the evaluation

```
python -m data.processed.build_cache                       # real graphs, once
python -m experiments.eval_constraint_parser --split dev --path llm --validate-against-cache
python -m experiments.eval_constraint_parser --split dev --path heuristic
python -m experiments.eval_constraint_parser --split dev --path llm --prompt-version v0
python -m experiments.eval_constraint_parser --split dev --path llm --prompt-version v1
python -m experiments.compare_llm_models --list-models
python -m experiments.compare_llm_models --models <id> <id> --price <id>=<in>,<out>
```

The test split runs only with `--final`, and only after the freeze tag `llm-freeze-v1` exists. Run it once, with the chosen model and prompt, and report that run.

### Limits to keep in mind

- No LLM numbers are recorded here yet. The harness and the sandbox heuristic run were tested without an API key. The heuristic numbers measured on stand-in graphs (1000 by 1000 die, grid placement) are not results; re-run on the real cached graphs before quoting anything.
- Labels use node ids only (including `o<id>` names), never node names or size ranks. Regions are die fractions with the origin at the bottom left. These conventions were chosen when the set was written and are documented in `data/labeled/README.md`; a reviewer who disagrees with one should say so before the freeze.
- The node-count bounds used for the `ibm01`, `ibm02` and `ariane` rows were assumed when the set was written. `--validate-against-cache` checks every id against the real graphs and must pass before the freeze.
- 100 test rows give wide intervals on per-class numbers (12 to 16 rows per type). Report the intervals.

### Model selection record

Fill this in after running `experiments/compare_llm_models.py` on the dev set. The script does not choose a model; this section is where a person records the choice and the reason. Leave a field empty until it is known.

| Field | Value |
|---|---|
| Date of comparison | |
| Provider and the live model list used | |
| Dev set sha256 | |
| Prompt version | |
| Repeats per model | |
| Models compared | |
| Prices used (USD per 1M tokens, source and date) | |
| Fully correct, clarification precision and recall, latency, cost per 100 requests (one line per model, or link `model_comparison.md`) | |
| Chosen model | |
| Reason | |
| Models rejected and why | |
| Who approved | |
| `LLM_MODEL` value set in `.env` | |

After the choice is recorded, run the frozen test set once with `--final` for that model and prompt and add the file name here.
