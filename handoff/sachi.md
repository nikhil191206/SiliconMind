# sachi.md — Sachi's tasks (Evidence and the real system)

Give your AI: `parent.md`, `work_distribution.md`, **this file**, and https://github.com/nikhil191206/SiliconMind.git. Branch prefix `s/`. You own: `modules/llm_interaction/` (constraint parser + diff report), `backend/`, `fallback/` removal, the new evaluation harnesses (`experiments/eval_*.py`, `modules/evaluation/aggregate.py`), `tests/integration/`, `data/labeled/`.

Your job in one sentence: **turn the models into trustworthy evidence and a working end-to-end system** — measure the LLM layer honestly, build the drift/generalization/statistics machinery, and make the real backend serve the real trained pipeline with DEF export.

Hard rules for you specifically: the held-out LLM test set is touched **once**, at the end (S2.1), never during prompt/model iteration; no table row without `verification_status == "verified"` and `legality_violations == 0`; no "better" claim without p < 0.05 from `compare_methods`; never mix heuristic-fallback parser results with LLM results — report them separately and label them.

Your dependencies on others: **none in Phase 0 and none on Parth.** You have no Phase 0 tasks — start Phase 1 immediately. You consume Nikhil's checkpoint (his N0.4) and Ragini's real `legalize_and_score` (R0.4) as they appear; everything you build must work and be testable **before** they do, and must degrade with explicit `verification_status` labels, never silently.

Information only you / the humans can provide: your own `.env` with `GROQ_API_KEY` (and optionally `OPENAI_API_KEY`), W&B access, and which additional LLM providers/keys the team will pay for (S1.6 compares models — only use providers the team has keys for).

---

## PHASE 1

### S1.1 — Labeled constraint set (≥ 100 pairs) and precision/recall harness (E7)
**Where:** `data/labeled/constraint_pairs_dev.jsonl` and `data/labeled/constraint_pairs_test.jsonl` (new; commit them — they are small, hand-authored data, not benchmark data). `.gitignore` currently ignores raw/processed JSON only; verify these are tracked.
**Content rules:**
- ≥ 100 pairs **total**; recommended 40 dev / 100 test (so the *test* set alone satisfies "≥ 100"; dev is for iteration). Test set is authored first, frozen with a sha256 recorded in `data/labeled/README.md`, and is not read again until S2.1.
- Cover **all six** `constraint_type` values (`MOVE_AWAY_FROM, MOVE_TOWARD, FORBID_ADJACENT, FORBID_REGION, PREFER_REGION, UNCLEAR`), both strengths, `NODE`/`REGION`/`EDGE` references, and a **deliberate mix of clear and ambiguous requests** (≥ 25 % ambiguous/UNCLEAR-expected) to exercise the confidence-0.6 clarification path. Include paraphrase variety, typos, nodes referred to by numeric id (`node_12`, `macro 7`, bare `7`), regional phrases ("top-left corner", "near the right edge"), negations ("don't put X next to Y"), and unresolvable references (id not in the design) which must produce UNCLEAR or a clarification, never a guess.
- Each line: `{"id": "...", "design": "<design_name>", "request": "<NL text>", "context": {"node_ids": [...], "placement_ref": "<path or mock id>"}, "expected": {"constraint_type": "...", "affected_node_ids": [..], "reference": {"type": "NODE|REGION|EDGE", "value": <int or {x_min,y_min,x_max,y_max}>}, "strength": "HARD|SOFT", "requires_clarification": true|false}, "notes": "..."}`.
- **Real designs only for context** (e.g. ibm01 / Ariane graphs and their real/ DREAMPlace placements); no invented chips. Real ISPD nodes have no semantic names (only integer `node_id`); Ariane's names are lost in `CircuitGraph`. So requests must refer to ids or to geometry/size ("the largest macro", "the cell closest to the centre") — decide the vocabulary, document it in `data/labeled/README.md`, and state that name-based references are out of scope unless a name map is added (a schema change; ask first).
- Known parser limitation you must handle: `parse_constraint` shows the LLM only the **first 20 placement nodes** (`current_placement.placements[:20]`) plus die size. On real chips (10⁴–10⁶ nodes) that cannot ground references. Fix it (e.g. pass all MACRO nodes, the nodes named in the request, and a size/position summary; keep the prompt within the token budget) **during dev-set iteration**, and measure before/after on dev.
**Metrics (define in `experiments/eval_constraint_parser.py`, reproducible CLI):** per-class precision/recall/F1 for `constraint_type` (macro and micro averages, with UNCLEAR as a class), `affected_node_ids` set precision/recall, reference exact-match, strength accuracy, and **clarification-trigger precision/recall** (positive = `requires_clarification()`), plus calibration of `confidence` (mean confidence on correct vs incorrect parses). Report with 95 % bootstrap CIs. Evaluate the LLM path and the deterministic heuristic path **separately**; run the LLM path ≥ 3 times at temperature 0 because the live model varies run-to-run on borderline phrasing — report mean ± std.
**Acceptance:** dev set + harness working, numbers on dev, test set frozen (hash recorded), unit test `tests/unit/llm_interaction/test_labeled_set_schema.py` validating every line against the schemas.

### S1.2 — Drift benchmark harness (E6)
**Definition (TECHNICAL §1.9.6):** simulate ≥ 10 sequential edit rounds; measure the fraction of unfrozen-but-unrelated macros that moved beyond 0.01 in die-normalized units. In std-cell-only designs "macros" = placeable nodes (see D11).
**Steps:** `experiments/eval_drift.py`: for a design + checkpoint + seed: start from a generated (and legalized when available) placement P0; for round r = 1..R (R ≥ 10): sample an edit from a fixed seeded edit generator (constraints built programmatically from the real graph — random affected node(s) and reference node/region — *not* LLM-dependent, so the benchmark isolates generator drift; optionally also an LLM-parsed variant), convert with `constraint_to_generation_inputs`, regenerate with frozen set = complement of affected, legalize via `legalize_and_score` (record `verification_status`), compute `DiffReport`. Log per round: `unexpected_moves` (must be empty — non-empty is a bug report against the generator and excludes the result), and the "unrelated nodes moved > 0.01 (die-normalized)" fraction, where *unrelated* = not affected by the constraint and not frozen-by-spec-but-legitimately-moved-by-legalizer… define this precisely, write it in the docstring, and measure **both before and after legalization** so legalizer-induced motion is visible rather than hidden. Cumulative drift over rounds is the headline. Include the "no-freeze" ablation (regenerate everything each round) to show what freezing buys.
**Acceptance:** runs on ibm01 and Ariane with the current checkpoint (even untrained — labelled so), unit test with a fake generator that deliberately moves a frozen node (must be caught), results in §4.9-compatible JSON.

### S1.3 — Generalization-test harness (E4)
`experiments/eval_generalization.py`: given a method and its trained checkpoint(s), evaluate on `train_chips` subset vs `test_chips` (held-out by size), enforce programmatically that no test chip or `ariane` appears in the checkpoint's `train_designs` (raise otherwise), and emit train-vs-test gaps per method with paired tests via `compare_methods`. Also report zero-shot inference time per chip.

### S1.4 — Aggregation + statistics pipeline
`modules/evaluation/aggregate.py` + CLI `python -m modules.evaluation.aggregate --results experiments/results --out experiments/results/_tables`: read every `result_*.json` (spec in parent.md §4.9), **exclude** rows with `verification_status != "verified"` or `legality_violations != 0` (and write the exclusion list to `_tables/excluded.csv` with reasons), group by (method, design), compute mean ± std over seeds (require ≥ 5 seeds, otherwise mark the cell "n<5"), run `compare_methods` (Wilcoxon default, paired by seed×design) between every method pair requested, print "better" only when p < 0.05, and emit CSV + Markdown tables for: encoder comparison (E3), generator vs DREAMPlace vs RL/SA (E1/E2), generalization (E4), runtime/scalability (E8). **Decision D12 (final):** pair across seeds × chips (≥ 20 pairs per comparison) and include the extended seeds 5–9 (`seeds.extended_seeds`) for the headline comparisons (final model vs DREAMPlace vs RL). Be careful with Wilcoxon on small n: with n = 5 the minimum achievable two-sided p is 0.0625 — so p < 0.05 is impossible with 5 paired samples; pair across seeds × designs (n ≥ 6, preferably per-design-seed pairs over all chips) and state exactly what the pairing unit is. Write unit tests with hand-made records.
**Acceptance:** works on synthetic **test fixtures** (in tests only, clearly labeled — never in `experiments/results/`) and on whatever real records exist (e.g. Ariane RL, DREAMPlace once available).

### S1.5 — Real backend integration + DEF export
`backend/main.py` already loads `experiments/results/train_generator_dehnn_flowmatching_seed0/checkpoint.pt` at import via `try_load_trained_pipeline` and reports honestly if missing; encoder is hard-coded DE-HNN.
**Do:**
1. Generalise the loader to whatever `encoder_type` the checkpoint declares (after Nikhil's N1.1 adds hybrid/others; coordinate with him, `checkpoint_io.py` is his).
2. Add `GET /api/placement/export-def` (or `POST` with body `{graph, placement}`) returning DEF text via `modules/evaluation/def_io.write_def`. Rule: **only a legalized (`is_legalized == true`, verified) placement may be exported**; otherwise HTTP 409 with the reason (TECHNICAL §1.3/§1.8). Add tests.
3. Keep every existing response shape unchanged (frontend depends on them — parent.md §4.8); additive fields only.
4. Make `/health` report: checkpoint path, `epochs_completed`, encoder type, device, whether DREAMPlace/OpenROAD/Yosys/LLM are available, and `model_variant` — never claim "trained" when the checkpoint is absent.
5. Handle failure contracts of TECHNICAL §7 in the API: generation NaN ⇒ explicit 5xx with message; Yosys failure on drafted RTL ⇒ a plain-language explanation produced via the LLM layer plus retry option (never silent template fallback); LLM unreachable ⇒ explicit message, not silent heuristic substitution in the *product* path (the heuristic parser remains for offline tests only — decide and document; the user rule is no silent fallbacks).
**Acceptance:** `pytest tests/integration` green; manual `uvicorn backend.main:app --port 8000` + `curl` of all endpoints pasted; frontend `?backend=live` works against it (Parth/frontend polish is not your job; you only verify API compatibility).

### S1.6 — LLM model selection (best available model)
`shared/llm_client.py` currently pins Groq `openai/gpt-oss-120b`. Compare candidate models available to the team's keys on the **dev set** (accuracy, clarification precision/recall, latency, cost); pick the best and document; record the model id and the date it was verified live (model catalogues change — query the provider's `/v1/models` live rather than trusting docs, as the earlier `llama-3.3-70b-versatile` deprecation showed). Make the model id configurable via env var, default to the winner, without breaking the offline test path. Never evaluate candidates on the test set.

---

## PHASE 2

### S2.1 — Final LLM precision/recall (E7)
After the prompt/model/parser code is frozen (tag `llm-freeze-v1`): run the test set **once** (3 repeats of the same frozen configuration are allowed to measure variance; no changes between repeats). Report all S1.1 metrics + CIs. Commit results to `experiments/results/llm_constraint_final/`.
### S2.2 — Final drift number
Run S1.2 on Nikhil's frozen model (N2.1), 5 seeds, on all test chips and Ariane, with and without freezing; every row verified; `unexpected_moves` must be empty in all rows or the failing rows are filed as generator bugs and excluded.
### S2.3 — End-to-end verification of the real system
Script `tests/integration/test_e2e_real.py` (skipped with explicit reason when tools/checkpoint are absent): beginner path (description → RTL → Yosys → graph → generate → verify → edit → diff → export DEF) and expert path (LEF/DEF upload → …). Run it manually on a machine with everything installed and record the transcript. Cases that must be demonstrated: low-confidence instruction ⇒ clarification and **no** generator call (assert call count 0); freeze violation detection; legalizer failure ⇒ best-effort result flagged and not displayed as final.
### S2.4 — Fallback removal
Follow `FALLBACK.md` §8 checklist exactly: delete `fallback/`, `frontend/src/fallback/`, and the six `FALLBACK-REMOVE` tagged lines in four files; verify the frontend builds (`cd frontend && npm run build`) and the workspace works against the real backend; update tests. **Only after** the real backend returns real verified results — otherwise keep the fallback and say so.
### S2.5 — TECHNICAL §7 failure-mode tests
One test each: legalizer cannot resolve overlaps (best-effort flagged, excluded); confidence < 0.6 (clarification); freeze violation (bug report path); generator NaN (retry once then explicit error); Yosys failure on drafted RTL (plain-language explanation, no silent template). Put in `tests/integration/test_failure_modes.py`.
### S2.7 — Disclosure audit (decided policy: parent.md §0 rule 10, §12)
Before G2, check every place results are shown (README, backend responses, frontend text surfaced by API fields, result tables, any paper draft) states: (a) the hardware used for each result, (b) that the free hosted demo cannot serve large chips because they need a large GPU, (c) that large-chip results are offline research runs. Make the backend return an explicit HTTP 413 with that message when an uploaded graph exceeds the measured hosted-tier limit (limit read from Ragini's R1.4 benchmark, stored in `config/shared_config.yaml` under a new `serving.max_nodes_cpu_tier` key set from data, not guessed). Local use has no such limit (the owner's PC and research runs are unrestricted).

### S3.1 (Phase 3, only after G2 and local testing) — Deployment
First prove the live backend + frontend work for small chips **on the owner's PC** (S2.3). Then deploy: tier 1 static gallery of precomputed verified results (free static host), tier 2 live small-chip backend on a free CPU host (re-check each host's current free-tier terms the day you deploy; e.g. Hugging Face Space or a tunnel from the owner's PC), tier 3 = explicit message + precomputed results + a Colab/Kaggle notebook link that runs the same code. Deliver a deployment note with the actual terms found and the URL. Not required for G2.

### S2.6 — Experiment-record audit
Before G2, verify: every result folder has a matching `experiments/configs/<experiment_name>.yaml`, W&B run id, git commit, checkpoint sha256; produce `experiments/results/_tables/audit.md` listing gaps. Missing records ⇒ the producing person re-runs or the result is excluded.

---

## Takeover rule (Parth's D9)
Parth's P1.1 (real-geometry Yosys parser) is needed for the final beginner path, but you must not wait on him. **At the start of Phase 2, if `modules/intake/yosys_synthesis.py` still hard-codes cell sizes (`width = 100.0 / 10.0`), you implement it yourself**: map each synthesized cell type to a real LEF `SIZE` from the ASAP7 library in `data/raw/asap7/` (map with Yosys `abc -liberty` + `dfflibmap -liberty` against the ASAP7 `.lib`, then look up each std-cell's width/height in the matching LEF; die area from real total cell area / target utilisation, utilisation stated), failing loudly on any cell type with no LEF entry. If Parth has already delivered and passed its acceptance tests, skip this.

## Pitfalls already found
- LLM live-model classification varies between runs at temperature 0: evaluate statistically.
- Heuristic parser tests clear `GROQ_API_KEY`/`OPENAI_API_KEY`/`LLM_API_KEY` via fixture so deterministic tests do not hit the network; keep that.
- Digit-extraction regex bug (`\b(\d+)\b` misses `node_0`) and "reference node wrongly added to affected" bug were fixed; keep their regression tests.
- Diff-report move tolerance is `1e-4` in `generate_diff_report` (raw coordinate units) while drift tolerance is 0.01 **die-normalized** — they are different quantities; do not conflate.
- `ConstraintObject.frozen_node_ids` must be the exact complement of `affected_node_ids`.
