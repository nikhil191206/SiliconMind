# parth.md — Parth's tasks (Supplementary; nobody depends on you)

Give your AI: `parent.md`, `work_distribution.md`, **this file**, and https://github.com/nikhil191206/SiliconMind.git. Branch prefix `p/`. You own: `modules/intake/` (Yosys wrapper, RTL drafting, parsers), `data/processed/corev/`, supplementary experiment folders.

**Important framing:** your tasks add real depth to the project (more real designs, a correct beginner path) but **no other person's task waits on any of them**. Take the time you need, but report progress in chat at least weekly. Item P1.1 is the one that matters for the final system; if it is not delivered by the start of Phase 2, Sachi takes it over (`sachi.md` → "Takeover rule") — so tell the team early if you are stuck rather than late.

Hard rules: no synthetic geometry, no invented netlists, no placeholder sizes; no silent fallback to a template when Yosys fails; never commit `.env` or API keys.

Before starting: `git fetch origin` and look at the existing remote branch `origin/parth/d-intake-llm-pipeline` — it holds your earlier intake/LLM work; build on what is merged in `main` (`modules/intake/*`, `tests/unit/intake/*`), do not redo it.

Information only you / the humans can provide: your own `.env` (`GROQ_API_KEY`), whether your machine has Yosys (the project's reference install is the OSS CAD Suite: `yosys` on PATH or `YOSYS_PATH`), disk space for cloning CORE-V repos and the ASAP7 PDK, agreement from the team on where large artifacts go (D5).

---

## P1.1 — Real geometry in the Yosys parser (D9) — highest value of your tasks
**Problem:** `modules/intake/yosys_synthesis.py::parse_yosys_json` assigns **fixed** sizes (macro 100×100, std cell 10×10, lines ~116–117) and takes the die size as a parameter. That is synthetic geometry — it violates the project rule "no synthetic data" and makes every beginner-path placement meaningless.
**Goal:** `run_yosys_synthesis(...)`/`parse_yosys_json(...)` produce a `CircuitGraph` whose node `width`/`height` are the **real physical dimensions** of the mapped ASAP7 cells and whose die is derived from real cell area, all in consistent units.
**Steps:**
1. Data: `data/raw/asap7/` (clone: `git clone --recurse-submodules https://github.com/The-OpenROAD-Project/asap7.git`, TECHNICAL §1.13 source 3). Use the digital library `asap7sc7p5t_28` (RVT; `.lib` files + `.lef` / `.tlef` under its subfolders — inspect the actual layout; do not assume paths) and the SRAM macros if a design uses memories.
2. Synthesis script: run Yosys with technology mapping to ASAP7: `read_verilog` → `synth -top <top> -flatten` → `dfflibmap -liberty <asap7 lib>` → `abc -liberty <asap7 lib>` → `opt_clean` → `write_json`. (Liberty files are often gz-compressed: decompress first.) Keep the script as a documented function in `yosys_synthesis.py` with explicit arguments (liberty path(s), LEF path(s), top module, utilisation).
3. Geometry: parse the real LEF (`modules/intake/parsers/lefdef_parser.py::parse_lef_library` already returns `name -> LefMacro` with SIZE) and set each node's `width`/`height` from its cell type's LEF SIZE; **fail loudly** (`YosysSynthesisError` with the list) if any mapped cell type has no LEF macro — never default to a size. `pin_count` = real pin count from the netlist/LEF. Units: pick one (microns as in LEF), record it in the docstring, and make sure DEF/Bookshelf export stays consistent (`modules/evaluation/def_io.py`, `bookshelf_io.py` use die units; check their unit conventions).
4. Node type: LEF `CLASS BLOCK` (SRAM) ⇒ `NodeType.MACRO`; standard cells (`CLASS CORE`) ⇒ `STD_CELL`.
5. Die: `side = sqrt(total_cell_area / target_utilisation)`; utilisation is an explicit parameter (document the default, e.g. 0.6–0.7, and why), die rounded up to the LEF site/row grid. Never accept an arbitrary die size silently; if the caller passes one, require `die_area >= total_cell_area` or raise.
6. Hyperedges: keep the existing driver/sink extraction; make sure constant nets / unconnected nets and multi-driver cases are handled explicitly (document what you drop and why — never silently).
7. Tests (`tests/unit/intake/test_yosys_real_geometry.py`): use a tiny real Verilog (e.g. a 4-bit counter); assert every node size equals the corresponding LEF `SIZE`, assert failure when a cell is absent from the LEF, assert die ≥ cell area. Skip with an explicit reason if Yosys/ASAP7 are absent (never a fake).
**Acceptance:** run on a real small CORE-V module and on the counter; paste the table of (cell type → LEF size) used; existing `tests/unit/intake` still green; the backend `/api/intake/synthesize` returns a graph with real sizes.

## P1.2 — Real CORE-V netlists as supplementary designs
**Why:** TECHNICAL §1.13 source 7 / §1.14: more distinct real designs strengthen the generalization story. They are **supplementary** — `config/shared_config.yaml → dataset_split` is frozen and you must **not** edit it.
**Steps:**
1. Clone `https://github.com/openhwgroup/core-v-cores` sub-repos into `data/raw/corev/<core>/` (already present for `cv32e40p` on Nikhil's machine; others such as CVA6 need more flattening). Start with `cv32e40p`, then CVA6 if time permits.
2. Synthesize with P1.1's real-geometry flow; for cores that need preprocessing (SystemVerilog, includes, packages) use an additional front-end only if it is a real tool already part of the open toolchain (e.g. `sv2v`, Yosys `slang` plugin if available in the OSS CAD Suite) and record the exact commands. Keep failures: if a core cannot be synthesized, write down the exact error in `data/processed/corev/FAILURES.md` — no placeholder netlist.
3. Output `data/processed/corev/<design>.json` (`CircuitGraph`), validated by loading through the pydantic model; record node/net counts and the synthesis command + tool versions in `data/processed/corev/<design>.meta.json`.
4. If a trained generator checkpoint exists (Nikhil N0.4), generate placements for them and compute HPWL with `shared.metrics.hpwl` — labelled `split="supplementary"`, `verification_status="unavailable: ..."` unless Ragini's real verification is installed on your machine; results go to `experiments/results/supplementary_corev_*`.
**Acceptance:** ≥ 1 real core synthesized with real geometry, JSON validated, metadata written; any failures documented.

## P1.3 — Beginner-path stress test
**Goal:** verify the description → RTL → Yosys → CircuitGraph path against real inputs, including the failure path required by TECHNICAL §7 (Yosys failure on drafted RTL ⇒ plain-language explanation, edit-and-retry, never a silent template fallback).
**Steps:**
1. Write ≥ 20 real, varied beginner descriptions in `data/labeled/beginner_descriptions.jsonl` (counters, ALUs, FIFOs, UART, small FSMs, shift registers, memories…), each with the expected top module name and a rough expected size class.
2. Run each through `synthesize_from_description` (live LLM, `GROQ_API_KEY`) then `run_yosys_synthesis`; record: RTL validity (`RTLValidationError`), Yosys success, node/net counts, time. Run each description 3× (the LLM varies).
3. For failures, check that the error path produces a clear message (Yosys error text + what to change) and does **not** substitute a template silently (`modules/intake/llm_rtl.py` — read how templates are used; a template must only be used when the user explicitly chose one via the `template` argument).
4. File each real bug as a GitHub issue with the failing description, RTL, and Yosys output; fix those inside `modules/intake/` with regression tests.
**Acceptance:** a results table (success rate, failure categories) at `experiments/results/beginner_path_stress/summary.json` + markdown summary; fixes merged.

## P1.4 — Supplementary RL seeds
Ragini produces the primary RL baseline. You provide *additional* evidence: train `python -m experiments.train_rl_baseline --design ariane --timesteps 200000 --grid-size 64 --seed <5..9>` (extra seeds beyond the project seeds 0–4, labelled `split="supplementary"`), and a timesteps study (e.g. 100k/200k/500k at seed 0) to show whether the baseline had converged. CPU-feasible. W&B tag `supplementary`. Do **not** edit `train_rl_baseline.py` (Ragini owns it); if you find a bug, file an issue or PR for her review.

## PHASE 2
Nothing required of you.

## P3.1 (Phase 3, later — after Gate G2; nothing waits on it) — 3–4 additional large real designs
Purpose: strengthen the paper's large-chip story. Build 3–4 additional **real** large designs from real open RTL (OpenHW CORE-V e.g. CVA6, other real open cores such as BlackParrot/MemPool RTL from `data/raw/macroplacement/.../Testcases/`) using the real-geometry ASAP7 flow from P1.1, flattened and sized to reach large node counts. Never invent designs or pad netlists. Write each as `data/processed/<design>.json` + `.meta.json` (RTL source commit, tool versions, commands, node/net counts), upload to Hugging Face, and tell Nikhil/Ragini, who evaluate them (N3.1/R3.1). These stay `split="supplementary"` and never enter `dataset_split`. Optional: if P1.2 produced real designs and the frozen model exists, add the supplementary rows (clearly separate section in the final tables — Sachi's aggregator will list `split="supplementary"` apart from the main results).

## Pitfalls already found
- ISPD2015/IBM LEFs are cell-shape libraries; ASAP7 LEF/lib are the correct source for beginner-path cell geometry.
- Yosys on Windows: the OSS CAD Suite build is used (`C:\tmp\oss-cad-suite\bin\yosys`); set `YOSYS_PATH` if it is not on PATH.
- Live-LLM RTL drafting varies run-to-run: validate with `RTLValidationError`, do not assert exact text.
- `.env` keys: never commit.
