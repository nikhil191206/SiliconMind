# ragini.md — Ragini's tasks (Ground truth: verification, baselines, benchmarks)

Give your AI: `parent.md`, `work_distribution.md`, **this file**, and https://github.com/nikhil191206/SiliconMind.git. Branch prefix `r/`. You own: `modules/evaluation/` (all of it), `shared/metrics/`, `shared/schemas/metrics.py`, `experiments/train_rl_baseline.py`, `modules/evaluation/requirements.txt`.

Your job in one sentence: **make every number in the project real** — a working DREAMPlace + OpenROAD verification path, honest baselines on the benchmark set, and the benchmark scripts that prove or disprove the claims. If your work is wrong, every other number is wrong.

Hard rules for you specifically: never return a fabricated or default-zero metric (a missing congestion estimate must stay a typed error / explicit "not measured", never `0`); never silently fall back from DREAMPlace/OpenROAD to a Python approximation; never reimplement a formula outside `shared/metrics/`; legality ≠ 0 or unverified results never enter tables.

Your dependencies on others: **none in Phase 0.** You do not depend on Parth. Nikhil's checkpoint (his N0.4) is needed only for R1.4/R2.1 and you can start the rest without it.

Information only you / the humans can provide: whether your machine can run WSL2 or Docker (DREAMPlace/OpenROAD need Linux), whether you have an NVIDIA GPU for GPU-accelerated DREAMPlace (CPU works, slower), disk space (benchmarks + builds are tens of GB), `.env` (own `WANDB_API_KEY`), W&B project access, your Hugging Face token/repo access (D5).

Disk note: the shared machine's C: drive is ~96% full (about 20 GB free); DREAMPlace + OpenROAD builds and benchmark data need tens of GB. If your own disk is also tight, an external drive can hold a WSL2 distro or Docker's disk image (move them with `wsl --export/--import` or Docker Desktop's disk-image location setting); the drive must stay connected while the tools run, and an SSD will build far faster than a spinning disk. DREAMPlace/OpenROAD are needed only on the machine that runs legalization — they are built once and baked into a Docker image for any server; precomputed results need no tools.

Practical advice: run the **whole repo inside WSL2** (clone it into the Linux filesystem, e.g. `~/SiliconMind`), install Python deps there, and run `pytest` there. `dreamplace_runner.py` shells out to `python dreamplace/Placer.py <config.json>` — if Python runs on Windows and DREAMPlace in WSL, paths and process boundaries will bite. Data in `data/raw/` must be re-downloaded inside WSL (see `data/README.md` and TECHNICAL §1.13) or accessed via `/mnt/...` (slow).

---

> **UPDATE (owner decision, 2026-12): Ragini does NOT do Phase 0.** Tasks R0.1-R0.5b below are executed by **Nikhil** on his PC (Ubuntu 22.04 under WSL2, stored on the G: drive, which has ~1.3 TB free; DREAMPlace/OpenROAD built there). Ragini starts at Phase 1 (R1.x) and receives the finished toolchain instead of rebuilding it: Nikhil exports the built WSL distro (`wsl --export Ubuntu-22.04 <file>.tar`, shared via Hugging Face or a shared drive) and/or a Docker image; Ragini imports it with `wsl --import`. Read R0.x below as the *specification* of what Nikhil must deliver; Ragini reviews the results (she owns `modules/evaluation/` and `shared/metrics/`, so changes there still need her review).

## PHASE 0

### R0.1 — Build DREAMPlace and OpenROAD
**Steps:**
1. WSL2 Ubuntu (or Docker). DREAMPlace: `git clone --recursive https://github.com/limbo018/DREAMPlace.git`; follow its README (Docker path: `docker build . --file Dockerfile --tag dreamplace:latest`, or build from source with CMake/Boost/Flute; CUDA optional). `export DREAMPLACE_ROOT=/path/to/DREAMPlace` — must contain `dreamplace/Placer.py`.
2. OpenROAD: `git clone --recursive https://github.com/The-OpenROAD-Project/OpenROAD.git; cd OpenROAD && ./etc/DependencyInstaller.sh && mkdir build && cd build && cmake .. && make -j$(nproc)`; `export OPENROAD_BIN=/path/to/OpenROAD/build/src/openroad` (or on PATH).
3. Verify: `python -c "from modules.evaluation.dreamplace_runner import find_dreamplace_placer; print(find_dreamplace_placer())"` and `python -c "from modules.evaluation.openroad_runner import find_openroad_binary; print(find_openroad_binary())"`; `openroad -version`.
**Acceptance:** both commands print real paths; versions recorded in `environment_setup.md` (your PR may edit that file — documentation of *your own tool installs* only).

### R0.2 — Real DREAMPlace end-to-end on a real chip
The runner's JSON config keys and Bookshelf writer were written from documentation; commit `9cbabf6` shows real runs already exposed two Bookshelf bugs, so expect more.
**Steps:**
1. `python -m pytest tests/unit/evaluation -q` (must stay green; baseline 53 tests incl. 1 skip).
2. In a Python session: load `data/processed/ispd02/ibm01.json` into `CircuitGraph`; run `run_dreamplace_baseline(graph, work_dir=<dir>)` (uses `packing.grid_pack` as the required initial placement, then global + legalize + detailed placement) and inspect the output `.pl`, DREAMPlace log, final HPWL as DREAMPlace reports it.
3. Cross-check: compute `shared.metrics.hpwl.compute_hpwl` on the returned `PlacementJSON` and compare with DREAMPlace's own reported HPWL. A mismatch means a unit/scale/orientation bug in `bookshelf_io.py`, `dreamplace_runner.py` or `shared/metrics/geometry.py` — fix at the root, add a regression test with a tiny hand-computed case.
4. Repeat on one ISPD2015 design (these have LEF/DEF with fence regions and blockages; the Circuit Graph schema carries neither — document this loss in `modules/evaluation/NOTES.md` rather than hiding it) and on Ariane.
**Acceptance:** ibm01, one ISPD2015 chip and Ariane each produce a legal DREAMPlace placement; HPWL from DREAMPlace log ≈ HPWL from `shared/metrics` (state the tolerance and why); regression tests added.

### R0.3 — Congestion path (D3)
**Problem:** `openroad_runner.estimate_congestion(lef_path, def_path, work_dir)` needs a technology LEF with routing layers/track pitch; Circuit Graph JSON has none, and `legalizer._run_congestion_estimate` currently passes a non-existent `<design>.tech.lef` path. OpenROAD's global router (`global_route` / congestion report) also needs a placed DEF with proper floorplan/tracks.
**Steps:**
1. Inspect `data/raw/ispd02/.../*.lef`, `data/raw/ispd2015/.../*.lef` for routing layer + track definitions. ISPD2015 ships `tech.lef` with routing layers. The IBM-MS ISPD02 LEFs are described in `lefdef_parser.py` as "cell-shape libraries" — check whether they contain any layer/track data.
2. ASAP7 (`data/raw/asap7/...`, e.g. `asap7_pdk_r1p7`, `asap7sc7p5t_28`) is a real 7 nm PDK; its tech LEF is valid only for designs actually synthesized/placed in ASAP7 (e.g. the beginner path), **not** for IBM/ISPD2015 chips whose cell geometry comes from other LEFs. Do not mix them.
3. Decide per benchmark family which real tech LEF supplies layers/tracks, write the decision into `modules/evaluation/NOTES.md` and a PR to TECHNICAL.md (needs Nikhil + Sachi approval). If a family has no real routing information, congestion for that family is **"not measured"** and must be reported as such everywhere — never `0` and never a made-up LEF.
4. Make `def_io.write_def` emit what OpenROAD needs (DIEAREA, ROWS/TRACKS if required, COMPONENTS placed, NETS), run `read_lef`, `read_def`, `global_route -congestion_report_file ...` (see `build_congestion_script`) and parse the report in `openroad_runner.py` into `routing_demand` / `routing_capacity` dicts keyed by grid cell. Fix the Tcl/command syntax against the real binary — it has never been executed.
5. `shared/metrics/congestion.py::compute_congestion_overflow(demand, capacity)` stays the only aggregator.
**Acceptance:** for each family either a real overflow number on a real placement, or an explicit approved "not measured" with test; unit test with a fake report; one real OpenROAD run captured in `experiments/results/verification_smoke/`.

### R0.4 — `legalize_and_score` fully real
After R0.2/R0.3: `legalize_and_score(placement, graph)` returns `(legalized_placement, MetricsObject)` with `is_legalized=True`, real HPWL / congestion / legality, `runtime_seconds`. Keep behaviours: typed errors (`DreamplaceNotInstalledError`, `DreamplaceRunError`, `OpenroadNotInstalledError`, `OpenroadRunError`) — backend relies on them to say `unavailable:`; best-effort result with `legality_violations > 0` explicitly flagged (TECHNICAL §7) and never counted. Add an integration test (skipped, not faked, when tools are absent) that runs a real generator output (`shared/mocks` or Nikhil's checkpoint) through the real tools.
**Acceptance:** run on ibm01 + Ariane with a `grid_pack` placement and a generator placement; output pasted.

### R0.5b — Legality metric fix (D11) — do this before R0.5 numbers are trusted
`shared/metrics/legality.py` only counts `MACRO` nodes; all ISPD02/ISPD2015 designs have zero macros, so it returns 0 on them regardless of overlap. Also `combinations(macro_boxes, 2)` is O(M²).
**Steps:** (1) PR to TECHNICAL §1.4 (approvals: Nikhil + Sachi): count overlap + out-of-die for **all placeable nodes**; keep `macro_legality_violations` as a separate field if useful; (2) implement with a uniform-grid or sweep-line spatial index (target: 200k+ nodes in seconds); add row/site-alignment check only if the chosen legalizer outputs aligned rows; (3) update `MetricsObject` only if you add fields — schema change ⇒ CHANGELOG entry + mock update + Nikhil/Sachi review; (4) unit tests on hand-computed toy placements (touching edges legal, strict overlap illegal, out-of-die) and a performance test; (5) re-verify that DREAMPlace's legalized output scores 0 under the new metric (if it does not, that is a real finding about the DREAMPlace config or the Bookshelf row definitions).
**Acceptance:** new metric on a deliberately overlapped ibm01 placement reports > 0; on DREAMPlace output reports 0; tests green.

### R0.5 — DREAMPlace placements for all 35 designs = the training targets for EVERYONE (D14: no benchmark ships a usable placement)
**Delivery order matters (Nikhil's first real training waits on it):** (1) ibm01, ibm02, ibm03, ibm04 as soon as R0.2/R0.4 work — upload each immediately, do not batch; (2) ibm05–ibm16; (3) the 12 ISPD2015 train chips + `mgc_superblue11_a`; (4) test chips and Ariane. Each file must be `is_legalized=true` with 0 violations under the new all-node legality metric (R0.5b first).
**Steps:**
1. For every design in `config/shared_config.yaml` (30 train, 4 test, `ariane`): `run_dreamplace_baseline`, seed 0 first. Pass each through the verified metrics path. Save PlacementJSON to `data/processed/placements/<design>/dreamplace_seed0.json` (is_legalized true, legality 0 under D11) + a §4.9 result record under `experiments/results/dreamplace_<design>_seed0/`.
2. The **12 ISPD2015 train chips + `mgc_superblue11_a` first** — Nikhil needs them as training targets (ISPD2015 floorplan DEFs are mostly UNPLACED and cannot supply targets). Upload with `python tools/hf_sync.py upload data/processed/placements/<design>` and tell Nikhil (D5). Do not wait for the whole list before announcing.
3. Large chips (superblue ≈ 10⁶ cells) may need hours and lots of RAM; record failures and resource use explicitly.
**Acceptance (Gate G0):** the 13 target files delivered; list of any chip DREAMPlace could not place with the reason.

---

## PHASE 1

### R1.1 — Multi-seed DREAMPlace baseline
Seeds `[0,1,2,3,4]` on all train and test chips (`build_dreamplace_config(..., random_seed=seed)`; if DREAMPlace's result is seed-independent for a chip because initialisation is deterministic, vary the initial placement seed in `grid_pack`/random init and *state exactly what varies*). Outputs: placements under `data/processed/placements/<design>/dreamplace_seed<k>.json` (also Nikhil's augmentation set) and §4.9 records. These are real, verified placements — the TECHNICAL §1.14.1 augmentation source.

### R1.2 — Full RL baseline (decision D2-A: best-result option; no "not applicable" cells)
**Problem:** `MacroPlacementEnv` places macros only; IBM/ISPD2015 designs have **no** macros, Ariane has **only** macros. Today only a 500,000-step MaskablePPO run on Ariane exists (`experiments/results/rl_baseline_maskable_ppo_ariane_seed0/`; the plain-PPO folder has only TensorBoard logs).
**Decision:** build a faithful, strong RL baseline for **every** design, so every comparison table has an RL number.
**Steps:**
1. **Macro designs** (Ariane, plus BlackParrot and MemPool from `data/raw/macroplacement/MacroPlacement-main/Testcases/`; parse via `modules/intake/parsers/protobuf_parser.py` / LEF-DEF, adding the converters needed, and add them as `macro_designs` entries in config via PR): MaskablePPO as in `train_rl_baseline.py`; train until the reward/HPWL curve plateaus (not a fixed 200k), 5 seeds + extended seeds 5–9.
2. **Standard-cell designs (ibm01–ibm18, all ISPD2015 designs)** — Circuit-Training / MaskPlace-style hierarchical protocol: (a) partition the netlist hypergraph into K clusters with a real hypergraph partitioner (hMETIS/KaHyPar/METIS — choose one that is installable, record version); (b) build a clustered `CircuitGraph` whose nodes are clusters (sizes = summed cell area, nets = inter-cluster hyperedges) — this is a *derived* graph of real data, not synthetic; (c) RL (MaskablePPO) places the clusters on a grid with the same reward family (HPWL + overlap/density penalty, VecNormalize on); (d) expand clusters back to cell positions (cells placed within their cluster region, then DREAMPlace-style legalization/detailed placement, with global placement flag off) so the final PlacementJSON covers every `node_id`; (e) score through `legalize_and_score` like everything else. Choose K by a documented sweep per design size class and keep it identical across seeds.
3. Make `run_rl_baseline` load `VecNormalize` stats (`vecnormalize_<steps>.pkl`) and support the clustered protocol (new function `run_rl_baseline_clustered`); never reuse a checkpoint on a different design or K than it was trained on — assert.
4. Watch W&B `value_loss` (earlier raw-reward run reached 1.3e9 and did not converge); record convergence evidence.
5. Evaluate → §4.9 records with `method="rl_maskableppo"` (macro designs) / `"rl_clustered"` (std-cell designs); upload checkpoints to Hugging Face.
**Acceptance:** RL result exists, verified, for every train/test chip and macro design × seeds 0–4 (extended 5–9 for the test chips); protocol written up in `modules/evaluation/NOTES.md` and as a PR amendment to TECHNICAL §4.C (approved by Nikhil + Sachi).

### R1.3 — TILOS simulated-annealing cross-check
`data/raw/macroplacement/MacroPlacement-main/` has Ariane/BlackParrot/MemPool testcases, official SA baseline results and evaluator scripts (`Flows/`, `CodeElements/Plc_client/`). Run their evaluator on the same Ariane placement(s) you evaluate with `legalize_and_score` and compare HPWL/congestion. Large disagreement ⇒ find the cause (units, wirelength definition, macro-pin offsets) and document. This is a **cross-check, not a replacement** of your pipeline (TECHNICAL §1.13 source 5). Record as `method="sa_tilos"` rows.

### R1.4 — Runtime/scalability benchmark (E8)
Script `experiments/benchmark_scalability.py` (new): for chips spanning small → largest (ibm01 → superblue), measure wall-clock of (a) generator inference (Nikhil's checkpoint, GPU), (b) DREAMPlace, (c) RL inference, on **identical hardware, same machine, same session**; record hardware string, GPU, driver, CPU count, torch/cuda versions. Report seconds vs number of macros/nodes. Run it twice: now (with the latest checkpoint) and in Phase 2 on the frozen model.

### R1.5 — Unified evaluator
`modules/evaluation/evaluate.py` (new): `evaluate_method(method: str, design: str, seed: int, placement: PlacementJSON, graph: CircuitGraph, split: str, extra: dict) -> ResultRecord` that calls `legalize_and_score`, fills every §4.9 field (including `git_commit`, `hardware`, `wandb_run_id`), writes `experiments/results/<experiment_name>/result_<design>_seed<seed>.json`, and refuses to mark a row `verified` unless `legality_violations == 0` and tools ran. Provide a CLI: `python -m modules.evaluation.evaluate --method gen_hybrid --design ibm17 --seed 0 --placement path.json`. Nikhil and Sachi use this; keep its schema stable and tell them before any change.

---

## PHASE 2

### R2.1 — Score the frozen model
For every placement Nikhil delivers (`final_seed<k>.json`, 4 test chips + Ariane × 5 seeds): run through R1.5. Report any `legality_violations > 0` or tool failure as a failure case (TECHNICAL §7), not a number.
### R2.2 — Baselines on test chips
DREAMPlace (R1.1) and RL/SA (R1.2/R1.3) records for the identical designs and seeds, same evaluation path.
### R2.4 — Large-chip verification (paper claim)
Run DREAMPlace legalization, the (new, all-node) legality metric, and congestion (where a real tech LEF exists) on Nikhil's placements for the ~10⁶-node chips; record RAM, time, and any tool failure honestly. Also produce the DREAMPlace and RL(clustered) baselines on the same chips so the large-chip comparison has all three methods. Hardware and cost must be disclosed in the result `notes`. R3.1 (Phase 3, later): same for the additional large designs.

### R2.3 — Final runtime table
Re-run R1.4 with the frozen model. Hand all result folders to Sachi for aggregation (S1.4).

---

## Pitfalls already found
- Bookshelf format details (two bugs fixed in `9cbabf6`): expect more; validate every writer with a round-trip test and by running the real tool.
- The RL env penalises rather than blocks illegal actions; final legality always comes from `legalize_and_score`. `action_masks()` exists for MaskablePPO.
- `MacroPlacementEnv`'s reward is in raw micron-scale HPWL — keep VecNormalize on.
- `legalize_and_score` currently runs the congestion estimate unconditionally; a missing congestion path makes the *entire* verification fail with `OpenroadNotInstalledError` — the backend reports `unavailable`, which is honest; keep that behaviour, do not suppress.
- `grid_pack` is only a deterministic initial placement and a filler for non-RL nodes — it is never "the result".
