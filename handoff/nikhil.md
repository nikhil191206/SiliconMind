# nikhil.md — Nikhil's tasks (Model engine)

Give your AI: `parent.md`, `work_distribution.md`, **this file**, and https://github.com/nikhil191206/SiliconMind.git. Branch prefix `n/`. You own: `modules/encoders/`, `modules/generator/`, `experiments/pretrain_encoder_circuitnet.py`, `experiments/train_generator.py`, the generator-related parts of `config/shared_config.yaml`, TECHNICAL.md amendments D1/D4.

Your job in one sentence: **produce the real trained model whose results the whole project will report, make it scale to every real chip, and prove which encoder is best.**

Hard rules for you specifically: never shrink the model, designs, epochs-to-plateau or seeds to get a number faster; never report a number from an unverified placement; never train on `test_chips` (`ibm17, ibm18, mgc_superblue12, mgc_superblue16_a`) or on `ariane`; never touch `D_NODE=256 / D_GLOBAL=512`.

Your dependencies on others: **none in Phase 0.** Phase 1 consumes Ragini's DREAMPlace placements (files appear under `data/processed/placements/<design>/dreamplace_seed<k>.json`); until they land you keep working on ibm01–16 and ablations — you are never idle and never blocked. You never depend on Parth.

Information only you / the humans can provide: the GPU you will actually train on (reference: RTX 3050 6 GB — insufficient for the largest chips; if you need more VRAM, tell the team now, D6); your `.env` with `WANDB_API_KEY`; W&B project access for the others; your Hugging Face token/repo (D5) and any rented-GPU spending you approve (D6).

---

> **UPDATE (owner decision, 2026-12): you also execute Ragini's Phase 0 (R0.1-R0.5b in `ragini.md`) because Ragini is not doing Phase 0.** Environment: Ubuntu 22.04 under WSL2 with its virtual disk on the G: drive (`G:/wsl/Ubuntu-22.04`, ~1.3 TB free; C: has only ~20 GB, so build and store everything on G:). The RTX 3050 is visible inside WSL (`nvidia-smi -L`); `/mnt/c` and `/mnt/g` are mounted. Order: R0.1 (build DREAMPlace + OpenROAD) -> R0.5b (legality metric - **done**) -> R0.2/R0.4 (real `legalize_and_score` on ibm01) -> R0.5 deliver ibm01-ibm04 DREAMPlace placements first (your own N0.4 training needs them, D14) -> R0.3 (congestion / tech-LEF decision D3) -> remaining R0.5 chips. Then export the built WSL distro / Docker image so Ragini can import it for Phase 1.

## PHASE 0 STATUS LOG (kept current by whoever does the work)
- DONE 2026-12: **R0.5b** - `shared/metrics/legality.py` now counts all placeable nodes with an exact spatial-grid algorithm (+ `compute_macro_legality_violations`, `compute_legality_breakdown`); 10 new/updated tests, matches brute force exactly, 200k-node lattice test < 30 s; full suite 181 passed / 1 skipped.
- DONE 2026-12: **data finding D14** - ISPD02 DEFs are all `PLACED ( 0 0 )`; `def_has_real_reference_placement` fixed + tests; `train_generator.py` now refuses to train on them.
- DONE 2026-12: Ubuntu 22.04 WSL2 distro on G:, GPU visible.
- DONE 2026-12: **N0.2** - `modules/generator/network_sparse.py` (windowed Z-order attention + inducing points), 14 tests, measured on the RTX 3050: 9-21x faster than dense; ibm01-ibm16 (up to 183,484 nodes) fit in 6 GB with bf16 (`--amp`); 500k+ node chips do NOT fit (numbers in `modules/generator/NOTES.md` section 7, `experiments/benchmark_backbone.py`).
- DONE 2026-12: **N0.3** - `experiments/train_generator.py` rewritten (v2): validated real-DREAMPlace targets only, resumable, `--backbone sparse|dense`, `--amp`, auto-config YAML, optional HF upload, refuses held-out chips; `checkpoint_io` now loads the sparse/dense backbone from the checkpoint; 7 new tests.
- DONE 2026-12: **R0.1** DREAMPlace CPU build in Ubuntu 22.04 (WSL2 on G:). Env: `/opt/siliconmind/dpenv` (numpy must stay <2, DREAMPlace uses `np.string_`; needs torch_optimizer, gymnasium). Scripts in `G:/wsl/scripts` (`run_targets.sh <designs>`, env `SEED`). Runs write to `/opt/siliconmind/runs/<design>_seed<k>/` (live.log). The G: drive must stay connected.
- DONE 2026-12: **R0.2/R0.4/R0.5 (partial)** real DREAMPlace placements, verified (all-node legality 0, our HPWL within ~0.5% of DREAMPlace's own log), saved to `data/processed/placements/<design>/dreamplace_seed<k>.json` + result records: ibm01-ibm16 (seed 0; ibm06 needed macro halo 5 rows), mgc_fft_1/2/a/b, mgc_pci_bridge32_a/b, mgc_des_perf_1/b, mgc_edit_dist_a, mgc_matrix_mult_1/b (seed 0), mgc_des_perf_a (seed 1, halo 5 rows), plus test-chip baselines ibm17 (halo 0) and ibm18 (halo 5 rows). 30 designs total. N0.3 training verified end-to-end on real targets (3-epoch smoke run on ibm01-04, bf16, sparse backbone; output deleted).
  Bugs found and fixed on the way (all in the repo now): Bookshelf row height was the MIN cell height (pads) instead of the modal one; sub-row pad cells are exported one row tall; evaluation code (`legalizer.py`, `baselines.py`) read DREAMPlace's INPUT .pl instead of its output `<result_dir>/<design_name>/<design_name>.gp.pl` (`dreamplace_runner.dreamplace_output_pl`); legality metric counted float noise (abutting cells, die edge) as violations (tolerance 1e-9 of span); DREAMPlace float32 gives NaN on ibm05 -> `dtype: float64` for all runs; DREAMPlace's final macro row-alignment re-introduces macro overlaps (halo ladder 0/5/10 rows in `run_dreamplace_targets.py`, the halo used is stored in the result record notes).
- OPEN (not hidden): **mgc_matrix_mult_a** - no legal placement on seeds 0-3 and any halo (2-3 overlaps between huge blocks that the graph tags as STD_CELL; HPWL also 5-15x worse than matrix_mult_1): not saved, listed in `experiments/results/dreamplace_failures.jsonl`. **ariane** - ~1000 overlaps on all halos (macro design with clustered mixed-size cells; DREAMPlace's row legalizer is not suited) - needs a dedicated macro-placement baseline (Phase 1), not a DREAMPlace target. **mgc_superblue11_a (925k nodes), mgc_superblue12, mgc_superblue16_a**: not run yet (WSL has 11 GB RAM; likely needs rented machine). **ISPD2015 macros are tagged STD_CELL in the graphs** (data finding; check the intake parser's macro threshold).
- TODO: ibm17/ibm18 test-chip baselines (running), N0.4 first generator training on these targets, R0.3 OpenROAD + congestion path (D3), N0.0 Hugging Face repo (needs your HF token), export the WSL distro for Ragini.

## PHASE 0

### N0.0 — Shared storage and compute bootstrap (decisions D5, D6 — do this first; everyone else needs the Hugging Face repo)
1. Create a **private Hugging Face dataset repo** (e.g. `<your-username>/siliconmind-artifacts`), invite Ragini, Sachi and Parth as write collaborators, post the repo id in chat. Put `HF_TOKEN` and `HF_REPO_ID` in your `.env`; `pip install huggingface_hub`.
2. Exercise `tools/hf_sync.py` for real (it has only been compile-checked): `python tools/hf_sync.py upload experiments/results/pretrain_gcn_circuitnet_seed0/checkpoint.pt`, then `list`, then `download` into a scratch copy; fix any bug and add a test with a mocked `HfApi`. Upload the four CircuitNet-pretrained checkpoints so everyone has them.
3. Upload `data/processed/` (the 35 cached Circuit Graph JSONs) and tell the team, so Kaggle/Colab/other machines can `download` instead of rebuilding.
4. Write `tools/bootstrap_gpu_vm.sh`: on a fresh Linux GPU VM (Kaggle/Colab/Lightning/RunPod) it installs the pinned dependencies (CUDA 12.1 torch wheels, PyG, requirements files), clones the repo, writes `.env` from environment variables, downloads needed artifacts from Hugging Face, and runs `pytest tests/unit/generator -q`. Test it on a real free VM.
5. Compute plan (parent.md §10.2): use Kaggle first (≈30 GPU-h/week quoted; sessions ~9–12 h), Colab/Lightning as backup, and **rent a 24–80 GB GPU (RunPod/Vast.ai, ≈ $0.3–0.7/h for a 4090, ≈ $1.2–2.2/h for an A100 80 GB)** for the largest chips and the final multi-seed runs; tell the team the budget you need once N0.2 has measured real memory/time. Every training run must be resumable and **upload its checkpoint to Hugging Face every `--checkpoint-every` epochs** (add `--hf-upload` to `train_generator.py`) because free sessions get killed.
**Acceptance:** repo id posted; a checkpoint round-trips through HF with matching sha256; bootstrap script run on one real free GPU VM with its output pasted.

### N0.1 — Environment verification (D8)
**Why:** the spec pins Python 3.11.x / PyTorch 2.x CUDA 12.1; the machine runs 3.12.7.
**Steps:**
1. Create a clean env: Python 3.11, `pip install -r requirements-shared.txt --index-url https://download.pytorch.org/whl/cu121`, then encoders/generator/evaluation/intake/llm/backend requirements, plus `sb3-contrib` (used by `train_rl_baseline.py` but missing from `modules/evaluation/requirements.txt` — add it in a PR to Ragini's file).
2. `python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` must print a 2.x build, `12.1`, `True`.
3. Run `pytest` — expect the baseline of 171 passed / 1 skipped. Any difference on 3.11 is a finding; record it.
**Acceptance:** pasted output of the two commands above; a short note in the PR on whether 3.11 vs 3.12 changed anything.

### N0.2 — Sub-quadratic backbone for large N
**Why:** `modules/generator/network.py::PlacementBackbone` uses dense self-attention, O(N²). Measured on RTX 3050 6 GB: 12,752 nodes 2.5 s, 30k 13.1 s, 70k 71 s (5.5 GB), 150k hangs; about half of `train_chips` exceed 70k nodes; `mgc_superblue11_a` = 925,010 nodes. Gradient checkpointing (auto above 80,000 nodes) saves memory but not compute. This must be solved for the project to cover its own training set — **do not drop big chips**.
**Design (recommended; you may choose better, but it must be measured):** keep the interface `forward(coords[N,2], node_embeddings[N,256], global_embedding[512], t) -> [N,2]` and the `GenerationStrategy` contract (`modules/generator/base.py`: `training_loss(...)`, `sample(...)`) unchanged, and replace/augment dense attention with
- **local sparse attention over the netlist graph** (neighbours defined by `graph_utils.star_expansion_edge_index`; PyG `TransformerConv` as in `deepgate4.py`), plus
- **global mixing via induced/inducing points** (Set-Transformer ISAB / Perceiver-style, m≈128–512 learned latents cross-attending to all N nodes and back) so every node can still reason about global geometry in O(N·m).
Keep the dense backbone selectable (`attention_mode="dense"|"sparse"`), dense for N below a measured crossover, so small chips lose nothing. Note: coordinates are the *noisy state* being generated, so neighbour selection must come from the graph (known) and not from coordinates (unknown at start); an optional extra is re-using current-step coordinates for kNN spatial neighbours.
**Steps:**
1. Write `tests/unit/generator/test_sparse_backbone.py` first: output shape, determinism per seed, permutation behaviour, finite gradients, and **equality of freeze behaviour** (frozen nodes still bit-identical via `generate()`).
2. Implement in `modules/generator/network.py` (or a new `network_sparse.py` imported by it).
3. Benchmark with `torch.cuda.max_memory_allocated()` and wall time (fwd+bwd) at N = 12,752 / 30k / 70k / 150k / 183k / 925,010. Put the table into the module docstring and `modules/generator/NOTES.md` replacing the old one.
**Acceptance:** fwd+bwd completes on the largest real chip you can fit with a stated memory ceiling; a clear statement of what N the 6 GB GPU can train and what N needs bigger hardware (feeds the D6 rental budget — report the number so the team can pay for exactly what the largest chips need). No result is counted if a chip was silently subsampled.

### N0.3 — `train_generator` v2
**Why:** current `experiments/train_generator.py` trains ibm01–ibm12 only, one design per optimizer step, frozen random DE-HNN, hard-coded experiment name, no resume.
**Steps (edit that file; keep the CLI flags it already has: `--epochs --lr --device --no-wandb --checkpoint-every`):**
1. **Targets: critical finding (D14).** The ISPD02 DEFs' "reference placements" are all `PLACED ( 0 0 )` for ~98% of cells, so the current `load_design()` target path is invalid — `def_has_real_reference_placement` now (correctly) returns False for every ibm design, so the existing script refuses to run. Replace `load_design` with a loader that reads Ragini's real DREAMPlace placements from `data/processed/placements/<design>/dreamplace_seed<k>.json` (download via `tools/hf_sync.py`), asserts `is_legalized` and `legality_violations == 0` (new all-node metric), and asserts the node count/order match the `CircuitGraph`. Replace the hard-coded `TRAIN_DESIGNS = ibm01..ibm12` with the designs from `config/shared_config.yaml → dataset_split.train_chips` for which such a placement file exists; delivery order from Ragini is ibm01–ibm04 first, so start with whatever exists and let `--designs`/auto-discovery widen. Add a `--designs` override and a `--placement-source {reference,dreamplace,both}` flag (used from N1.3/N1.4). Never include test chips; assert it.
2. Add `--resume` (load `checkpoint.pt` incl. optimizer + epoch + RNG state), a `--seed` taken from `seeds.project_seeds`, and write the experiment name per TECHNICAL §5.1. Save `experiments/configs/<experiment_name>.yaml` automatically (hyperparameters, designs, seed, git commit, hardware).
3. Reconcile the learning rate: script default `1e-4` vs `generator_defaults.optimizer` (Adam 1e-3, cosine decay). Implement the cosine schedule from `TrainerConfig.from_shared_config()` or change the config *and* log why; do not leave both.
4. Keep saving the checkpoint dict exactly with keys `backbone_state_dict, encoder_state_dict, encoder_type, train_designs, epochs_completed, epochs_target, train_loss, seed` (backend/`checkpoint_io.load_trained_pipeline` read these). If you add keys (optimizer state, backbone config), add them without removing existing ones, and update `checkpoint_io.py` + its test.
5. Hold out a validation measure: after each N epochs, generate on one **non-training** design among the allowed ones (use `ibm17`, which is a test chip — so only for monitoring, **never for model selection or early stopping**; use a train-chip cross-check for selection and say so in the notes), log HPWL/legality from `shared.metrics`.
**Acceptance:** `python -m experiments.train_generator --epochs 2 --device cuda --no-wandb` finishes and writes a loadable checkpoint; `pytest tests/unit/generator` green; the new flags documented in the file docstring.

### N0.4 — First real trained checkpoint (this unblocks Sachi's backend and Ragini's scalability runs)
**Dependency:** needs Ragini's DREAMPlace placements (D14) — begin as soon as ibm01–ibm04 are on Hugging Face; you may smoke-test N0.2/N0.3 on any one delivered chip meanwhile. Targets are DREAMPlace output, so the model is learning to imitate DREAMPlace: say so honestly in every results note, and compare it **against** DREAMPlace in evaluation.
**Steps:**
1. Run full training: `python -m experiments.train_generator --epochs <until plateau, not a fixed small number> --device cuda --checkpoint-every 5`. Keep W&B on (`WANDB_API_KEY` in `.env`; project `chip-placement-system`).
2. Because multi-hour runs get killed (this already happened once), run it detached with `--resume` available and logs to `experiments/results/<experiment_name>/train.log`.
3. Sanity generation on **ibm17** (held out): `PlacementGenerator.generate(encoder_output, graph, seed=0)` with the checkpoint's encoder; compute HPWL via `shared.metrics.hpwl.compute_hpwl`; compare against the HPWL of Ragini's DREAMPlace placement of ibm17 (ibm17's own DEF has no usable placement — D14) and a `grid_pack` baseline from `modules/evaluation/packing.py`. Report honestly even if the model is worse — the point of N0.4 is "a real trained model exists and its quality is measured", not "it wins".
**Acceptance (Gate G0):** `experiments/results/train_generator_dehnn_flowmatching_seed0/checkpoint.pt` present with `epochs_completed == epochs_target`; W&B run link; loss plateau shown; a results note with the three HPWL numbers above; `curl localhost:8000/health` (after `uvicorn backend.main:app --port 8000`) reports a trained checkpoint. Upload the checkpoint with `python tools/hf_sync.py upload ...` and tell Sachi/Ragini (D5).

---

## PHASE 1

### N1.1 — Use the CircuitNet-pretrained encoders
**Why:** TECHNICAL §1.14.2 says pretrain encoders on CircuitNet then fine-tune jointly with the generator. Pretraining checkpoints exist (`experiments/results/pretrain_{gcn,gat,de_hnn,deepgate4}_circuitnet_seed0/checkpoint.pt`), but **nothing loads them into the production encoders** (`pretraining_model.py` reuses the same message-passing layers: `GCNConv`, `GATConv`, `DEHNNLayer`, `TransformerConv`). The current generator uses a frozen random DE-HNN.
**Steps:**
1. Write a loader that maps the pretraining model's message-passing layer weights into `DEHNNModel`/GCN/GAT/DeepGate4 models (the input stem differs: pretraining uses a cell-type vocabulary + scalars, the production encoders use `graph_utils.node_features` = normalized log width/height/pin_count + node type — keep the production input stem freshly initialised and load only the transferable layers). Document exactly which tensors transfer and which don't; add unit tests that loaded weights equal checkpoint weights.
2. Joint training: encoder parameters **unfrozen** (small LR for transferred layers, e.g. 0.1× — log the choice), generator trained together, loss = flow-matching loss. Memory: embeddings can no longer be cached once per design, so use gradient checkpointing / design-at-a-time with the sparse backbone from N0.2.
3. Add `--encoder {gcn,gat,de_hnn,deepgate4,hybrid}` and `--init {random,circuitnet}` to `train_generator.py` (checkpoint key `encoder_type` must carry the choice; update `checkpoint_io.load_trained_pipeline` to build the right encoder — today it hard-codes `DEHNNModel()`).
**Acceptance:** one DE-HNN run with `--init circuitnet` and unfrozen encoder trains end-to-end; ablation row "random-frozen vs circuitnet-finetuned" with 5 seeds and Wilcoxon via `compare_methods`.
**Note (D4):** pretraining task is timing slack, not congestion/wirelength. Report as a documented deviation.

### N1.2 — The DE-HNN + DeepGate4 hybrid encoder (the "final system" encoder)
**Spec:** TECHNICAL §1.5: final encoder = DE-HNN hypergraph representation + DeepGate4 sparse-attention / sub-linear-memory technique. It does not exist yet.
**Design:** new file `modules/encoders/hybrid.py` with `class HybridEncoder(NetlistEncoder)` returning `EncoderOutput` (256 / 512). Use DE-HNN's alternating node↔hyperedge update rounds (hypergraph representation, `de_hnn.py`) as the structure, and inside the node-update and hyperedge-update steps use DeepGate4's sparse `TransformerConv` attention + its global/local structural positional encodings (`positional_encoding.py`: `compute_global_pe`, `compute_local_pe`, `LOCAL_PE_DIM`) and `HistoricalEmbeddingCache` for incremental re-encode after an edit. Hidden 256, DE-HNN 2 rounds (config `encoder_defaults.de_hnn.num_rounds`), aggregation `attention_weighted_sum` (ablate vs `sum`). Read `de_hnn.py` and `deepgate4.py` in full first and reuse, don't duplicate.
**Tests (`tests/unit/encoders/test_hybrid.py`):** output shapes/dtypes/`node_id_order`; does not mutate the input graph; deterministic given seed; finite gradients; works at ibm01 scale and does not materialise an N×N matrix; incremental re-encode with `active_node_ids` leaves non-active embeddings bit-identical; passes `mock_generator_consumer`.
**Acceptance:** tests green; memory/time table vs the other four at several N (this is also E8's encoder-side data) saved to `experiments/results/encoder_scaling/`.

### N1.3 — Train on ISPD2015 chips (needs Ragini's R0.5 files)
Use `--placement-source dreamplace` for the 12 ISPD2015 train chips + `mgc_superblue11_a`. These targets are DREAMPlace output, not published reference placements — say so in every results note ("targets: DREAMPlace seed k"). If the files have not arrived at start of Phase 1 continue N1.1/N1.2/N1.5 on ibm01–16 and start this when they arrive.

### N1.4 — Augmentation (TECHNICAL §1.14.1)
Train with multiple real placements per chip (Ragini's R1.1 seeds 0–4, each legal and verified). A single optimizer step then draws a (design, placement-seed) pair. Compare with/without augmentation, 5 seeds. Only real, verified placements count as training data; never perturb coordinates artificially.

### N1.5 — Five-way encoder comparison (E3)
Variants: GCN, GAT, DE-HNN, DeepGate4, Hybrid. **Everything else identical:** same generator backbone and hyperparameters, same train chips and targets, same compute budget (same optimizer steps or same wall-clock budget — choose one, state it), same data order per seed, seeds `[0,1,2,3,4]`. For each variant×seed train, generate on **every test chip** (`ibm17, ibm18, mgc_superblue12, mgc_superblue16_a`) and on a train-chip subset, write one §4.9 result record per (variant, chip, seed) with `method="gen_<variant>"`; **verification comes from Ragini's `legalize_and_score`** — run generation here, then send placements through the evaluator (Ragini's R1.5 provides `evaluate_method`). Until verification is working, store HPWL-only rows with `verification_status="unavailable: ..."` — they are excluded from final tables. Standalone runtime/memory at increasing N for each encoder goes to `experiments/results/encoder_scaling/`.
**Acceptance:** 5 variants × 5 seeds × all test chips recorded; Sachi's aggregator (S1.4) produces the table + paired Wilcoxon p-values; the winner is stated with its p-value (do not name a winner without p < 0.05).

### N1.6 — Flow-matching vs diffusion; guidance and ODE ablations
- Train both strategies (`FlowMatchingGenerationStrategy`, `DiffusionGenerationStrategy`, 1000 train steps + DDIM inference) under identical conditions; 5 seeds; report HPWL/legality/runtime. Spec rule: diffusion is the fallback **only if** flow matching underperforms; document the evidence either way.
- ODE steps: 50 default; sweep {10, 20, 50, 100} (runtime benchmark wants fewer, quality wants more); log which was used per run (`sampling_steps` in the record).
- Guidance weights legality/wirelength/congestion currently 1.0 each: ablate (e.g. {0, 0.5, 1, 2}); congestion guidance can be tuned only once Ragini's real congestion works (G0) — before that tune with HPWL + legality via `shared.metrics`. Every configuration tried is recorded in `experiments/configs/`.
**Acceptance:** an ablation table saved under `experiments/results/ablation_*`, and the chosen defaults written (with justification) into `config/shared_config.yaml` via PR (reviewed by Ragini + Sachi).

---

## PHASE 2

### N2.1 — Model freeze
After N1.5/N1.6: decide encoder (expected hybrid, but whatever the evidence supports), strategy, ODE steps, guidance weights. Tag the repo `model-freeze-v1`, record the checkpoint sha256 (`sha256sum checkpoint.pt`), upload to team storage (D5), and announce in chat. After this nobody changes the model; later changes require re-running Phase 2.
### N2.2 — Final generation
For the frozen model: seeds 0–4 **and the extended seeds 5–9** (decision D12, `config/shared_config.yaml → seeds.extended_seeds`) on all four test chips (+ `ariane` and the other macro designs where applicable) → PlacementJSON files at `data/processed/placements/<design>/final_seed<k>.json` and hand to Ragini for verification (R2.1). Record inference wall-clock per placement (E8).
### N2.4 — Large-chip research runs (the paper's large-chip claim; decided)
On a rented/large GPU (parent.md §10.2) run the frozen model end-to-end on `mgc_superblue12` and `mgc_superblue16_a` (held-out) — and `mgc_superblue11_a` (train chip, reported separately) — each with seeds 0–4 (and extended seeds if affordable). Record per run: GPU model/VRAM, peak memory, wall-clock, node count, steps, and the verification result from Ragini's R2.4. If a run does not fit even after the sparse backbone (N0.2), say exactly which chip, what memory it needed, and what would be required — a documented, measured limit, never a silent skip or subsample. Everything is disclosed (hardware included) in the results notes because the paper makes a large-chip claim.
### N3.1 (Phase 3, later) — evaluate the frozen model on the additional large real designs from Parth's P3.1, same recording rules.

### N2.3 — TECHNICAL.md amendments
Via PR approved by Ragini and Sachi: D1 (ISPD02 vs ISPD 2005), D4 (timing-slack pretraining), the final encoder/generator choices, the backbone architecture change (N0.2), and anything D2/D3/D11 decide. Add `shared/schemas/CHANGELOG.md` entries for any schema touch.

---

## Pitfalls already found in this codebase (do not rediscover them)
- GPU/device-mismatch bugs appeared in `sinusoidal_time_embedding`, `DEHNNEncoder.encode`, and `torch.Generator` (it must be created on `encoder_output.node_embeddings.device`). Any new module must follow the device of its inputs.
- An unbounded repulsion guidance produced NaN; guidance terms must be bounded. `_sample_with_retry` retries once with `seed+1`, then raises.
- Round-tripping frozen coordinates through normalisation is not bit-identical; `generate()` copies frozen entries verbatim — keep it that way.
- Real DEF data has coordinates slightly outside the die (e.g. ibm01 x = −0.33); targets are clipped to [0,1] in `target_tensor`.
- Windows silently swaps VRAM to shared memory instead of OOM-ing (the 150k "hang"); monitor GPU memory yourself.
- W&B API key and Groq key live in `.env` only; never commit.
