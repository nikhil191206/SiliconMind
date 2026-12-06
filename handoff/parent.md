# parent.md — SiliconMind: complete project context for every team member and every AI assistant

**Read this entire file before reading your personal file.** Your AI must treat this file as ground truth about the project. If this file and `Work_md/TECHNICAL.md` ever disagree, **TECHNICAL.md wins**, except for the final decisions D1–D13 in Section 9, which the project owner has decided and which are being written into TECHNICAL.md as amendments (until then, Section 9 prevails).

Repository: https://github.com/nikhil191206/SiliconMind.git (branch `main`)
Snapshot this file describes: commit `d3fcba6` ("Wire real LLM into fallback backend for RTL drafting and NL edit parsing"). Local repo was verified identical to `origin/main` (0 ahead / 0 behind). `pytest tests` at that commit: **171 passed, 1 skipped** in ~52 s (Python 3.12.7).

Files in this handoff folder (`handoff/`):

| File | Purpose |
|---|---|
| `parent.md` | This file. Shared facts, rules, contracts, current state, open decisions. |
| `work_distribution.md` | Who owns what, phases, gates, weightage. |
| `nikhil.md`, `ragini.md`, `sachi.md`, `parth.md` | Per-person, step-by-step task files. |

Give your AI: `parent.md` + `work_distribution.md` + **your own** person file + the GitHub link. Nothing else is required.

---

## 0. Non-negotiable project rules (violating any of these invalidates the project)

1. **Full scope, no toy versions.** The project is built at full TECHNICAL.md scope. Never reduce model size, data, seeds, designs, or benchmark scope silently to "make it work". If something truly cannot be done, write it down as an explicit gap in your result notes — do not paper over it.
2. **No synthetic data. No fabricated numbers.** Every netlist, placement, label and metric must come from the real sources in TECHNICAL.md §1.13 or from real tool runs on them. No Kaggle. No invented chips. No placeholder geometry presented as real. (Known violation to fix: Yosys parser hard-codes cell sizes — see Decision D9.)
3. **No silent fallbacks.** If a tool is missing, a checkpoint is absent, a verification step fails, or a model is untrained, the system must say so explicitly (typed error, or a clearly labelled status string such as `verification_status="unavailable: ..."`). Never substitute a different method and report it under the original name.
4. **Every reported metric must come from `legalize_and_score`** (via `shared/metrics/`). Nobody re-implements HPWL, congestion overflow, or legality counting. A result whose `legality_violations != 0`, or whose verification was unavailable, is **never** counted in a results table (TECHNICAL §7).
5. **Frozen means frozen.** In an edit regeneration, frozen nodes are excluded from the generative variable set and copied bit-identically. `DiffReport.unexpected_moves` must be empty; if not, it is a bug in the generator, filed immediately, and the result is excluded.
6. **Confidence < 0.6 or `UNCLEAR` ⇒ ask the user, never call the generator.**
7. **Visualization reads only verified Placement JSON; no generative image models, no stock chip photos.**
8. **Contracts change in TECHNICAL.md first**, then in code, with an entry in `shared/schemas/CHANGELOG.md`, and an updated mock in `shared/mocks/` in the same PR. Never change a schema silently in one person's code.
9. **Never commit secrets.** `.env` is gitignored and contains `WANDB_API_KEY` and `GROQ_API_KEY`. Each person creates their own `.env` locally. Never paste keys into code, issues, PRs, logs, or messages to an AI.
10. **Large-chip claim and disclosure.** The research claim (paper/resume) is that the system handles large chips (up to the ~10⁶-node `mgc_superblue*` designs and later additional large real designs). That claim is made **only** from measured runs on adequate GPUs (rented, see §10.2) with hardware, memory and wall-clock recorded. At the same time, **everywhere the system is shown** (README, paper, UI text, API errors, resume page) it must state plainly that the *free hosted demo* cannot serve large chips because they need a large GPU, and that large-chip results are precomputed/offline research runs. Never imply the hosted demo runs them; never subsample a large chip silently.
11. **Seeds:** project seeds are `[0, 1, 2, 3, 4]` (`config/shared_config.yaml → seeds.project_seeds`). Never change them once experiments begin. Minimum 5 seeds per configuration for any comparison.

---

## 1. What the project is

**SiliconMind**: given a synthesized netlist, produce a physically valid, optimized placement — the `(x, y)` of every macro / standard cell — using a generative deep-learning pipeline (flow matching primary, diffusion fallback), benchmarked honestly against classical (DREAMPlace) and RL (MaskPlace/EfficientPlace-style) placers, with a natural-language iterative-refinement loop ("move block X away from Y") that re-generates only the affected region, re-legalizes, and returns a quantitative diff report.

**Why generative, not RL (do not silently revert):** independent replications show simulated annealing beating RL placers; diffusion beats DREAMPlace; flow-matching beats diffusion/RL/DREAMPlace on multiple metrics and generates layouts in seconds zero-shot. **RL is a baseline only.**

### 1.1 Pipeline (TECHNICAL §1.2)

1. Netlist acquisition: expert uploads structural Verilog netlist or LEF/DEF; beginner describes a design → LLM drafts RTL → Yosys synthesizes.
2. Parse to **Circuit Graph JSON** (directed hypergraph). Only the intake parsers touch raw formats.
3. Encode (GCN / GAT / DE-HNN / DeepGate4; final system = DE-HNN hypergraph representation + DeepGate4 sparse-attention / sub-linear-memory technique).
4. Embeddings condition the flow-matching generator → Placement JSON (`is_legalized=false`).
5. `legalize_and_score` (DREAMPlace legalizer + OpenROAD congestion) → Placement JSON (`is_legalized=true`) + `MetricsObject`.
6. Render verified placement geometrically (Three.js frontend).
7. NL edit → LLM function-calling parse → `ConstraintObject`.
8. Constraint → freeze mask + guidance → generator regenerates only affected nodes.
9. Re-legalize, compute `DiffReport`, show user.
10. Final DEF export.

### 1.2 Core formulas (implemented once in `shared/metrics/`, imported everywhere)

```
HPWL(net)       = (max x_i − min x_i) + (max y_i − min y_i) over pins in the net;   total = Σ nets
overflow(g)     = max(0, routing_demand(g) − routing_capacity(g));                  total = Σ grid cells
legality        = #macro pairs with overlapping bboxes + #macros partly outside the die   (must be 0)
```
Convention fixed in `shared/metrics/geometry.py`: `(x, y)` is the **lower-left corner**; orientations `E/W/FE/FW` swap effective width/height.
Routing demand/capacity are **not** reimplemented — they come from OpenROAD's global-router estimate.

### 1.3 Evaluation protocol (TECHNICAL §1.9) — this is what "done" means

| # | Requirement |
|---|---|
| E1 | HPWL, congestion overflow, legality violations via §1.2 only |
| E2 | Every result reported against DREAMPlace **and** the RL baseline |
| E3 | Encoder comparison: GCN vs GAT vs DE-HNN vs DeepGate4 vs DE-HNN+DeepGate4 hybrid — generator, training chips and compute budget identical across all five |
| E4 | Generalization split fixed once in `config/shared_config.yaml → dataset_split` (never redefine per experiment) |
| E5 | ≥ 5 seeds per configuration; mean ± std; paired Wilcoxon (or paired t-test if explicitly configured) with p < 0.05 before any "better" claim (`modules/evaluation/stats.py::compare_methods`) |
| E6 | Drift benchmark: ≥ 10 sequential edit rounds; fraction of unfrozen-but-unrelated macros that moved > 0.01 die-normalized |
| E7 | LLM constraint accuracy: precision/recall on a labeled set of ≥ 100 (NL request → expected constraint) pairs, held out from any prompt iteration |
| E8 | Runtime/scalability: wall-clock inference vs chip size vs DREAMPlace and RL on identical hardware |

---

## 2. Tech stack (frozen — TECHNICAL §1.11)

Python 3.11.x (**machine currently runs 3.12.7 — re-verify, Decision D8**), PyTorch 2.x CUDA 12.1 build, PyTorch Geometric, custom PyTorch generator, Stable-Baselines3 (+ `sb3-contrib` MaskablePPO used in the RL script), Yosys, OpenROAD + DREAMPlace (Linux/WSL2/Docker only), LLM via OpenAI-compatible API (currently Groq `openai/gpt-oss-120b`, see §6.4), FastAPI, React + Three.js frontend, Weights & Biases (project `chip-placement-system`), `pip` + one `requirements.txt` per module.

Install (from `environment_setup.md`):
```bash
pip install -r requirements-shared.txt --index-url https://download.pytorch.org/whl/cu121
pip install -r modules/encoders/requirements.txt   # torch-geometric, scipy
pip install -r modules/generator/requirements.txt
pip install -r modules/evaluation/requirements.txt # stable-baselines3, gymnasium, scipy  (train_rl_baseline.py additionally needs sb3-contrib)
pip install -r modules/intake/requirements.txt     # openai
pip install -r modules/llm_interaction/requirements.txt
pip install -r backend/requirements.txt            # fastapi, uvicorn[standard], httpx, openai
pytest                                             # pyproject.toml sets pythonpath=["."]
```
Environment variables: `WANDB_API_KEY`, `GROQ_API_KEY` (or `OPENAI_API_KEY` / `LLM_API_KEY`) via `.env` at repo root (loaded by `import shared.env`); `DREAMPLACE_ROOT` (must contain `dreamplace/Placer.py`); `OPENROAD_BIN` (or `openroad` on PATH); `YOSYS_PATH` (or `yosys` on PATH).

Reference machine facts (Nikhil's laptop, which trained everything so far): Windows 11, **RTX 3050 6 GB**, Python 3.12.7 (Anaconda), Yosys at `C:\tmp\oss-cad-suite\bin\yosys`, no OpenROAD, no DREAMPlace. DREAMPlace/OpenROAD "do not build on Windows directly".

---

## 3. Repository map (what every folder is)

```
config/shared_config.yaml       single source of truth: seeds, split, paths, hyperparameter defaults, eval thresholds
data/raw/<source>/              real downloaded benchmarks (gitignored): ispd02, ispd2015, ariane_circuit_training,
                                macroplacement, circuitnet, asap7, corev
data/processed/<source>/*.json  Circuit Graph JSON cache (gitignored, always derivable): ispd02 (ibm01–18),
                                ispd2015 (16 designs), ariane_circuit_training/ariane.json   → 35 designs
data/processed/build_cache.py, compute_normalization_stats.py
shared/schemas/                 pydantic contracts (CircuitGraph, EncoderOutput, PlacementJSON, ConstraintObject,
                                DiffReport, MetricsObject, PretrainingGraph) + CHANGELOG.md
shared/metrics/                 hpwl.py, congestion.py, legality.py, geometry.py — THE only metric implementations
shared/mocks/                   mock generators for isolated testing
shared/llm_client.py            resolves Groq (preferred) or OpenAI client; shared/env.py loads .env
modules/encoders/               base.py (NetlistEncoder), gcn.py, gat.py, de_hnn.py, deepgate4.py, graph_utils.py,
                                positional_encoding.py, pretraining_model.py
modules/generator/              generator.py (PlacementGenerator), flow_matching.py, diffusion.py, network.py
                                (PlacementBackbone), guidance.py, freeze.py, training.py, checkpoint_io.py, types.py
modules/evaluation/             legalizer.py (legalize_and_score), dreamplace_runner.py, openroad_runner.py,
                                bookshelf_io.py, def_io.py, baselines.py, rl_env.py, packing.py, stats.py
modules/intake/                 yosys_synthesis.py, llm_rtl.py, parsers/{lefdef,circuitnet,protobuf}_parser.py
modules/llm_interaction/        constraint_parser.py, diff_report.py
backend/main.py                 REAL FastAPI backend (6 endpoints) — untrained-model caveat in §5
fallback/                       TEMPORARY demo server (classical placer); delete per FALLBACK.md §8 once real backend works
frontend/                       React + Three.js app (not distributed as work; consumes the API contracts below)
experiments/                    pretrain_encoder_circuitnet.py, train_generator.py, train_rl_baseline.py,
                                configs/ (EMPTY — must be filled), results/
tests/unit/<module>/, tests/integration/
Work_md/                        original spec & old docs: TECHNICAL.md (binding), INSTRUCTIONS.md, CONTRIBUTING.md,
                                HANDOFF_FOR_PERSON_D.md (stale), workDistribution.md (OLD 4-person split — superseded)
FALLBACK.md, FRONTEND_SPEC.md   demo-fallback documentation / frontend contract
```
"Person A/B/C/D" appearing in code comments, NOTES.md files and TECHNICAL.md are **legacy ownership labels** of the original split (A encoders, B generator, C verification, D LLM/intake). They are **not** the new assignment. New assignment = Nikhil / Ragini / Sachi / Parth (see `work_distribution.md`). Git history: Nikhil and Ragini wrote most code; Parth has 1 commit; `ssdhoka06` also appears in history (merged PRs #1, #5, generator branch).

---

## 4. Exact data contracts (copy-exact; field names must never be renamed)

### 4.1 Circuit Graph JSON — `shared/schemas/circuit_graph.py`
```
CircuitGraph{ design_name:str, nodes:[CircuitNode], hyperedges:[CircuitHyperedge], die:Die }
CircuitNode{ node_id:int>=0 (0-indexed, contiguous), type:"MACRO"|"STD_CELL", width:float>0, height:float>0, pin_count:int>=0 }
CircuitHyperedge{ net_id:int>=0 (0-indexed, contiguous), driver_node:Optional[int], sink_nodes:[int] }
Die{ width:float>0, height:float>0 }
```
Validator: node_ids == range(N); net_ids == range(M); every driver/sink id must exist. Properties `num_nodes`, `num_hyperedges`.

### 4.2 Encoder output — `shared/schemas/encoder_output.py`
`EncoderOutput{ node_embeddings: Tensor[N, 256], global_embedding: Tensor[512], node_id_order: List[int] }`, `D_NODE=256`, `D_GLOBAL=512` (**frozen** since encoder training started). Row count must equal `len(node_id_order)`, and `node_id_order` must equal `[n.node_id for n in graph.nodes]`.
Encoder interface: `class NetlistEncoder(ABC): def encode(self, graph: CircuitGraph) -> EncoderOutput` — must not mutate the graph.

### 4.3 Placement JSON — `shared/schemas/placement.py`
```
PlacementJSON{ design_name:str, placements:[PlacementEntry], generation_metadata:GenerationMetadata }
PlacementEntry{ node_id:int, x:float, y:float, orientation: N|S|E|W|FN|FS|FE|FW }
GenerationMetadata{ model_variant:str, seed:int, is_legalized:bool=False }
```
Generator output uses `orientation = N` for generated nodes, normalized coords in [0,1] scaled by die, clamped.

### 4.4 Constraint — `shared/schemas/constraint.py`
```
ConstraintObject{ constraint_id:str(uuid4 default), source_request:str, frozen_node_ids:[int], affected_node_ids:[int],
  constraint_type: MOVE_AWAY_FROM|MOVE_TOWARD|FORBID_ADJACENT|FORBID_REGION|PREFER_REGION|UNCLEAR,
  reference: ConstraintReference{ type: NODE|REGION|EDGE, value: int | RegionBoundingBox{x_min,y_min,x_max,y_max} },
  strength: HARD|SOFT, confidence: float in [0,1] }
requires_clarification() := constraint_type == UNCLEAR or confidence < 0.6
```
`frozen_node_ids` = complement of `affected_node_ids`. A second node mentioned only as the reference point stays frozen (fixed bug).

### 4.5 Metrics — `shared/schemas/metrics.py`
`MetricsObject{ hpwl>=0, congestion_overflow>=0, legality_violations:int>=0 (must be 0), runtime_seconds>=0 }`

### 4.6 Diff report — `shared/schemas/diff_report.py`
`DiffReport{ constraint_id, moved_nodes:[MovedNode{node_id,delta_x,delta_y}], unexpected_moves:[int] (MUST be empty), hpwl_delta:float, congestion_delta:float }`

### 4.7 Function signatures (as implemented — amended 2026-09-18 to carry `graph`)
```python
# modules/generator/generator.py
PlacementGenerator(strategy: Optional[GenerationStrategy] = None)   # default FlowMatchingGenerationStrategy()
PlacementGenerator.generate(encoder_output, graph, frozen_placements: Optional[List[FrozenNode]]=None,
                            guidance_terms: Optional[GuidanceConfig]=None, seed: int=0) -> PlacementJSON
#   validates NaN/Inf, retries once with seed+1, then raises GenerationProducedInvalidCoordinatesError
# modules/evaluation/legalizer.py
legalize_and_score(placement: PlacementJSON, graph: CircuitGraph, work_dir: Optional[Path]=None) -> Tuple[PlacementJSON, MetricsObject]
# modules/evaluation/baselines.py
run_dreamplace_baseline(graph, work_dir: Optional[Path]=None) -> PlacementJSON
run_rl_baseline(graph, checkpoint_path: str, grid_size: int=32, seed: int=0) -> PlacementJSON
# modules/evaluation/stats.py
compare_methods(results_a: List[float], results_b: List[float], ...) -> StatTestResult   # Wilcoxon default
# modules/llm_interaction/
parse_constraint(nl_text, current_placement, ...) -> ConstraintObject         # constraint_parser.py:141
generate_diff_report(before, after, constraint, metrics_before, metrics_after) -> DiffReport   # diff_report.py:17
format_diff_summary(diff_report, constraint) -> str
# modules/intake/
synthesize_from_description(description, template=None, ...) -> str           # llm_rtl.py:100
run_yosys_synthesis(...) -> CircuitGraph ; parse_yosys_json(...) -> CircuitGraph   # yosys_synthesis.py
lefdef_to_circuit_graph(lef_path|[lef_paths], def_path) -> CircuitGraph
lefdef_to_real_placement(def_path) -> PlacementJSON ; def_has_real_reference_placement(def_path, min_placed_fraction=0.99) -> bool
parse_protobuf_netlist(pb_path, design_name=None) -> CircuitGraph ; parse_circuitnet_design(design_dir) -> (PretrainingGraph, dict)
# modules/generator/freeze.py
build_frozen_mask(num_nodes, node_id_to_index, die, frozen_placements) ; constraint_to_generation_inputs(constraint, current_placement, graph, ...)
#   raises ConstraintRequiresClarificationError if constraint.requires_clarification()
# modules/generator/checkpoint_io.py
load_trained_pipeline(checkpoint_path, device="cpu") -> (DEHNNEncoder, PlacementGenerator, metadata) ; try_load_trained_pipeline(...) -> Optional[...]
```
Typed "tool missing" errors: `DreamplaceNotInstalledError`, `DreamplaceRunError`, `OpenroadNotInstalledError`, `OpenroadRunError`, `YosysNotInstalledError`, `YosysSynthesisError`, `LLMConfigurationError`, `RTLValidationError`, `NoLLMCredentialsError`, `GeneratorCheckpointNotFoundError`.

### 4.8 Backend API (`backend/main.py`, FastAPI, CORS `*`) — frontend depends on these exact shapes
| Method + path | Request | Response |
|---|---|---|
| `GET /health` | — | status + checkpoint info (reports untrained honestly) |
| `POST /api/intake/draft-rtl` | `{description, template?, api_key?}` | `{rtl_code}` |
| `POST /api/intake/synthesize` | `{rtl_code? | rtl_path? | yosys_json_data?, design_name?}` | `CircuitGraph` |
| `POST /api/placement/generate` | `{graph:CircuitGraph, seed:int=0}` | `{placement, metrics:Optional, verification_status:str}` |
| `POST /api/placement/edit` | `{graph, previous_placement, instruction, seed=0, api_key?}` | `{requires_clarification, clarification_message?, constraint?, new_placement?, metrics_before?, metrics_after?, verification_status?, diff_report?, diff_summary?}` |
| `POST /api/placement/diff` | `{before_placement, after_placement, constraint, metrics_before?, metrics_after?}` | `DiffReport` |

`verification_status == "verified"` ⇒ real metrics present; `"unavailable: ..."` ⇒ placement still `is_legalized=false`, **never final**. The fallback server (`fallback/server.py`) mirrors these plus `/api/fallback/*`. **There is no DEF export endpoint yet.**

### 4.9 Result-record contract (NEW — all result-producing work must use this so aggregation is mechanical)
One JSON file per (method, design, seed):
`experiments/results/<experiment_name>/result_<design_name>_seed<seed>.json`, with `experiment_name = <module>_<model_variant>_<chip_name>_seed<seed>` (TECHNICAL §5.1; example `encoder_de-hnn_ariane_seed3`; keep literal hyphens/underscores as in the spec examples).
```json
{
  "experiment_name": "str", "module": "encoder|generator|evaluation|llm|backend",
  "method": "dreamplace|rl_maskableppo|sa_tilos|gen_gcn|gen_gat|gen_dehnn|gen_deepgate4|gen_hybrid|gen_diffusion|...",
  "design_name": "str", "split": "train|test|macro|supplementary", "seed": 0,
  "hpwl": 0.0, "congestion_overflow": 0.0, "legality_violations": 0, "runtime_seconds": 0.0,
  "verification_status": "verified",
  "model_variant": "str", "sampling_steps": 50, "checkpoint_path": "str|null", "checkpoint_sha256": "str|null",
  "git_commit": "str", "wandb_run_id": "str|null", "hardware": "str", "notes": "str"
}
```
Rows with `verification_status != "verified"` or `legality_violations != 0` are kept on disk (audit trail) but excluded from tables by the aggregator.
Placement artifacts exchanged between people: `data/processed/placements/<design_name>/<source>_seed<k>.json` (PlacementJSON, `is_legalized=true`, legality 0). Large files are shared via the team's agreed storage (Decision D5: Hugging Face dataset, §10), never committed to git.

---

## 5. Current state (exactly what exists vs what is missing)

### 5.1 Done and working
- Schemas, mocks, shared config (35-design split, normalization stats from 30 train designs / 3,105,088 real nodes).
- Encoders GCN, GAT, DE-HNN, DeepGate4 implemented and unit-tested; each pretrained on CircuitNet (timing-slack proxy task) → checkpoints `experiments/results/pretrain_{gcn,gat,de_hnn,deepgate4}_circuitnet_seed0/checkpoint.pt` (log: `experiments/results/pretrain_circuitnet_full.log`; W&B entity visible in the log).
- Generator: flow matching + diffusion strategies, freeze enforcement bit-identical (unit-tested), guidance terms (legality, wirelength, congestion, spatial with bounded repulsion), NaN retry, `Trainer`, `checkpoint_io`. Backbone = 4-layer, 8-head, hidden-256 full self-attention (`PlacementBackbone`); auto gradient checkpointing above 80,000 nodes.
- Verification code: Bookshelf/DEF I/O, DREAMPlace + OpenROAD runner wrappers, `legalize_and_score` orchestration (tested with injected fakes; DREAMPlace has been run for real at least once — commit `9cbabf6` fixed two Bookshelf bugs found that way), RL env (`MacroPlacementEnv`, macros only), `compare_methods`.
- RL: `experiments/train_rl_baseline.py` (MaskablePPO + ActionMasker + VecNormalize). Results folder has a MaskablePPO checkpoint at 500,000 steps on Ariane (`checkpoint_500000.zip`, `vecnormalize_500000.pkl`); the plain-PPO run folder has only TensorBoard logs.
- Intake/LLM: real Yosys wrapper, LLM RTL drafting, LLM constraint parser (+ deterministic heuristic fallback used only when no key — see §0 rule 3 caution), diff report, LEF/DEF + protobuf + CircuitNet parsers. Backend with 6 endpoints. Frontend (landing + 4-step workspace) and a temporary fallback server.
- `.gitignore`d: `.env`, `wandb/`, `data/raw`, `data/processed` JSON.

### 5.2 NOT done / known problems (this is the remaining project)
1. **The generator has never been trained.** `experiments/results/train_generator_dehnn_flowmatching_seed0/` is empty. Training script covers only ibm01–ibm12, uses a **frozen randomly-initialised** DE-HNN, **does not load the CircuitNet-pretrained encoder weights**, trains one whole design per optimizer step. Backend therefore serves noise from an untrained network (it says so in `/health` and `model_variant`).
2. **NO design in the benchmark set has a usable reference placement (found and verified 2026-12).** The ISPD02 DEFs mark every standard cell `PLACED ( 0 0 )` (ibm01: 12,506 of 12,752 components at the origin; ibm12: 70,439 of 71,076; ibm16: 182,980 of 183,484; only the FIXED I/O pins have real coordinates) — so the "real reference placements" earlier docs and `train_generator.py` relied on are all-zero for ~98% of nodes. ISPD2015 floorplan DEFs are UNPLACED. `def_has_real_reference_placement` used to accept the ISPD02 files (it counted `PLACED (0 0)` as placed) and **has been fixed** (it now also requires spread-out positions; `tests/unit/intake/test_lefdef_parser.py`), so `train_generator.py` now refuses to run on them instead of silently training on zeros. **All supervised targets must be generated by a real placer (DREAMPlace) — Decision D14.**
3. **Scalability:** full O(N²) attention. Measured on RTX 3050 6 GB: 12,752 nodes 2.5 s; 30k 13.1 s; 70k 71 s / 5.5 GB; 150k hangs without checkpointing. About half of `train_chips` exceed 70k nodes; `mgc_superblue11_a` has 925,010 nodes. A real sparse/hierarchical attention architecture change is open.
4. **DE-HNN + DeepGate4 hybrid does not exist** in the code (no "hybrid" anywhere in `modules/encoders/`). The 5-way encoder comparison has never been run; encoders were only compared at the pretraining level.
5. **DREAMPlace and OpenROAD are not installed here.** `legalize_and_score` calls the congestion estimate unconditionally, so on this machine it raises; the backend catches that and returns `verification_status="unavailable: ..."` for every placement. Congestion needs a real tech LEF (routing layers/track pitch); Circuit Graph JSON has none. Runner config keys / Tcl are written from public docs and **never run against OpenROAD**.
6. **No real baselines on the benchmark set:** RL only on Ariane; no DREAMPlace results; no TILOS simulated-annealing cross-check; no runtime/scalability benchmark.
7. **Yosys parser uses hard-coded geometry** (`yosys_synthesis.py` lines ~116–117: macro 100×100, std cell 10×10; die size from a parameter) — synthetic geometry, violates §0 rule 2.
8. **No 100-pair labeled LLM test set** (only `test_constraint_parser.py`, 77 lines, plus a live-LLM test). No drift benchmark. No generalization harness. No results aggregation.
9. **No DEF export endpoint** (`modules/evaluation/def_io.py::write_def` exists). Frontend still talks to mock/fallback in practice.
10. `experiments/configs/` is empty although §5.1/§1.9 require a config per run. README/HANDOFF docs are stale (do not rely on their test counts).
11. **Legality metric is vacuous on std-cell-only designs** (Decision D11): `compute_legality_violations` only looks at `MACRO` nodes.
12. CircuitNet pretraining target is **timing slack**, not congestion/wirelength (CircuitNet public release has no physical geometry) — a documented deviation from TECHNICAL §1.14.2 (Decision D4).

---

## 6. Facts every contributor/AI must know before touching code

### 6.1 Data
35 real cached designs in `data/processed/`: ISPD02 `ibm01`–`ibm18` (ibm01 = 12,752 nodes; ibm01–12 range 12,752–71,076; ibm13–16 up to ~183k), 16 ISPD2015 `mgc_*` designs (standard-cell-only), and Ariane (133 macros, zero std cells).
`dataset_split` (fixed): **train** = ibm01–ibm16 + `mgc_des_perf_1/a/b`, `mgc_edit_dist_a`, `mgc_fft_1/2/a/b`, `mgc_matrix_mult_1/a/b`, `mgc_pci_bridge32_a/b`, `mgc_superblue11_a` (30). **test** = `ibm17, ibm18, mgc_superblue12, mgc_superblue16_a` (held out on size). **macro_designs** = `ariane` (separate; never in train/test).
Rebuild cache: `python data/processed/build_cache.py`; if `train_chips` changes, re-run `compute_normalization_stats.py` and update `encoder_defaults.node_feature_normalization`.
Raw sources and fetch commands: `data/README.md` and TECHNICAL §1.13 (ISPD2005/ISPD02, ISPD2015, Ariane via circuit_training, TILOS MacroPlacement, CircuitNet N45 v3.0 on Hugging Face, ASAP7, OpenHW CORE-V). `data/raw/` currently holds all seven on Nikhil's machine; other machines must download their own copy (they are large and gitignored).

### 6.2 Training/checkpoint specifics
- Generator checkpoint expected at `experiments/results/train_generator_dehnn_flowmatching_seed0/checkpoint.pt` with keys `backbone_state_dict, encoder_state_dict, encoder_type ("DEHNNEncoder"), train_designs, epochs_completed, epochs_target, train_loss, seed`. The encoder weights **must** be saved with the generator (they are what the generator was trained against). `backend/main.py` loads this path at import time.
- Defaults: generator Adam lr `1e-4` in the script (`1e-3` cosine in `shared_config.yaml → generator_defaults.optimizer`; reconcile and log); flow matching linear path, 50 ODE steps; diffusion fallback 1000 train steps + DDIM inference; guidance weights legality/wirelength/congestion 1.0 each (ablate).
- Encoder defaults: GCN/GAT 3 layers, hidden 256, ReLU, dropout 0.1; DE-HNN 2 rounds, hidden 256, `attention_weighted_sum`; DeepGate4 sparse `TransformerConv` (3 layers, 4 heads), global+local structural PE, `HistoricalEmbeddingCache` (simplified GNNAutoScale-style); Adam 1e-3 cosine.
- CLI: `python -m experiments.pretrain_encoder_circuitnet --encoder {gcn,gat,de_hnn,deepgate4,all} --epochs 50 --max-designs 2004 --device cuda [--no-wandb]`; `python -m experiments.train_generator --epochs 200 --lr 1e-4 --device cuda --checkpoint-every 5 [--no-wandb]`; `python -m experiments.train_rl_baseline --design ariane --timesteps 200000 --grid-size 64 --seed 0 --overlap-penalty 50 [--no-wandb]`.

### 6.3 Verification specifics
`legalize_and_score` = write Bookshelf (`write_bookshelf`) → DREAMPlace with `global_place_flag=0, legalize_flag=1, detailed_place_flag=1, random_seed=<placement seed>` → read `.pl` → write DEF → OpenROAD congestion estimate (needs tech LEF) → three metrics from `shared/metrics/`. `run_dreamplace_baseline` uses `grid_pack` as DREAMPlace's required initial placement. `MacroPlacementEnv` places **macros only**; `run_rl_baseline` fills std cells with `grid_pack` (so RL is degenerate on std-cell-only designs — Decision D2).

### 6.4 LLM
`shared/llm_client.py` prefers `GROQ_API_KEY` against `https://api.groq.com/openai/v1` with model **`openai/gpt-oss-120b`** (verified live; `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` are deprecated). Without any key, `parse_constraint` and `synthesize_from_description` use deterministic offline paths (tests clear keys on purpose; `test_constraint_parser_live_llm.py` is skipped when no key). Live-model classification of borderline phrasing varies run-to-run even at temperature 0 — evaluate statistically, never with single-call asserts.

---

## 7. Collaboration protocol

- **Branches:** `<initial>/<short-feature>`: `n/`, `r/`, `s/`, `p/`. Self-merge when `pytest` for your module passes. A PR touching `shared/schemas/`, `shared/metrics/` or `Work_md/TECHNICAL.md` needs review from the adjacent owner(s) listed in `work_distribution.md` §6.
- **Ownership:** edit only your task's files. Need a change in someone else's file ⇒ open a PR and request their review; do not push across boundaries.
- **Tests:** every new behaviour gets a test in `tests/unit/<module>/`; cross-module in `tests/integration/`. Run `pytest` fully before merging; report the real pass/fail counts, never "should pass".
- **Experiments:** log to W&B project `chip-placement-system` with tags (module, model variant); save results per §4.9; fill `experiments/configs/<experiment_name>.yaml` for each run (hyperparameters, seeds, steps, designs, hardware, git commit).
- **Reporting honestly:** failed runs, unverified placements and negative results are recorded, not deleted.
- **Done-ness:** a task is done only when its acceptance criteria in your person file are met *and demonstrated with command output*.

---

## 8. Phases, gates and who is blocked by whom (summary — details in `work_distribution.md`)

- **Phase 0 (foundations — all executed by Nikhil; owner decision 2026-12, Ragini starts at Phase 1):** Ragini builds real verification (DREAMPlace, OpenROAD, congestion); Nikhil gets the first real trained generator and fixes scalability. Neither depends on the other in Phase 0.
- **Phase 1 (build and measure):** Nikhil models/encoders; Ragini baselines/benchmarks and DREAMPlace-generated training placements; Sachi LLM evaluation, drift/generalization harnesses, real backend; Parth supplementary work.
- **Phase 2 (freeze, final runs, integration):** model freeze → final held-out runs → drift + LLM final numbers → end-to-end system → fallback removal → experiment records.
- **Parth's outputs are never inputs to anyone's critical path.** If a Parth deliverable is late, nobody waits; Sachi's takeover rule (Section 5 of `sachi.md`) covers the one item (D9) needed for the final system.

**The project is NOT finished. The remaining work is Phase 0, Phase 1 and Phase 2 in `work_distribution.md`.**

---

## 9. Decisions (ALL DECIDED by the project owner, 2026-12). Governing principle: **choose whatever gives the best final result; time and complexity are not factors.**

| ID | Decision (final) | What it means in practice | Owner |
|---|---|---|---|
| D1 | Keep ISPD02 (IBM-MS) + ISPD2015 data; amend TECHNICAL §1.13/§1.15/§1.16 | Nikhil PRs the amendment (N2.3, earlier if convenient); Ragini + Sachi approve | Nikhil |
| D2 | **Option A + macro designs:** a full Circuit-Training/MaskPlace-style RL baseline for standard-cell designs (cluster cells with a real hypergraph partitioner, RL places clusters/macros, remainder placed by DREAMPlace-style force-directed/legalization) **and** the macro-design runs (Ariane, BlackParrot, MemPool). RL appears in every comparison table; no "not applicable" cells | See `ragini.md` R1.2 | Ragini |
| D3 | Congestion is **measured wherever a real routing technology LEF exists** (ISPD2015 tech.lef, ASAP7 for ASAP7 designs, and any real layer data found in the IBM LEFs) and reported "not measured" (never 0, never invented) where none exists | `ragini.md` R0.3 | Ragini |
| D4 | Keep CircuitNet timing-slack pretraining; report as documented deviation | `nikhil.md` N1.1 | Nikhil |
| D5 | **Hugging Face dataset repo** is the shared storage for all large artifacts. Use `tools/hf_sync.py` (see §10) | Every checkpoint/placement upload records sha256 | all |
| D6 | **Compute plan in §10.2:** free GPU tiers for development, cheap rented GPU for heavy final runs. All training must be resumable and checkpoint to Hugging Face | `nikhil.md` N0.0/N0.4 | Nikhil |
| D7 | (superseded by D14) | — | — |
| D14 | **All training targets for every train chip (ibm01–16 and ISPD2015) are real DREAMPlace placements** (verified legal under the all-node metric), labelled as such; benchmark DEFs/Bookshelf files carry no usable placement. Ragini's DREAMPlace runs on the train chips are therefore on the critical path of the first real training run — smallest chips first (ibm01–ibm04), then the rest. Nikhil develops and smoke-tests everything else meanwhile | `ragini.md` R0.5, `nikhil.md` N0.3–N0.4 | Ragini → Nikhil |
| D8 | Test on Python 3.11 and document differences | N0.1 | Nikhil |
| D9 | Real-geometry Yosys parser (ASAP7); Sachi takes over automatically at Phase 2 start if not delivered | `parth.md` P1.1, `sachi.md` takeover rule | Parth / Sachi |
| D10 | Legacy "Person A–D" labels stay in code; handoff supersedes | — | — |
| D11 | **Option A:** legality counts overlap + out-of-die for **all placeable nodes**, spatial-grid implementation; macro-only count kept as a separate field | `ragini.md` R0.5b | Ragini |
| D12 | **Pair across seeds × chips** (≥ 20 pairs per comparison) and run the headline comparisons on 10 seeds (`seeds.project_seeds` 0–4 + `seeds.extended_seeds` 5–9 in the config). Amend §1.9.5 wording (5-seed minimum stays) | `sachi.md` S1.4, `nikhil.md` N2.2 | Sachi |
| D13 | `.gitignore` now tracks `result_*.json` and `_tables/*` | done | — |

Deadline: **ignored on purpose.** Nobody trims scope, seeds, designs or epochs to hit a date.

---

## 10. Shared storage and compute

### 10.1 Hugging Face dataset repo (D5)
1. One person (Nikhil) creates a **private dataset repo** on huggingface.co (e.g. `<username>/siliconmind-artifacts`) and invites the other three as write collaborators; everyone creates their own access token with write scope.
2. Each person puts `HF_TOKEN=...` and `HF_REPO_ID=<username>/siliconmind-artifacts` into their local `.env` (never committed) and `pip install huggingface_hub`.
3. Repo layout mirrors this repository's relative paths: `experiments/results/<experiment_name>/checkpoint.pt`, `data/processed/placements/<design>/<source>_seed<k>.json`, `data/raw/...` archives if wanted.
4. `python tools/hf_sync.py upload <relative_path> ...`, `... download <relative_path> ...`, `... list [prefix]`. Uploads print sha256; write it into the result records / `checkpoint_sha256`. (The script compiles and refuses to run without `HF_TOKEN`/`HF_REPO_ID`; it has not yet been exercised against the real Hub.)
5. Small result records (`result_*.json`, `_tables/*`) stay in git; everything else big goes to HF.

### 10.2 Compute plan (D6) — information gathered 2026-12 from third-party summaries; **figures vary between sources, verify each on the provider's own page before relying on it**
Local: RTX 3050 6 GB — fine for development and for chips up to roughly 70k nodes with the current backbone, not for the largest chips.

| Tier | Option | What it gives | Caveats |
|---|---|---|---|
| Free | **Kaggle Notebooks** | commonly quoted ~30 GPU-hours/week (T4 ×2 or P100), sessions ≈ 9–12 h | quota/session length differ between sources; data must be pulled from HF each session; ephemeral disk. (Kaggle *datasets* are banned by project rule; Kaggle *compute* is fine as long as the data still comes from the real sources.) |
| Free | **Google Colab (free)** | T4, sessions up to ~12 h | explicitly "not guaranteed, not unlimited"; throttled; disconnects. Colab Pro for Education free offer reportedly no longer open to new sign-ups |
| Free | **Lightning AI free tier** | monthly free credits (sources quote 15 credits ≈ 22 T4-hours to 80 GPU-hours) | sources disagree; phone verification |
| Free credits | **GitHub Student Developer Pack** (Azure $100, DigitalOcean credits) | credits for cloud VMs | Azure-for-Students GPU quota is often unavailable; activation problems are widely reported; check eligibility with your college email |
| Cheap paid | **RunPod / Vast.ai** | RTX 4090 24 GB ≈ $0.14–0.74/h; A100 80 GB ≈ $1.2–2.2/h (marketplace prices move hourly; community hosts can be unreliable) | pay-per-use; a 100-hour A100 budget ≈ $120–220 |

**Recommended use:** free tiers (Kaggle first, Colab/Lightning as backup) for development, 5-seed ablations on small/medium chips and baselines; **rent a 24–80 GB GPU for the heavy runs** (largest chips such as `mgc_superblue*`, the 5 encoder × 5-10 seed comparison on big designs, final test-chip generation). This is the plan that serves "best result, cost not a blocker"; if the budget is a problem, the largest chips become an explicit documented gap — never silently subsampled.
**Mandatory engineering consequences (apply to every training script):** resumable (`--resume`), checkpoint every N steps *and upload each checkpoint to Hugging Face* (sessions die), seeds and data order deterministic, `git commit` + `torch`/CUDA versions logged in every result, and installs scripted so a fresh Kaggle/Colab VM reaches a working state with one command (Nikhil provides `tools/bootstrap_gpu_vm.sh`, see N0.0).

---

## 11. Information only humans can provide (AIs cannot access these)

API keys (Groq, W&B, optionally OpenAI), Hugging Face account/token and invitations to the dataset repo, W&B project invitations, Hugging Face access for CircuitNet, paying for rented GPUs (or approving their use), verifying student-pack credits with college email, physically starting multi-hour jobs and keeping Kaggle/Colab sessions alive. Each personal file lists exactly what that person must supply.

---

## 12. Serving tiers and deployment (decided: research tier 3 is real; deployment is LATER)

- **Local first.** The live backend (`uvicorn backend.main:app --port 8000`) + frontend (`?backend=live`) is tested on the owner's PC for small chips *before any deployment*. Deployment work (S3.1) starts only after Gate G2.
- **Tier 1 — static precomputed gallery** (free static host): real, verified results of the frozen model, labelled "precomputed".
- **Tier 2 — live backend for small chips** on a free CPU host (candidates: Hugging Face Space, own tunnel; verify current free-tier terms at deployment time — they change). Cold starts expected. Size limit is set from the measured scalability benchmark (R1.4), not guessed.
- **Tier 3 — large chips: research runs, offline.** Run on rented/larger GPUs for the paper (superblue chips and the extra large designs below). The hosted demo answers a too-large upload with an explicit HTTP 413 message ("too large for this free deployment; large chips need a large GPU — see precomputed results / run the notebook"), never a silent substitute.
- **Extra large designs (later, "Phase 3").** 3–4 additional **real** large designs are to be built later (real open RTL such as OpenHW CORE-V / CVA6 synthesized with the real ASAP7 flow of `parth.md` P1.1), purely to strengthen the large-chip story. They are supplementary evidence, never replace `dataset_split`, and the large-chip claim already stands on the existing real `mgc_superblue*` designs without them.
