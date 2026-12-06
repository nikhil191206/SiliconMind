# work_distribution.md — who does what, in what order

Read `parent.md` first. This file is the agreed split. Per-person step-by-step detail lives in `nikhil.md`, `ragini.md`, `sachi.md`, `parth.md`.

**Not distributed (by decision): frontend design/polish, CI/CD, documentation writing.** Only work that decides whether the project's claims hold is assigned.

> **Owner decision (2026-12): Ragini is not doing Phase 0. Nikhil executes both his N0.x and Ragini's R0.x tasks** (Ubuntu 22.04/WSL2 on the G: drive, GPU visible). Ragini's Phase 1 and 2 tasks are unchanged and she receives the built toolchain from Nikhil. In practice the weightage shifts toward Nikhil during Phase 0.

## 1. Weightage and principles

| Person | Weight | Character of work |
|---|---|---|
| Nikhil | ~32% | Model engine: scalable generator, trained encoders, hybrid encoder, ablations, final model freeze |
| Ragini | ~32% | Ground truth: real DREAMPlace/OpenROAD verification, congestion, baselines, benchmarks |
| Sachi | ~28% | Evidence and system: LLM evaluation, drift/generalization harnesses, statistics, real backend, end-to-end |
| Parth | ~8% | Supplementary only; **no one depends on him** |

Principles:
1. Phase 0 (blocking foundations) goes only to Nikhil and Ragini. They are independent except for one verified coupling (D14): Nikhil's first full training needs Ragini's DREAMPlace placements, because no benchmark ships a usable placement. Ragini delivers smallest chips first so Nikhil is never idle.
2. Sachi has no Phase 0 task and no dependency on Parth. Nikhil and Ragini have none either.
3. Anything Parth produces is *supplementary*. If it arrives late or never, the final results are still complete and valid — except D9 (Yosys geometry), which Sachi takes over automatically at Gate G2 (rule in `sachi.md` §5).
4. This is **not** the final work: Phase 2 (freeze + final runs + integration) is mandatory and begins only after Gate G1.

## 2. Phases at a glance

```
PHASE 0  (owner decision: ALL Phase 0 is executed by Nikhil, incl. Ragini's R0.x; Ragini starts at Phase 1)   → Gate G0
   Nikhil : N0.1–N0.4  scalable generator + first REAL trained checkpoint on ibm01–ibm16
   Ragini : R0.1–R0.5  DREAMPlace + OpenROAD working, real legalize_and_score, congestion path,
                       first real DREAMPlace placements incl. ISPD2015 targets
PHASE 1  (all four, parallel)                              → Gate G1
   Nikhil : N1.1–N1.6  hybrid encoder, pretrained-weight fine-tune, 5-way × 5-seed comparison,
                       train on ISPD2015 targets, flow vs diffusion, guidance/ODE ablations
   Ragini : R1.1–R1.6  baselines on all chips × 5 seeds, RL decision/impl, TILOS SA cross-check,
                       runtime/scalability benchmark, unified evaluator
   Sachi  : S1.1–S1.6  ≥100 labeled LLM set + P/R, drift harness, generalization harness,
                       aggregation + stats pipeline, real backend + DEF export, LLM model selection
   Parth  : P1.1–P1.4  CORE-V real netlists via Yosys, real-geometry Yosys parser (D9),
                       beginner-path stress test, supplementary RL seeds
PHASE 2  (convergence)                                     → Gate G2 → DONE
   N2.x model freeze + final generation on test chips
   R2.x final legalization/scoring + baselines on test chips + scalability on final model
   S2.x final drift, final LLM P/R, E2E system, fallback removal, failure-mode tests, results tables
   P2.x supplementary table inputs (optional)
PHASE 3  (later; starts only after Gate G2; none of it blocks G2)
   S3.1  Deployment (tier 1 static gallery + tier 2 live backend), after local testing
   P3.1  3–4 additional large real designs (real RTL → real ASAP7 flow)  [Parth builds netlists; Nikhil/Ragini evaluate when available]
   N3.1 / R3.1  large-chip evaluation of the frozen model on the new designs (rented GPU)
```

**Large-chip research requirement (decided):** the paper claims large-chip capability, backed by measured runs on `mgc_superblue12`, `mgc_superblue16_a` (held-out, ~10⁶ nodes) and `mgc_superblue11_a` (train) on adequate GPUs, with every figure disclosed (hardware, memory, time). The free hosted demo cannot serve them and says so everywhere (parent.md §0 rule 10, §12).

## 3. Dependency table (every cross-person edge in the whole project)

| Consumer | Needs | From | When | If it is late |
|---|---|---|---|---|
| **Nikhil N0.4 (first real training) — D14** | DREAMPlace placements for the train chips, **smallest first** (ibm01–ibm04 first, then ibm05–16, then ISPD2015) — no benchmark ships a usable placement | Ragini R0.5 | Gate G0 | Nikhil builds the sparse backbone, v2 trainer, HF/bootstrap tooling, and smoke-tests on whatever chips are delivered; **the first full real training starts when ibm01–ibm04 land** and widens as more arrive. This is the one Phase 0 coupling |
| Nikhil N1.3 (ISPD2015 train chips) | DREAMPlace placements for the 12 ISPD2015 train chips (+ superblue11_a) | Ragini R0.5 | Gate G0 | Continue on ibm01–16 |
| Nikhil N1.5/N1.6 (guidance tuning with congestion) | working congestion in `legalize_and_score` | Ragini R0.3/R0.4 | Gate G0 | Tune HPWL+legality first (real formulas, no external tools); congestion weight tuned after |
| Nikhil N1.4 (augmentation) | multi-seed DREAMPlace placements per chip | Ragini R1.1 | Phase 1 | Train without augmentation, then add and re-run |
| Sachi S1.2 (drift harness) | any checkpoint from `train_generator`; later legalizer | Nikhil N0.4; Ragini R0.4 | harness built now, validated with whatever exists | Harness records `verification_status`; unverified rows flagged, never counted |
| Sachi S1.5 (real backend) | trained checkpoint | Nikhil N0.4 | Gate G0 | Backend already loads checkpoint at import and reports untrained honestly |
| Sachi S1.4 (aggregation) | result records in §4.9 format | Nikhil, Ragini | Phase 1/2 | Builds and tests on the records that exist (Ariane RL etc.) |
| Ragini R1.4 (scalability) | a generator checkpoint | Nikhil N0.4 | Gate G0 | Uses latest checkpoint; re-runs at freeze |
| Phase 2 final runs | frozen model | Nikhil N2.1 | start of Phase 2 | Phase 2 cannot start without it — it is the one hard gate |
| **Anyone** | **anything from Parth** | — | — | **Never required** |

## 4. Gates (nobody crosses a gate on "it should work"; each gate has proof)

**G0 (end of Phase 0)** — proof required, pasted in the PR description:
- Ragini: `legalize_and_score` run on ibm01 and Ariane returns `verification_status="verified"`-quality metrics with `legality_violations == 0` and a measured (non-null, non-zero-by-default) congestion value *or* an explicit, approved D3 resolution; DREAMPlace placements for the ISPD2015 train chips exist under `data/processed/placements/`.
- Nikhil: `experiments/results/train_generator_dehnn_flowmatching_seed0/checkpoint.pt` exists with `epochs_completed == epochs_target`, loss curve in W&B, trained on ibm01–ibm16, generation tested on ibm17 (held-out) with legality count from `shared/metrics` recorded.

**G1 (end of Phase 1)** — all Phase 1 acceptance criteria in the four person files met; hybrid exists; 5×5 comparison complete; baselines complete; LLM set frozen; harnesses validated; real backend serves a trained model.

**G2 (end of Phase 2)** — final tables produced by `S1.4` aggregator from verified records only; E1–E8 (parent.md §1.3) each have a number or an explicit documented gap; fallback removed; full `pytest` green.

## 5. Task index (IDs used everywhere)

### Nikhil
- N0.0 Hugging Face dataset repo + GPU-VM bootstrap + resumable-training discipline (D5/D6)
- N0.1 Environment verification (Python 3.11 pin, CUDA 12.1 wheels, PyG) — D8
- N0.2 Sparse/hierarchical attention backbone for large N (measured, replaces O(N²))
- N0.3 `train_generator` v2: ibm01–ibm16, per-design memory strategy, resumable, config-driven, 5-seed capable
- N0.4 First real trained generator checkpoint + held-out ibm17 sanity generation
- N1.1 Load CircuitNet-pretrained encoder weights and fine-tune jointly
- N1.2 DE-HNN + DeepGate4 hybrid encoder (+ unit tests)
- N1.3 Train on ISPD2015 train chips using Ragini's DREAMPlace targets
- N1.4 Augmentation with multi-seed real placements (TECHNICAL §1.14.1)
- N1.5 Five-encoder comparison, 5 seeds each, identical generator/chips/budget
- N1.6 Flow-matching vs diffusion decision; guidance-weight and ODE-step ablations
- N2.4 Large-chip research runs (superblue12/16_a/11_a) on a rented GPU, fully disclosed · N3.1 large-chip evaluation on the Phase 3 designs
- N2.1 Final model freeze · N2.2 Final generation on all test chips × 5 seeds · N2.3 TECHNICAL.md amendments (D1, D4)

### Ragini
- R0.1 WSL2/Docker toolchain: DREAMPlace + OpenROAD built and runnable
- R0.2 Real `run_dreamplace` validated end-to-end on ibm01 (fix config keys/Bookshelf issues found)
- R0.3 Congestion path (D3): tech LEF source decision, real OpenROAD global-route estimate
- R0.4 `legalize_and_score` fully real; typed-error behaviour preserved
- R0.5b Legality metric fix (D11): all-node, spatial-grid implementation + tests
- R0.5 DREAMPlace reference placements for all 35 designs; ISPD2015 train-chip targets handed to Nikhil (D7)
- R1.1 Multi-seed DREAMPlace baseline (seeds 0–4) on all train/test chips; augmentation placements
- R1.2 Full RL baseline (D2-A): Circuit-Training-style clustered RL on all std-cell designs + macro designs (Ariane, BlackParrot, MemPool), all seeds
- R1.3 TILOS MacroPlacement SA/evaluator cross-check on Ariane
- R1.4 Runtime/scalability benchmark script and run (E8)
- R1.5 Unified evaluator `evaluate_method(...)` producing §4.9 records
- R2.4 Large-chip verification: DREAMPlace/legalization/scoring of the ~10⁶-node chips (RAM/time recorded) · R3.1 same for Phase 3 designs
- R2.1 Final scoring of Nikhil's test-chip placements through the real legalizer · R2.2 Baseline numbers on test chips · R2.3 Final runtime numbers

### Sachi
- S1.1 ≥100 labeled constraint pairs (dev/test split, test untouched) + precision/recall harness
- S1.2 Drift benchmark harness (≥10 edit rounds, 0.01 tolerance)
- S1.3 Generalization-test harness (train vs held-out chips)
- S1.4 Aggregation + statistics pipeline (`compare_methods`, tables, exclusion rules)
- S1.5 Real backend integration with trained pipeline + DEF export endpoint + health reporting
- S1.6 LLM model selection on the dev set (best available model, documented)
- S2.7 Disclosure audit: every artifact that shows results states the hosted-demo limit and the hardware used for large-chip runs · S3.1 Deployment (after G2, after local testing)
- S2.1 Final LLM P/R (test set, single run) · S2.2 Final drift number · S2.3 End-to-end verification of the real system · S2.4 Fallback removal · S2.5 §7 failure-mode tests · S2.6 Experiment-record audit

### Parth (all supplementary)
- P3.1 Build 3–4 additional large real designs (Phase 3, later) · P1.1 Real-geometry Yosys parser (D9) · P1.2 CORE-V designs through Yosys → supplementary held-out netlists · P1.3 Beginner-path stress test (≥20 real descriptions) · P1.4 Supplementary RL seeds on Ariane

## 6. Cross-review (who must approve what)

| Path | Reviewers |
|---|---|
| `shared/schemas/encoder_output.py`, `modules/encoders/` interface | Nikhil + Sachi |
| `shared/schemas/placement.py`, `modules/generator/` interface | Nikhil + Ragini |
| `shared/schemas/metrics.py`, `shared/metrics/` | Ragini + Nikhil |
| `shared/schemas/constraint.py`, `diff_report.py` | Sachi + Nikhil |
| `Work_md/TECHNICAL.md` | all three of Nikhil, Ragini, Sachi |
| `backend/main.py` | Sachi (owner) + Ragini |
| `config/shared_config.yaml` | Nikhil + Ragini + Sachi |

## 7. Decisions (all decided — see parent.md §9)
The owner decided every item D1–D13 on the principle "best final result; time and complexity are not factors". Key consequences: full RL baseline for std-cell designs (D2-A), all-node legality metric (D11-A), 10-seed headline comparisons (D12), Hugging Face dataset for shared storage (D5), free GPU tiers + rented GPU for heavy runs (D6).
Deadline is deliberately ignored: no one trims scope for time.
