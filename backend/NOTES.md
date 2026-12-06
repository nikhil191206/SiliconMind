# Backend: notes (S1.5)

All changes below are additive. Existing fields and status codes are unchanged unless stated.

## Endpoints and fields

- `GET /health` keeps its old keys and adds: `generator_checkpoint_path`, `generator_checkpoint_error`, `epochs_completed`, `encoder_type`, `weights` (`trained_checkpoint` or `untrained`), `model_variant`, `device`, `tools` (yosys, dreamplace, openroad: `available`, `path`, `reason`) and `llm` (`configured`, `provider`, `model`; no network call is made). `tools` only looks for the tools, it does not run them.
- `POST /api/placement/export-def` takes `{graph, placement}` and returns DEF text (`text/plain`, with a `Content-Disposition` filename). It answers 409 unless the placement has `is_legalized` true and `compute_legality_violations` is 0, and 422 if the placement does not match the graph. A placement that is returned unlegalized because DREAMPlace is missing therefore cannot be exported.
- `POST /api/intake/draft-rtl` adds `rtl_source` (`llm` or `offline_template`) and `rtl_notice`. If the model is configured but unreachable and no built-in template matches, it returns 503 with `error_code` `llm_unreachable` instead of a generic 500. The existing 400 for "no credentials and no template" is unchanged. The existing behavior of falling back to a built-in template when the live call fails is still there (it lives in `modules/intake/llm_rtl.py`, which belongs to the intake owner); the new `rtl_source` field is how the user is told.
- `POST /api/intake/synthesize` on a Yosys failure still returns 422 with `detail` set to the raw Yosys message. It now adds `error_code`, `explanation` (plain-language text from the LLM), `explanation_source` (`llm` or `unavailable`), `explanation_unavailable_reason` and `retry`. If no LLM is available, `explanation` is null and the reason says why. There is no canned replacement text, per TECHNICAL.md section 7.
- `POST /api/placement/edit` adds `parser_path` (`llm` or `heuristic`) and `parser_llm_error` (set when an LLM call was attempted and failed, so a heuristic answer is not shown as if the model ran).

## Checkpoint loading

`modules/generator/checkpoint_io.py` now picks the encoder from the checkpoint's `encoder_type` through `ENCODER_LOADERS`. Only `DEHNNEncoder` is registered. A checkpoint with any other type raises `UnsupportedEncoderTypeError` naming the supported types, and the backend reports that text in `/health` under `generator_checkpoint_error` and serves untrained weights (labelled `untrained`) instead of crashing. Checkpoints written before the key existed are read as `DEHNNEncoder`, because that was the only encoder `train_generator.py` could train then. A new encoder adds a function with `@register_encoder_loader("<name>")`, and the training script must write the same name under `encoder_type`.

## Review needed

- `modules/generator/checkpoint_io.py` is in the generator owner's module.
- `backend/main.py` imports `_FALLBACK_TEMPLATES` from `modules/intake/llm_rtl.py` to tell a template draft from a model draft. If the intake owner renames it, `draft-rtl` stops labelling templates; a test covers the labelling.

## Known failing test at the time of writing

`tests/integration/test_person_d_end_to_end.py::test_fastapi_backend_health_and_intake_endpoints` fails on a clean checkout with a 400 from `/api/intake/synthesize`. The cause is the Yosys long-string `OSError` described in PR #7. It passes once that PR is merged.
