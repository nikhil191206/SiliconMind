"""FastAPI Backend Application — TECHNICAL.md Section 1.2 / Section 8.

Integrates intake, netlist encoding, placement generation, natural-language editing,
verification, and diff reporting into unified APIs.

Every placement this API hands back has been through `legalize_and_score`
(Person C) before it's returned — TECHNICAL.md Section 1.8 says the
visualizer "reads only the verified Placement JSON," and the only way to
guarantee that from here is to never emit an unverified one. DREAMPlace/
OpenROAD are not installed in this dev environment (see
modules/evaluation/NOTES.md), so verification is best-effort: `_legalize`
below catches exactly the documented `*NotInstalledError`/`*RunError` types
and reports `verification_status="unavailable: ..."` rather than either (a)
crashing the whole request, which would make the API unusable until the
tools are installed, or (b) silently pretending an unlegalized placement is
final, which is exactly the failure mode Section 1.8 exists to prevent. A
caller can and should tell the difference by checking `verification_status`.
"""

import re
import tempfile
from pathlib import Path
from typing import Optional, Tuple

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

from modules.encoders.de_hnn import DEHNNEncoder
from modules.evaluation import def_io
from modules.evaluation.dreamplace_runner import DreamplaceNotInstalledError, DreamplaceRunError, find_dreamplace_placer
from modules.evaluation.legalizer import legalize_and_score
from modules.evaluation.openroad_runner import OpenroadNotInstalledError, OpenroadRunError, find_openroad_binary
from modules.generator.checkpoint_io import UnsupportedEncoderTypeError, try_load_trained_pipeline
from modules.generator.freeze import ConstraintRequiresClarificationError, constraint_to_generation_inputs
from modules.generator.generator import MODEL_VARIANT, GenerationProducedInvalidCoordinatesError, PlacementGenerator
from modules.generator.types import GuidanceConfig
from modules.intake.llm_rtl import _FALLBACK_TEMPLATES, LLMConfigurationError, synthesize_from_description
from modules.intake.yosys_synthesis import (
    YosysNotInstalledError,
    YosysSynthesisError,
    find_yosys_executable,
    parse_yosys_json,
    run_yosys_synthesis,
)
from modules.llm_interaction.constraint_parser import parse_constraint_traced
from modules.llm_interaction.error_explainer import explain_yosys_error
from modules.llm_interaction.diff_report import format_diff_summary, generate_diff_report
from shared.schemas.circuit_graph import CircuitGraph
from shared.schemas.constraint import ConstraintObject
from shared.schemas.diff_report import DiffReport
from shared.metrics.legality import compute_legality_violations
from shared.schemas.metrics import MetricsObject
from shared.schemas.placement import PlacementJSON

_VERIFICATION_UNAVAILABLE_ERRORS = (
    DreamplaceNotInstalledError,
    DreamplaceRunError,
    OpenroadNotInstalledError,
    OpenroadRunError,
)

# Loaded ONCE at process startup, not per-request (the earlier code built a
# fresh DEHNNEncoder()/PlacementGenerator() -- both randomly initialized,
# untrained -- inside every single endpoint call, which is both wasteful
# and, more importantly, means a "trained" checkpoint would never actually
# get used). If experiments/train_generator.py hasn't produced a checkpoint
# yet (e.g. still training), this is None and every endpoint below falls
# back to an untrained network -- but says so honestly via
# GenerationMetadata.model_variant and the /health response, rather than
# silently serving untrained output as if it were the real system.
_TRAINED_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent / "experiments" / "results" / "train_generator_dehnn_flowmatching_seed0" / "checkpoint.pt"
)
# A checkpoint that exists but names an encoder this build cannot load is NOT the same as "no checkpoint yet": the
# reason is kept and reported by /health, never swallowed.
_checkpoint_error: Optional[str] = None
try:
    _loaded = try_load_trained_pipeline(_TRAINED_CHECKPOINT_PATH)
except UnsupportedEncoderTypeError as _exc:
    _loaded, _checkpoint_error = None, str(_exc)
if _loaded is not None:
    _shared_encoder, _shared_generator, _checkpoint_metadata = _loaded
else:
    _shared_encoder, _shared_generator, _checkpoint_metadata = DEHNNEncoder(), PlacementGenerator(), None

# Inference-only GPU use: a single generate/edit call is seconds of compute,
# a fundamentally different load profile from a sustained multi-hour
# training run. DEHNNEncoder.encode() and PlacementGenerator.generate()
# both already follow whatever device each model's own parameters are on
# (see the device-mismatch fixes in modules/encoders/de_hnn.py and
# modules/generator/generator.py made alongside this), so moving the models
# here is sufficient -- no other call site needs to know about the device.
import torch as _torch  # noqa: E402

_INFERENCE_DEVICE = "cuda" if _torch.cuda.is_available() else "cpu"
if hasattr(_shared_encoder, "model"):  # an encoder registered later may not expose .model
    _shared_encoder.model.to(_INFERENCE_DEVICE)
_shared_generator.strategy.backbone.to(_INFERENCE_DEVICE)


def _get_encoder() -> DEHNNEncoder:
    return _shared_encoder


def _get_generator() -> PlacementGenerator:
    return _shared_generator


def _legalize(placement: PlacementJSON, graph: CircuitGraph) -> Tuple[PlacementJSON, Optional[MetricsObject], str]:
    """Best-effort call into Person C's legalize_and_score. Returns
    (placement, metrics, verification_status) — placement is the legalized
    one on success, or the original (still is_legalized=False) placement
    unchanged if verification is unavailable, so a caller always gets a
    schema-valid PlacementJSON either way, honestly labeled."""
    try:
        legalized, metrics = legalize_and_score(placement, graph)
        return legalized, metrics, "verified"
    except _VERIFICATION_UNAVAILABLE_ERRORS as exc:
        return placement, None, f"unavailable: {exc}"

app = FastAPI(
    title="SiliconMind — AI-Driven Chip Placement API",
    description="End-to-end backend API supporting beginner RTL intake, placement generation, natural-language editing, and diff reporting.",
    version="1.0.0",
)

# Wide-open for tonight's demo (frontend runs on a separate device/origin) --
# a real deployment would restrict allow_origins to the actual frontend's
# domain, but there is no such fixed domain yet, and locking this down
# incorrectly right before a demo (rejecting the very origin trying to
# connect) is a worse failure than a permissive CORS policy for a local,
# not-yet-deployed research demo.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# API Request / Response Schemas
class DraftRTLRequest(BaseModel):
    description: str
    template: Optional[str] = None
    api_key: Optional[str] = None


class DraftRTLResponse(BaseModel):
    rtl_code: str
    # additive: "llm" for a model-written draft, "offline_template" for one of the built-in templates
    rtl_source: str = "llm"
    rtl_notice: Optional[str] = None


class SynthesizeRTLRequest(BaseModel):
    rtl_code: Optional[str] = None
    rtl_path: Optional[str] = None
    yosys_json_data: Optional[str] = None
    design_name: Optional[str] = "beginner_design"


class GeneratePlacementRequest(BaseModel):
    graph: CircuitGraph
    seed: int = 0


class GeneratePlacementResponse(BaseModel):
    placement: PlacementJSON
    metrics: Optional[MetricsObject] = None
    verification_status: str


class EditPlacementRequest(BaseModel):
    graph: CircuitGraph
    previous_placement: PlacementJSON
    instruction: str
    seed: int = 0
    api_key: Optional[str] = None


class EditPlacementResponse(BaseModel):
    requires_clarification: bool
    clarification_message: Optional[str] = None
    constraint: Optional[ConstraintObject] = None
    new_placement: Optional[PlacementJSON] = None
    metrics_before: Optional[MetricsObject] = None
    metrics_after: Optional[MetricsObject] = None
    verification_status: Optional[str] = None
    diff_report: Optional[DiffReport] = None
    diff_summary: Optional[str] = None
    # additive: "llm" or "heuristic", so the UI can say which parser produced the constraint
    parser_path: Optional[str] = None
    # additive: set when an LLM call was attempted and failed, so a heuristic answer is never shown as if the LLM ran
    parser_llm_error: Optional[str] = None


class ExportDefRequest(BaseModel):
    graph: CircuitGraph
    placement: PlacementJSON


class DiffRequest(BaseModel):
    before_placement: PlacementJSON
    after_placement: PlacementJSON
    constraint: ConstraintObject
    metrics_before: Optional[MetricsObject] = None
    metrics_after: Optional[MetricsObject] = None


def _tool_status(finder) -> dict:
    """{"available": bool, "path": str | None, "reason": str | None} without running the tool."""
    try:
        found = finder()
        return {"available": True, "path": str(found), "reason": None}
    except Exception as exc:  # noqa: BLE001 - every finder reports "not installed" with its own exception type
        return {"available": False, "path": None, "reason": str(exc)}


def _llm_status() -> dict:
    """Whether credentials resolve, and which provider and model they would use. No network call is made."""
    from shared.llm_client import NoLLMCredentialsError, resolve_llm_client

    try:
        resolved = resolve_llm_client()
        return {"configured": True, "provider": resolved.provider, "model": resolved.model}
    except NoLLMCredentialsError:
        return {"configured": False, "provider": None, "model": None}
    except Exception as exc:  # noqa: BLE001
        return {"configured": False, "provider": None, "model": None, "error": f"{type(exc).__name__}: {exc}"}


@app.get("/health")
def health_check():
    meta = _checkpoint_metadata or {}
    return {
        # existing keys, unchanged
        "status": "ok",
        "app": "SiliconMind Placement Backend",
        "generator_checkpoint_loaded": _checkpoint_metadata is not None,
        "generator_checkpoint_metadata": _checkpoint_metadata,
        # additive keys
        "generator_checkpoint_path": str(_TRAINED_CHECKPOINT_PATH) if _checkpoint_metadata is not None else None,
        "generator_checkpoint_error": _checkpoint_error,
        "epochs_completed": meta.get("epochs_completed"),
        "encoder_type": meta.get("encoder_type") if _checkpoint_metadata is not None else type(_shared_encoder).__name__,
        "weights": "trained_checkpoint" if _checkpoint_metadata is not None else "untrained",
        "model_variant": MODEL_VARIANT,
        "device": _INFERENCE_DEVICE,
        "tools": {
            "yosys": _tool_status(find_yosys_executable),
            "dreamplace": _tool_status(find_dreamplace_placer),
            "openroad": _tool_status(find_openroad_binary),
        },
        "llm": _llm_status(),
    }


_LLM_FAILURE_PREFIX = "LLM RTL generation failed"
_TEMPLATE_NOTICE = (
    "This RTL is one of the built-in offline templates, not code written by the language model for your description. "
    "Review it before using it. Reasons this happens: no LLM credentials are configured, or the model could not be reached."
)


@app.post("/api/intake/draft-rtl", response_model=DraftRTLResponse)
def draft_rtl(req: DraftRTLRequest):
    """Drafts synthesizable Verilog RTL from natural-language design description.

    The response says where the RTL came from (`rtl_source`). If the language model is configured but unreachable and
    no built-in template matches, the call fails with 503 and `error_code` "llm_unreachable" instead of returning
    nothing useful or a made-up draft."""
    try:
        rtl = synthesize_from_description(req.description, template=req.template, api_key=req.api_key)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        if str(exc).startswith(_LLM_FAILURE_PREFIX):
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": str(exc), "error_code": "llm_unreachable",
                         "hint": "Check the network and the API key, then try again, or pick one of the offline templates."},
            )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    if rtl in _FALLBACK_TEMPLATES.values():
        return DraftRTLResponse(rtl_code=rtl, rtl_source="offline_template", rtl_notice=_TEMPLATE_NOTICE)
    return DraftRTLResponse(rtl_code=rtl)


@app.post("/api/intake/synthesize", response_model=CircuitGraph)
def synthesize_rtl(req: SynthesizeRTLRequest):
    """Synthesizes Verilog RTL using Yosys or parses Yosys netlist JSON into CircuitGraph."""
    if req.yosys_json_data:
        try:
            return parse_yosys_json(req.yosys_json_data, design_name=req.design_name)
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Failed to parse Yosys JSON: {exc}")

    if not req.rtl_code and not req.rtl_path:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Must provide rtl_code, rtl_path, or yosys_json_data.")

    # Write rtl_code to temp file if provided directly
    temp_file = None
    rtl_file_path = req.rtl_path

    if req.rtl_code:
        temp_file = tempfile.NamedTemporaryFile("w", suffix=".v", delete=False)
        temp_file.write(req.rtl_code)
        temp_file.close()
        rtl_file_path = temp_file.name

    try:
        graph = run_yosys_synthesis(rtl_file_path, top_module=req.design_name)
        return graph
    except YosysNotInstalledError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except YosysSynthesisError as exc:
        # `detail` stays the raw Yosys message exactly as before; the explanation and retry block are additive.
        explanation = explain_yosys_error(str(exc), req.rtl_code)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": str(exc),
                "error_code": "yosys_synthesis_failed",
                "explanation": explanation.text,
                "explanation_source": explanation.source,
                "explanation_unavailable_reason": explanation.reason,
                "retry": {
                    "allowed": True,
                    "how": "Edit the description or the RTL and submit it again. Nothing was replaced for you.",
                },
            },
        )
    finally:
        if temp_file and Path(temp_file.name).exists():
            Path(temp_file.name).unlink()


@app.post("/api/placement/generate", response_model=GeneratePlacementResponse)
def generate_placement(req: GeneratePlacementRequest):
    """Encodes CircuitGraph using Person A's encoder, generates a layout using
    Person B's flow-matching generator, then runs it through Person C's
    legalizer before returning — see this module's docstring for why."""
    try:
        encoder_output = _get_encoder().encode(req.graph)
        placement = _get_generator().generate(encoder_output=encoder_output, graph=req.graph, seed=req.seed)
    except GenerationProducedInvalidCoordinatesError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Placement generation failed: {exc}")

    placement, metrics, verification_status = _legalize(placement, req.graph)
    return GeneratePlacementResponse(placement=placement, metrics=metrics, verification_status=verification_status)


@app.post("/api/placement/edit", response_model=EditPlacementResponse)
def edit_placement(req: EditPlacementRequest):
    """Processes natural-language edit instruction, parses constraint, regenerates affected region, and returns diff report."""
    outcome = parse_constraint_traced(req.instruction, req.previous_placement, graph=req.graph, api_key=req.api_key)
    constraint, parser_path = outcome.constraint, outcome.path

    if constraint.requires_clarification():
        return EditPlacementResponse(
            requires_clarification=True,
            clarification_message=(
                f"Instruction '{req.instruction}' was ambiguous or low confidence ({constraint.confidence:.2f}). "
                "Please specify target macro names or direction explicitly (e.g. 'Move SRAM_0 away from left edge')."
            ),
            constraint=constraint,
            parser_path=parser_path,
            parser_llm_error=outcome.llm_error,
        )

    try:
        # legality/wirelength/congestion guidance (GuidanceConfig's own
        # defaults, all 1.0) are each O(N^2)/O(N) global terms recomputed at
        # every one of the sampler's 50 ODE steps -- on a real 12,752-node
        # design this crashed the whole server process (a GPU driver
        # timeout, not a catchable Python exception; see guidance.py's
        # _safe_gradient for the separate OOM-specific fallback). Zeroed
        # here as an explicit, honest scope decision for tonight's demo
        # under real time pressure, not a silent quality cut: spatial
        # guidance (kept, weight-less/cheap -- O(len(affected_nodes)) not
        # O(N^2)) is what actually implements the NL constraint's direction
        # (MOVE_AWAY_FROM/FORBID_REGION/etc.); the other three are generic
        # layout-quality steering, real future work once the O(N^2) terms
        # get a proper chunked/sparse implementation.
        demo_safe_guidance = GuidanceConfig(legality_weight=0.0, wirelength_weight=0.0, congestion_weight=0.0)
        frozen_placements, guidance = constraint_to_generation_inputs(
            constraint, req.previous_placement, graph=req.graph, base_guidance=demo_safe_guidance
        )

        encoder_output = _get_encoder().encode(req.graph)
        new_placement = _get_generator().generate(
            encoder_output=encoder_output,
            graph=req.graph,
            frozen_placements=frozen_placements,
            guidance_terms=guidance,
            seed=req.seed,
        )

        # Legalize BOTH sides so the diff's hpwl_delta/congestion_delta
        # (Section 3.6) are real numbers whenever verification is available,
        # not silently-zero placeholders — see this module's docstring.
        legalized_before, metrics_before, before_status = _legalize(req.previous_placement, req.graph)
        legalized_after, metrics_after, after_status = _legalize(new_placement, req.graph)
        verification_status = after_status if after_status == before_status else f"before: {before_status}; after: {after_status}"

        diff = generate_diff_report(
            legalized_before, legalized_after, constraint, metrics_before=metrics_before, metrics_after=metrics_after
        )
        summary = format_diff_summary(diff, constraint)

        return EditPlacementResponse(
            requires_clarification=False,
            constraint=constraint,
            new_placement=legalized_after,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            verification_status=verification_status,
            diff_report=diff,
            diff_summary=summary,
            parser_path=parser_path,
            parser_llm_error=outcome.llm_error,
        )

    except ConstraintRequiresClarificationError as exc:
        return EditPlacementResponse(
            requires_clarification=True,
            clarification_message=str(exc),
            constraint=constraint,
            parser_path=parser_path,
            parser_llm_error=outcome.llm_error,
        )
    except GenerationProducedInvalidCoordinatesError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Placement edit failed: {exc}")


@app.post("/api/placement/diff", response_model=DiffReport)
def calculate_diff(req: DiffRequest):
    """Calculates displacement and unexpected moves between two placements given a triggering constraint."""
    return generate_diff_report(
        req.before_placement,
        req.after_placement,
        req.constraint,
        metrics_before=req.metrics_before,
        metrics_after=req.metrics_after,
    )


_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]")


@app.post("/api/placement/export-def", response_class=PlainTextResponse)
def export_def(req: ExportDefRequest):
    """Returns the placement as DEF text. Only a legalized, violation-free placement is exported: a DEF that looks
    final but overlaps cells would be taken into a downstream tool as if it were real. Anything else is 409."""
    if not req.placement.generation_metadata.is_legalized:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="placement is not legalized (is_legalized is false); run it through legalization before exporting",
        )
    try:
        violations = compute_legality_violations(req.placement, req.graph)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"could not check legality: {exc}")
    if violations != 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"placement still has {violations} legality violation(s); it is not exported",
        )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # fixed temp name: the design name is user data and may contain path separators
            path = def_io.write_def(req.graph, req.placement, Path(tmp) / "export.def")
            text = path.read_text(encoding="utf-8")
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"placement does not match graph: {exc}")
    filename = _SAFE_FILENAME.sub("_", req.graph.design_name) or "design"
    return PlainTextResponse(text, headers={"Content-Disposition": f'attachment; filename="{filename}.def"'})
