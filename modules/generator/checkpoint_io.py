"""Loads a trained generator + its paired frozen encoder from a checkpoint
produced by experiments/train_generator.py.

Both DEHNNEncoder and PlacementGenerator already accept an injected
model/strategy (their __init__ signatures were built for exactly this),
so this module is a thin, explicit assembly point -- not new model code.

The encoder's weights MUST come from the same checkpoint as the generator's:
DE-HNN is used frozen/randomly-initialized in the current training script
(see that module's docstring), so a fresh DEHNNEncoder() would have
different random weights than what the generator was actually trained
against, making its output meaningless. Loading them as a pair is not
optional.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from modules.encoders.de_hnn import DEHNNEncoder, DEHNNModel
from modules.generator.flow_matching import FlowMatchingGenerationStrategy
from modules.generator.generator import PlacementGenerator
from modules.generator.network_sparse import build_backbone


class GeneratorCheckpointNotFoundError(FileNotFoundError):
    """Raised when no trained checkpoint exists yet -- e.g. training is
    still running, or hasn't been launched. Callers must handle this
    explicitly (see backend/main.py) rather than silently falling back to
    an untrained network and calling it a real result."""


class UnsupportedEncoderTypeError(ValueError):
    """The checkpoint names an encoder this code has no loader for. Raised instead of guessing, because loading
    one encoder's weights into another architecture either fails late with a confusing shape error or, worse,
    loads without complaint and produces meaningless embeddings."""


# encoder_type string stored in the checkpoint -> function(checkpoint dict) returning the encoder object.
# A new encoder (GCN, GAT, DeepGate4, hybrid) registers itself here; nothing else in this file or in the backend
# changes. The training script must write the same string under the "encoder_type" key.
ENCODER_LOADERS: Dict[str, Callable[[dict], Any]] = {}

# Checkpoints written before "encoder_type" was stored were all produced with DE-HNN, the only encoder
# experiments/train_generator.py could train at the time, so a missing key means this and nothing else.
LEGACY_ENCODER_TYPE = "DEHNNEncoder"


def register_encoder_loader(encoder_type: str) -> Callable[[Callable[[dict], Any]], Callable[[dict], Any]]:
    def decorator(fn: Callable[[dict], Any]) -> Callable[[dict], Any]:
        if encoder_type in ENCODER_LOADERS:
            raise ValueError(f"an encoder loader for {encoder_type!r} is already registered")
        ENCODER_LOADERS[encoder_type] = fn
        return fn

    return decorator


@register_encoder_loader("DEHNNEncoder")
def _load_dehnn_encoder(ckpt: dict) -> DEHNNEncoder:
    encoder_model = DEHNNModel()
    encoder_model.load_state_dict(ckpt["encoder_state_dict"])
    encoder_model.eval()
    return DEHNNEncoder(model=encoder_model)


def checkpoint_encoder_type(ckpt: dict) -> str:
    return ckpt.get("encoder_type") or LEGACY_ENCODER_TYPE


def load_trained_pipeline(checkpoint_path: Path, device: str = "cpu") -> Tuple[Any, PlacementGenerator, dict]:
    """Returns (encoder, generator, checkpoint_metadata). Both models are
    loaded in eval mode -- generator training's own loop switches the
    backbone back to .train() each epoch, but a checkpoint consumed here is
    for inference, and PlacementGenerator's own sample() path already calls
    .eval() internally regardless (flow_matching.py), so this is
    belt-and-suspenders, not load-bearing.

    The encoder class is chosen from the checkpoint's own "encoder_type" through ENCODER_LOADERS. An encoder type
    with no registered loader raises UnsupportedEncoderTypeError naming the supported ones."""
    if not checkpoint_path.exists():
        raise GeneratorCheckpointNotFoundError(
            f"no trained generator checkpoint at {checkpoint_path} -- run experiments/train_generator.py first"
        )
    ckpt = torch.load(checkpoint_path, map_location=device)

    encoder_type = checkpoint_encoder_type(ckpt)
    loader = ENCODER_LOADERS.get(encoder_type)
    if loader is None:
        raise UnsupportedEncoderTypeError(
            f"checkpoint {checkpoint_path} was trained with encoder_type {encoder_type!r}, which this build cannot "
            f"load. Supported: {sorted(ENCODER_LOADERS)}. Register a loader with "
            "modules.generator.checkpoint_io.register_encoder_loader."
        )
    encoder = loader(ckpt)

    # Checkpoints written before the sparse backbone existed have no 'backbone_type' and were dense.
    backbone = build_backbone(ckpt.get("backbone_type", "dense"), **ckpt.get("backbone_config", {}))
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    backbone.eval()
    strategy = FlowMatchingGenerationStrategy(backbone=backbone)
    generator = PlacementGenerator(strategy=strategy)

    metadata = {
        "encoder_type": encoder_type,
        "train_designs": ckpt.get("train_designs"),
        "epochs_completed": ckpt.get("epochs_completed"),
        "epochs_target": ckpt.get("epochs_target"),
        "train_loss": ckpt.get("train_loss"),
        "seed": ckpt.get("seed"),
        "backbone_type": ckpt.get("backbone_type", "dense"),
        "target_source": ckpt.get("target_source", "unknown (pre-D14 checkpoint)"),
    }
    return encoder, generator, metadata


def try_load_trained_pipeline(checkpoint_path: Path, device: str = "cpu") -> Optional[Tuple[Any, PlacementGenerator, dict]]:
    """Same as load_trained_pipeline, but returns None instead of raising
    when the checkpoint doesn't exist -- for the backend's real, honest
    startup fallback path (serve from an untrained network AND say so via
    generation_metadata, per this project's no-silent-fallback rule) rather
    than crashing the whole API if training hasn't produced a checkpoint
    yet."""
    try:
        return load_trained_pipeline(checkpoint_path, device=device)
    except GeneratorCheckpointNotFoundError:
        return None
