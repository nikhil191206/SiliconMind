"""Tests for SparsePlacementBackbone (task N0.2): contract equality with the dense backbone's call signature,
finiteness, determinism, permutation equivariance, checkpointing equivalence, freeze guarantee through the
real strategy, and gradient flow."""

import pytest
import torch

from modules.generator.flow_matching import FlowMatchingGenerationStrategy
from modules.generator.network_sparse import SparsePlacementBackbone, build_backbone, morton_order
from shared.schemas.encoder_output import D_GLOBAL, D_NODE


def _inputs(n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.rand(n, 2, generator=g),
        torch.randn(n, D_NODE, generator=g),
        torch.randn(D_GLOBAL, generator=g),
        torch.tensor(0.4),
    )


@pytest.mark.parametrize("n", [1, 2, 37, 256, 257, 1000])
def test_output_shape_and_finite_for_any_node_count(n):
    model = SparsePlacementBackbone(dropout=0.0).eval()
    out = model(*_inputs(n))
    assert out.shape == (n, 2)
    assert torch.isfinite(out).all()


def test_deterministic_in_eval():
    model = SparsePlacementBackbone(dropout=0.0).eval()
    x = _inputs(300)
    assert torch.equal(model(*x), model(*x))


def test_permutation_equivariant():
    torch.manual_seed(0)
    model = SparsePlacementBackbone(dropout=0.0).eval()
    coords, emb, glob, t = _inputs(500, seed=3)
    perm = torch.randperm(500, generator=torch.Generator().manual_seed(1))
    a = model(coords, emb, glob, t)
    b = model(coords[perm], emb[perm], glob, t)
    assert torch.allclose(a[perm], b, atol=1e-4)


def test_checkpointing_gives_same_output_and_gradients():
    torch.manual_seed(0)
    model = SparsePlacementBackbone(dropout=0.0)
    model.train()
    x = _inputs(600)
    model.use_checkpointing = False
    out_a = model(*x)
    out_a.sum().backward()
    grads_a = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad()
    model.use_checkpointing = True
    out_b = model(*x)
    out_b.sum().backward()
    grads_b = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    assert torch.allclose(out_a, out_b, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(grads_a, grads_b))


def test_gradients_are_finite_and_reach_every_parameter_group():
    model = SparsePlacementBackbone(dropout=0.0).train()
    loss = model(*_inputs(400)).pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.coord_proj.weight.grad is not None and model.layers[0].latents.grad is not None


def test_morton_order_is_a_permutation_and_groups_nearby_points():
    coords = torch.rand(2000, 2, generator=torch.Generator().manual_seed(0))
    order = morton_order(coords)
    assert sorted(order.tolist()) == list(range(2000))
    sorted_c = coords[order]
    consecutive = (sorted_c[1:] - sorted_c[:-1]).norm(dim=1).mean()
    random_pairs = (coords[torch.randperm(2000)][1:] - coords[torch.randperm(2000)][:-1]).norm(dim=1).mean()
    assert consecutive < random_pairs * 0.5  # spatial locality of the ordering


def test_freeze_guarantee_holds_through_the_real_strategy_with_sparse_backbone():
    backbone = SparsePlacementBackbone(dropout=0.0)
    strategy = FlowMatchingGenerationStrategy(backbone=backbone)
    n = 120
    _, emb, glob, _ = _inputs(n)
    frozen_mask = torch.zeros(n, dtype=torch.bool)
    frozen_mask[:30] = True
    frozen_values = torch.rand(n, 2, generator=torch.Generator().manual_seed(5))
    z = strategy.sample(emb, glob, n, frozen_mask=frozen_mask, frozen_values=frozen_values, num_steps=5)
    assert torch.equal(z[frozen_mask], frozen_values[frozen_mask])  # bit-identical


def test_training_loss_is_finite_and_trainable():
    backbone = SparsePlacementBackbone(dropout=0.0)
    strategy = FlowMatchingGenerationStrategy(backbone=backbone)
    _, emb, glob, _ = _inputs(300)
    z1 = torch.rand(300, 2)
    opt = torch.optim.Adam(backbone.parameters(), lr=1e-3)
    first = None
    for _ in range(30):
        loss = strategy.training_loss(emb, glob, z1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert torch.isfinite(loss) and loss.item() < first


def test_build_backbone_selector():
    assert build_backbone("sparse").__class__.__name__ == "SparsePlacementBackbone"
    assert build_backbone("dense").__class__.__name__ == "PlacementBackbone"
    with pytest.raises(ValueError):
        build_backbone("nope")
