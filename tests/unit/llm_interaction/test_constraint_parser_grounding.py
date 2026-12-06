"""Tests for the grounded prompt (v1), the output guards, parse provenance, and the model override.
The LLM client is faked; nothing here touches the network."""

import json
from types import SimpleNamespace

import pytest

from modules.llm_interaction import constraint_parser as cp
from shared.schemas.circuit_graph import CircuitGraph, CircuitHyperedge, CircuitNode, Die, NodeType
from shared.schemas.constraint import ConstraintObject, ConstraintReference, ConstraintType, ReferenceType, Strength
from shared.schemas.placement import GenerationMetadata, Orientation, PlacementEntry, PlacementJSON


def big_design(n=500, macros=(3, 400, 450)):
    nodes = [
        CircuitNode(node_id=i, type=NodeType.MACRO if i in macros else NodeType.STD_CELL,
                    width=50.0 if i in macros else 1.0, height=50.0 if i in macros else 1.0, pin_count=2)
        for i in range(n)
    ]
    graph = CircuitGraph(
        design_name="synthetic_fixture", nodes=nodes,
        hyperedges=[CircuitHyperedge(net_id=0, driver_node=0, sink_nodes=[1, 2])], die=Die(width=1000.0, height=800.0),
    )  # synthetic, used only inside this test module
    placement = PlacementJSON(
        design_name="synthetic_fixture",
        placements=[PlacementEntry(node_id=i, x=float(i % 100) * 10, y=float(i // 100) * 100, orientation=Orientation.N)
                    for i in range(n)],
        generation_metadata=GenerationMetadata(model_variant="fixture", seed=0, is_legalized=True),
    )
    return graph, placement


def fake_resolved(reply, calls=None, raises=None, model="fake-model"):
    def create(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        if raises is not None:
            raise raises
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return SimpleNamespace(client=client, model=model, provider="fake")


@pytest.fixture
def patch_client(monkeypatch):
    def _patch(resolved):
        monkeypatch.setattr("shared.llm_client.resolve_llm_client", lambda api_key=None, model=None: resolved)

    return _patch


GOOD_REPLY = {"affected_node_ids": [10], "constraint_type": "MOVE_AWAY_FROM", "reference_type": "NODE",
              "reference_node_id": 20, "reference_region": None, "strength": "SOFT", "confidence": 0.9}


def test_context_lists_nodes_named_in_the_request_even_when_far_beyond_the_first_20():
    graph, placement = big_design()
    ctx = cp.build_grounding_context("Move node 417 away from node 233", placement, graph)
    listed = {n["node_id"] for n in ctx["listed_nodes"]}
    assert {417, 233} <= listed
    assert listed != set(range(20))  # not the old arbitrary prefix


def test_context_includes_macros_extremes_and_a_summary_and_respects_the_cap():
    graph, placement = big_design()
    ctx = cp.build_grounding_context("Move node 1 somewhere", placement, graph, max_nodes=12)
    listed = [n["node_id"] for n in ctx["listed_nodes"]]
    assert len(listed) == len(set(listed)) <= 12
    assert {3, 400, 450} <= set(listed)  # macros
    assert ctx["summary"]["num_nodes"] == 500 and ctx["summary"]["valid_node_id_range"] == [0, 499]
    assert ctx["summary"]["num_macros"] == 3 and ctx["summary"]["num_nets"] == 1
    assert ctx["die"] == {"width": 1000.0, "height": 800.0}


def test_context_without_a_graph_still_works():
    _, placement = big_design(n=30, macros=())
    ctx = cp.build_grounding_context("Move node 25 away from node 26", placement, None)
    assert {25, 26} <= {n["node_id"] for n in ctx["listed_nodes"]}
    assert ctx["die"] is None


def test_v1_prompt_carries_the_id_range_and_the_named_nodes_but_v0_shows_only_the_prefix():
    graph, placement = big_design()
    v1 = cp._build_prompt_v1("Move node 417 away from node 233", placement, graph)
    v0 = cp._build_prompt_v0("Move node 417 away from node 233", placement, graph)
    assert "valid_node_id_range" in v1 and '"node_id": 417' in v1 and "UNCLEAR" in v1
    assert '"node_id": 417' not in v0 and '"node_id": 19' in v0 and '"node_id": 20' not in v0


def test_traced_parse_reports_the_llm_path_model_and_usage(patch_client):
    graph, placement = big_design()
    calls = []
    patch_client(fake_resolved(GOOD_REPLY, calls))
    out = cp.parse_constraint_traced("Move node 10 away from node 20", placement, graph, prompt_version="v1")
    assert out.path == "llm" and out.model == "fake-model" and out.provider == "fake" and out.prompt_version == "v1"
    assert out.prompt_tokens == 100 and out.completion_tokens == 20 and out.latency_seconds is not None
    assert out.constraint.affected_node_ids == [10] and 10 not in out.constraint.frozen_node_ids
    assert calls[0]["temperature"] == 0.0


def test_llm_failure_is_reported_not_hidden_when_fallback_is_off(patch_client):
    graph, placement = big_design()
    patch_client(fake_resolved(GOOD_REPLY, raises=TimeoutError("boom")))
    with pytest.raises(cp.LLMParseError, match="TimeoutError"):
        cp.parse_constraint_traced("Move node 10 away from node 20", placement, graph, allow_heuristic_fallback=False)


def test_llm_failure_with_fallback_on_is_labelled_heuristic_with_the_error(patch_client):
    graph, placement = big_design()
    patch_client(fake_resolved(GOOD_REPLY, raises=TimeoutError("boom")))
    out = cp.parse_constraint_traced("Move node_10 away from node_20", placement, graph)
    assert out.path == "heuristic" and "TimeoutError" in out.llm_error
    assert out.constraint.affected_node_ids == [10]


def test_missing_credentials_raise_when_fallback_is_off(monkeypatch):
    from shared.llm_client import NoLLMCredentialsError

    for var in ("GROQ_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    graph, placement = big_design()
    with pytest.raises(NoLLMCredentialsError):
        cp.parse_constraint_traced("Move node 1 away from node 2", placement, graph, allow_heuristic_fallback=False)
    assert cp.parse_constraint_traced("Move node 1 away from node 2", placement, graph).path == "heuristic"


def test_unknown_prompt_version_is_rejected(patch_client):
    graph, placement = big_design()
    patch_client(fake_resolved(GOOD_REPLY))
    with pytest.raises(cp.LLMParseError, match="prompt_version"):
        cp.parse_constraint_traced("x", placement, graph, prompt_version="v9", allow_heuristic_fallback=False)


def test_node_id_outside_the_design_becomes_unclear_never_a_guess(patch_client):
    graph, placement = big_design()
    reply = dict(GOOD_REPLY, affected_node_ids=[99999], confidence=0.95)
    patch_client(fake_resolved(reply))
    c = cp.parse_constraint_traced("Move node 99999 away from node 20", placement, graph, prompt_version="v1").constraint
    assert c.constraint_type == ConstraintType.UNCLEAR and c.requires_clarification() and c.affected_node_ids == []
    assert c.confidence <= 0.3 and len(c.frozen_node_ids) == 500


def test_reference_node_listed_as_affected_is_removed_and_stays_frozen(patch_client):
    graph, placement = big_design()
    reply = dict(GOOD_REPLY, affected_node_ids=[10, 20], reference_node_id=20)
    patch_client(fake_resolved(reply))
    c = cp.parse_constraint_traced("Move node 10 away from node 20", placement, graph, prompt_version="v1").constraint
    assert c.affected_node_ids == [10] and 20 in c.frozen_node_ids


def test_self_reference_becomes_unclear(patch_client):
    graph, placement = big_design()
    reply = dict(GOOD_REPLY, affected_node_ids=[10], reference_node_id=10)
    patch_client(fake_resolved(reply))
    c = cp.parse_constraint_traced("Move node 10 away from node 10", placement, graph, prompt_version="v1").constraint
    assert c.requires_clarification()


def test_net_id_outside_the_graph_becomes_unclear(patch_client):
    graph, placement = big_design()
    reply = dict(GOOD_REPLY, constraint_type="MOVE_TOWARD", reference_type="EDGE", reference_node_id=42)
    patch_client(fake_resolved(reply))
    c = cp.parse_constraint_traced("Pull node 10 toward net 42", placement, graph, prompt_version="v1").constraint
    assert c.requires_clarification()


def test_clear_constraint_with_no_affected_node_becomes_unclear(patch_client):
    graph, placement = big_design()
    patch_client(fake_resolved(dict(GOOD_REPLY, affected_node_ids=[])))
    c = cp.parse_constraint_traced("Move something away from node 20", placement, graph, prompt_version="v1").constraint
    assert c.requires_clarification()


def test_v0_does_not_apply_the_new_guards(patch_client):
    graph, placement = big_design()
    patch_client(fake_resolved(dict(GOOD_REPLY, affected_node_ids=[10, 20], reference_node_id=20)))
    c = cp.parse_constraint_traced("x", placement, graph, prompt_version="v0").constraint
    assert c.affected_node_ids == [10, 20]  # the unchanged old behaviour, kept for before/after measurement


def test_parse_constraint_keeps_its_old_signature_and_return_type(patch_client):
    graph, placement = big_design()
    patch_client(fake_resolved(GOOD_REPLY))
    assert isinstance(cp.parse_constraint("Move node 10 away from node 20", placement, graph), ConstraintObject)


def test_model_id_precedence_argument_then_env_then_default(monkeypatch):
    from shared import llm_client

    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key_for_test")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert llm_client.resolve_llm_client().model == llm_client.GROQ_MODEL
    monkeypatch.setenv("LLM_MODEL", "env-model")
    assert llm_client.resolve_llm_client().model == "env-model"
    assert llm_client.resolve_llm_client(model="arg-model").model == "arg-model"
