"""S1.5 backend behaviour: /health fields, DEF export gating, explicit LLM and Yosys failure responses, parser_path,
and the checkpoint encoder registry. Nothing here needs an API key, Yosys, DREAMPlace or OpenROAD."""

import pytest
import torch
from fastapi.testclient import TestClient

import backend.main as backend_main
from backend.main import app
from modules.encoders.de_hnn import DEHNNModel
from modules.generator import checkpoint_io
from modules.generator.network import PlacementBackbone
from modules.intake.yosys_synthesis import YosysSynthesisError
from modules.llm_interaction import error_explainer
from modules.llm_interaction.error_explainer import Explanation
from shared.mocks.mock_circuit_graph import make_mock_circuit_graph
from shared.mocks.mock_placement import make_mock_placement

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_llm_keys(monkeypatch):
    for name in ("GROQ_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)


# ------------------------------------------------------------------------------------------------ /health
def test_health_keeps_old_keys_and_adds_the_new_ones():
    body = client.get("/health").json()
    for old in ("status", "app", "generator_checkpoint_loaded", "generator_checkpoint_metadata"):
        assert old in body
    for new in ("generator_checkpoint_path", "generator_checkpoint_error", "epochs_completed", "encoder_type", "weights",
                "model_variant", "device", "tools", "llm"):
        assert new in body
    assert body["weights"] in ("trained_checkpoint", "untrained") and body["device"] in ("cpu", "cuda")
    assert set(body["tools"]) == {"yosys", "dreamplace", "openroad"}
    for tool in body["tools"].values():
        assert set(tool) == {"available", "path", "reason"}
        assert tool["available"] == (tool["path"] is not None) == (tool["reason"] is None)
    assert body["llm"]["configured"] is False and body["llm"]["provider"] is None


def test_health_reports_the_provider_and_model_when_a_key_is_present(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    llm = client.get("/health").json()["llm"]
    assert llm == {"configured": True, "provider": "groq", "model": "some-model"}


def test_health_without_a_checkpoint_says_untrained(monkeypatch):
    monkeypatch.setattr(backend_main, "_checkpoint_metadata", None)
    body = client.get("/health").json()
    assert body["weights"] == "untrained" and body["generator_checkpoint_path"] is None and body["epochs_completed"] is None


def test_health_with_a_checkpoint_reports_its_fields(monkeypatch):
    monkeypatch.setattr(backend_main, "_checkpoint_metadata", {"encoder_type": "DEHNNEncoder", "epochs_completed": 7})
    body = client.get("/health").json()
    assert (body["weights"], body["epochs_completed"], body["encoder_type"]) == ("trained_checkpoint", 7, "DEHNNEncoder")
    assert body["generator_checkpoint_path"].endswith("checkpoint.pt")


# ------------------------------------------------------------------------------------------------ export-def
def export(graph, placement):
    return client.post("/api/placement/export-def", json={"graph": graph.model_dump(), "placement": placement.model_dump()})


def test_legal_placement_exports_def_text():
    g = make_mock_circuit_graph()
    p = make_mock_placement(g)
    assert p.generation_metadata.is_legalized
    res = export(g, p)
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/plain")
    assert "DESIGN mock_toy_design ;" in res.text and "COMPONENTS 8 ;" in res.text and res.text.rstrip().endswith("END DESIGN")
    assert 'filename="mock_toy_design.def"' in res.headers["content-disposition"]


def test_unlegalized_placement_is_409_even_if_it_happens_to_be_legal():
    g = make_mock_circuit_graph()
    p = make_mock_placement(g)
    p.generation_metadata.is_legalized = False
    res = export(g, p)
    assert res.status_code == 409 and "not legalized" in res.json()["detail"]


def test_legalized_flag_with_violations_is_409():
    g = make_mock_circuit_graph()
    p = make_mock_placement(g)
    for e in p.placements:
        e.x, e.y = 10.0, 10.0
    res = export(g, p)
    assert res.status_code == 409 and "legality violation" in res.json()["detail"]


def test_placement_for_another_design_is_422():
    g = make_mock_circuit_graph()
    p = make_mock_placement(g)
    p.design_name = "something_else"
    assert export(g, p).status_code == 422


def test_filename_header_is_sanitized():
    g = make_mock_circuit_graph().model_copy(update={"design_name": 'we"ird name/x'})
    p = make_mock_placement(g)
    assert 'filename="we_ird_name_x.def"' in export(g, p).headers["content-disposition"]


# ------------------------------------------------------------------------------------------------ draft-rtl
def test_offline_template_is_labelled_not_passed_off_as_llm_output():
    res = client.post("/api/intake/draft-rtl", json={"description": "a counter", "template": "counter"})
    body = res.json()
    assert res.status_code == 200 and "module counter" in body["rtl_code"]
    assert body["rtl_source"] == "offline_template" and "not code written by the language model" in body["rtl_notice"]


def test_model_written_rtl_is_labelled_llm(monkeypatch):
    monkeypatch.setattr(backend_main, "synthesize_from_description", lambda *a, **k: "module m; endmodule")
    body = client.post("/api/intake/draft-rtl", json={"description": "x"}).json()
    assert body == {"rtl_code": "module m; endmodule", "rtl_source": "llm", "rtl_notice": None}


def test_unreachable_llm_is_an_explicit_503(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("LLM RTL generation failed (groq): Connection error.")

    monkeypatch.setattr(backend_main, "synthesize_from_description", boom)
    res = client.post("/api/intake/draft-rtl", json={"description": "a very custom design"})
    body = res.json()
    assert res.status_code == 503 and body["error_code"] == "llm_unreachable"
    assert "Connection error" in body["detail"] and "hint" in body and "rtl_code" not in body


def test_no_credentials_and_no_template_is_still_the_existing_400():
    res = client.post("/api/intake/draft-rtl", json={"description": "something no template matches"})
    assert res.status_code == 400 and "No LLM API key" in res.json()["detail"]


# ------------------------------------------------------------------------------------------------ yosys failure
def fail_yosys(monkeypatch, message="syntax error, unexpected ';' at line 3"):
    def boom(*a, **k):
        raise YosysSynthesisError(message)

    monkeypatch.setattr(backend_main, "run_yosys_synthesis", boom)


def test_yosys_failure_keeps_detail_and_adds_the_llm_explanation(monkeypatch):
    fail_yosys(monkeypatch)
    seen = {}

    def fake_explain(error_text, rtl_code=None, api_key=None):
        seen["args"] = (error_text, rtl_code)
        return Explanation("You have an extra semicolon on line 3.", "llm", None, "groq", "m")

    monkeypatch.setattr(backend_main, "explain_yosys_error", fake_explain)
    res = client.post("/api/intake/synthesize", json={"rtl_code": "module a;;", "design_name": "a"})
    body = res.json()
    assert res.status_code == 422 and body["detail"] == "syntax error, unexpected ';' at line 3"
    assert body["explanation"].startswith("You have an extra semicolon") and body["explanation_source"] == "llm"
    assert body["retry"]["allowed"] is True and body["error_code"] == "yosys_synthesis_failed"
    assert seen["args"] == ("syntax error, unexpected ';' at line 3", "module a;;")


def test_yosys_failure_without_an_llm_says_so_and_invents_nothing(monkeypatch):
    fail_yosys(monkeypatch)
    res = client.post("/api/intake/synthesize", json={"rtl_code": "module a;;", "design_name": "a"})
    body = res.json()
    assert res.status_code == 422 and body["detail"].startswith("syntax error")
    assert body["explanation"] is None and body["explanation_source"] == "unavailable"
    assert "no LLM credentials" in body["explanation_unavailable_reason"] and body["retry"]["allowed"] is True


def test_the_explainer_reports_a_failing_llm_call(monkeypatch):
    class Boom:
        class chat:
            class completions:
                @staticmethod
                def create(**k):
                    raise ConnectionError("down")

    class Resolved:
        client, model, provider = Boom, "m", "groq"

    import shared.llm_client as llm

    monkeypatch.setattr(llm, "resolve_llm_client", lambda api_key=None, model=None: Resolved)
    out = error_explainer.explain_yosys_error("err", "rtl")
    assert out.text is None and out.source == "unavailable" and "ConnectionError: down" in out.reason


def test_the_explainer_truncates_long_inputs_and_returns_the_text(monkeypatch):
    captured = {}

    class Client:
        class chat:
            class completions:
                @staticmethod
                def create(**k):
                    captured.update(k)

                    class R:
                        choices = [type("C", (), {"message": type("M", (), {"content": " Fix line 3. "})()})()]

                    return R

    class Resolved:
        client, model, provider = Client, "m", "groq"

    import shared.llm_client as llm

    monkeypatch.setattr(llm, "resolve_llm_client", lambda api_key=None, model=None: Resolved)
    out = error_explainer.explain_yosys_error("E" * 10_000, "R" * 10_000)
    assert out.text == "Fix line 3." and out.source == "llm"
    prompt = captured["messages"][0]["content"]
    assert prompt.count("E") <= error_explainer.MAX_ERROR_CHARS + 50 and prompt.count("R") <= error_explainer.MAX_RTL_CHARS + 50


# ------------------------------------------------------------------------------------------------ parser_path
def test_edit_response_says_which_parser_ran():
    g = make_mock_circuit_graph()
    p = make_mock_placement(g)
    res = client.post("/api/placement/edit", json={"graph": g.model_dump(), "previous_placement": p.model_dump(),
                                                  "instruction": "Move node_0 away from node_1", "seed": 1})
    body = res.json()
    assert res.status_code == 200 and body["parser_path"] == "heuristic"
    assert "constraint" in body and "diff_report" in body  # existing fields untouched


def test_unclear_edit_also_reports_the_parser_path(monkeypatch):
    from modules.llm_interaction.constraint_parser import ParseOutcome
    from shared.schemas.constraint import ConstraintObject, ConstraintReference

    unclear = ConstraintObject(
        source_request="make it nicer", frozen_node_ids=[0, 1], affected_node_ids=[], constraint_type="UNCLEAR",
        reference=ConstraintReference(type="REGION", value={"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1}),
        strength="SOFT", confidence=0.2,
    )
    monkeypatch.setattr(backend_main, "parse_constraint_traced", lambda *a, **k: ParseOutcome(constraint=unclear, path="llm"))
    g = make_mock_circuit_graph()
    res = client.post("/api/placement/edit", json={"graph": g.model_dump(), "previous_placement": make_mock_placement(g).model_dump(),
                                                  "instruction": "make it nicer", "seed": 1})
    body = res.json()
    assert body["requires_clarification"] is True and body["parser_path"] == "llm" and body["new_placement"] is None


# ------------------------------------------------------------------------------------------------ checkpoint registry
def small_checkpoint(path, **extra):
    torch.save({"backbone_state_dict": PlacementBackbone().state_dict(), "encoder_state_dict": DEHNNModel().state_dict(),
                "train_designs": ["ibm01"], "epochs_completed": 3, **extra}, path)
    return path


def test_registered_dehnn_checkpoint_loads_and_reports_its_encoder_type(tmp_path):
    enc, gen, meta = checkpoint_io.load_trained_pipeline(small_checkpoint(tmp_path / "c.pt", encoder_type="DEHNNEncoder"))
    assert type(enc).__name__ == "DEHNNEncoder" and meta["encoder_type"] == "DEHNNEncoder" and meta["epochs_completed"] == 3


def test_legacy_checkpoint_without_the_key_is_read_as_dehnn(tmp_path):
    _, _, meta = checkpoint_io.load_trained_pipeline(small_checkpoint(tmp_path / "old.pt"))
    assert meta["encoder_type"] == "DEHNNEncoder"


def test_unknown_encoder_type_is_an_explicit_error_naming_the_supported_ones(tmp_path):
    with pytest.raises(checkpoint_io.UnsupportedEncoderTypeError, match="GCNEncoder.*DEHNNEncoder"):
        checkpoint_io.load_trained_pipeline(small_checkpoint(tmp_path / "g.pt", encoder_type="GCNEncoder"))


def test_try_load_does_not_swallow_an_unsupported_encoder(tmp_path):
    with pytest.raises(checkpoint_io.UnsupportedEncoderTypeError):
        checkpoint_io.try_load_trained_pipeline(small_checkpoint(tmp_path / "g.pt", encoder_type="GCNEncoder"))
    assert checkpoint_io.try_load_trained_pipeline(tmp_path / "missing.pt") is None


def test_a_new_encoder_can_register_a_loader_and_duplicates_are_refused(tmp_path):
    sentinel = object()
    checkpoint_io.register_encoder_loader("FakeEncoder")(lambda ckpt: sentinel)
    try:
        enc, _, meta = checkpoint_io.load_trained_pipeline(small_checkpoint(tmp_path / "f.pt", encoder_type="FakeEncoder"))
        assert enc is sentinel and meta["encoder_type"] == "FakeEncoder"
        with pytest.raises(ValueError, match="already registered"):
            checkpoint_io.register_encoder_loader("FakeEncoder")(lambda ckpt: None)
    finally:
        checkpoint_io.ENCODER_LOADERS.pop("FakeEncoder", None)


def test_a_failed_llm_parse_is_reported_next_to_the_heuristic_result(monkeypatch):
    from modules.llm_interaction.constraint_parser import parse_constraint_traced as real

    def traced(*a, **k):
        out = real(*a, **{**k, "api_key": None})
        out.llm_error = "APIConnectionError: Connection error."
        return out

    monkeypatch.setattr(backend_main, "parse_constraint_traced", traced)
    g = make_mock_circuit_graph()
    res = client.post("/api/placement/edit", json={"graph": g.model_dump(), "previous_placement": make_mock_placement(g).model_dump(),
                                                  "instruction": "Move node_0 away from node_1", "seed": 1})
    body = res.json()
    assert body["parser_path"] == "heuristic" and body["parser_llm_error"] == "APIConnectionError: Connection error."
