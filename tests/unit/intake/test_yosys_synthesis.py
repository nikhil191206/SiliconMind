"""Unit tests for Yosys synthesis & JSON parsing (Person D)."""

import pytest

from modules.intake.yosys_synthesis import (
    YosysNotInstalledError,
    find_yosys_executable,
    parse_yosys_json,
    run_yosys_synthesis,
)
from shared.schemas.circuit_graph import CircuitGraph, NodeType

SAMPLE_YOSYS_JSON = {
    "modules": {
        "toy_design": {
            "cells": {
                "SRAM_0": {
                    "type": "SRAM_256x32",
                    "port_directions": {"clk": "input", "dout": "output"},
                    "connections": {"clk": [1], "dout": [2, 3]},
                },
                "U1": {
                    "type": "$_AND_",
                    "port_directions": {"A": "input", "B": "input", "Y": "output"},
                    "connections": {"A": [2], "B": [3], "Y": [4]},
                },
            },
            "ports": {
                "clk": {"direction": "input", "bits": [1]},
                "out": {"direction": "output", "bits": [4]},
            },
        }
    }
}


def test_find_yosys_executable_missing_raises(monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("YOSYS_PATH", raising=False)
    with pytest.raises(YosysNotInstalledError):
        find_yosys_executable()


def test_parse_yosys_json_valid_schema():
    graph = parse_yosys_json(SAMPLE_YOSYS_JSON, design_name="toy_design", die_size=(500.0, 500.0))
    assert isinstance(graph, CircuitGraph)
    assert graph.design_name == "toy_design"
    assert len(graph.nodes) == 2
    assert graph.nodes[0].type == NodeType.MACRO
    assert graph.nodes[1].type == NodeType.STD_CELL
    assert graph.die.width == 500.0
    assert len(graph.hyperedges) > 0


def test_run_yosys_synthesis_missing_yosys_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("YOSYS_PATH", raising=False)
    rtl_file = tmp_path / "test.v"
    rtl_file.write_text("module test; endmodule")

    with pytest.raises(YosysNotInstalledError):
        run_yosys_synthesis(str(rtl_file))


# --- PR #7 review: long JSON strings and narrow OSError handling ------------------------------------------------
import errno as _errno
import json as _json
from pathlib import Path as _Path


def _long_netlist_json() -> str:
    """SAMPLE_YOSYS_JSON padded with a long attribute so the string is far past any OS filename limit (255)."""
    data = _json.loads(SAMPLE_YOSYS_JSON) if isinstance(SAMPLE_YOSYS_JSON, str) else dict(SAMPLE_YOSYS_JSON)
    data["padding"] = "x" * 5000
    return _json.dumps(data)


def test_long_json_string_is_parsed_without_touching_the_filesystem(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("inline JSON must not be checked as a path")

    monkeypatch.setattr(_Path, "is_file", fail)
    graph = parse_yosys_json(_long_netlist_json(), design_name="toy_design")
    assert isinstance(graph, CircuitGraph) and graph.nodes


def test_enametoolong_from_is_file_falls_back_to_json_parsing(monkeypatch):
    def too_long(self):
        raise OSError(_errno.ENAMETOOLONG, "File name too long")

    monkeypatch.setattr(_Path, "is_file", too_long)
    # leading whitespace-free text that does not start with { goes down the path branch first
    with pytest.raises(_json.JSONDecodeError):
        parse_yosys_json("n" * 5000)


def test_other_oserrors_are_not_hidden(monkeypatch):
    def denied(self):
        raise PermissionError(_errno.EACCES, "Permission denied")

    monkeypatch.setattr(_Path, "is_file", denied)
    with pytest.raises(PermissionError):
        parse_yosys_json("some/netlist.json")


def test_json_file_path_still_works(tmp_path):
    p = tmp_path / "netlist.json"
    p.write_text(SAMPLE_YOSYS_JSON if isinstance(SAMPLE_YOSYS_JSON, str) else _json.dumps(SAMPLE_YOSYS_JSON))
    assert parse_yosys_json(str(p), design_name="toy_design").nodes
    assert parse_yosys_json(p, design_name="toy_design").nodes


def test_missing_path_object_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        parse_yosys_json(tmp_path / "missing.json")

