# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""Post-export quantization: int4 (weight-only MatMulNBits), variants beside the
exported graph, and replacing the graph in place (one type only)."""

from __future__ import annotations

import logging
import os

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx_ir")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from model_exporter.export.pipeline_helpers import _quantize_types, _run_quantization_step  # noqa: E402

LOG = logging.getLogger("test-quantization")
DIM = 64


def _matmul_model(path: str, *, external: bool = False) -> np.ndarray:
    """A graph ``y = x @ W`` with a constant 64x64 weight; returns W."""
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((DIM, DIM)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["y"])],
        "mm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, DIM])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, DIM])],
        initializer=[numpy_helper.from_array(weight, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    if external:
        onnx.save_model(model, path, save_as_external_data=True, location=os.path.basename(path) + "_data", size_threshold=0)
    else:
        onnx.save_model(model, path)
    return weight


def _run(path: str) -> np.ndarray:
    x = np.ones((1, DIM), dtype=np.float32)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, {"x": x})[0]


def test_int4_replaces_the_graph_in_place(tmp_path):
    src = str(tmp_path / "model.onnx")
    weight = _matmul_model(src, external=True)
    assert (tmp_path / "model.onnx_data").is_file()

    _run_quantization_step(str(tmp_path), "int4", {}, LOG, replace=True)

    # One graph, the original name; the fp32 graph and its data are gone.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.onnx"]
    ops = {node.op_type for node in onnx.load(src).graph.node}
    assert "MatMulNBits" in ops and "MatMul" not in ops
    expected = np.ones((1, DIM), dtype=np.float32) @ weight
    np.testing.assert_allclose(_run(src), expected, rtol=0.2, atol=1.5)


def test_variants_sit_beside_the_graph_without_replace(tmp_path):
    src = str(tmp_path / "model.onnx")
    _matmul_model(src)

    _run_quantization_step(str(tmp_path), "int4", {}, LOG)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.int4.onnx", "model.onnx"]
    assert {n.op_type for n in onnx.load(src).graph.node} == {"MatMul"}


def test_replace_needs_one_type_and_known_types(tmp_path):
    _matmul_model(str(tmp_path / "model.onnx"))
    with pytest.raises(ValueError, match="exactly one"):
        _run_quantization_step(str(tmp_path), True, {}, LOG, replace=True)
    with pytest.raises(ValueError, match="Unknown quantization"):
        _quantize_types("int3")
    assert _quantize_types(True) == ["dynamic_int8", "fp16"]
    assert _quantize_types(False) == []


def test_a_failed_quantization_raises_only_with_replace(tmp_path, monkeypatch):
    from model_exporter.export import pipeline_helpers

    def broken(src, dst):
        raise RuntimeError("no quantizer")

    monkeypatch.setitem(pipeline_helpers._QUANTIZERS, "int4", broken)
    src = tmp_path / "model.onnx"
    _matmul_model(str(src))
    _run_quantization_step(str(tmp_path), "int4", {}, LOG)  # logged, not raised
    with pytest.raises(RuntimeError, match="no quantizer"):
        _run_quantization_step(str(tmp_path), "int4", {}, LOG, replace=True)
    assert src.is_file()
