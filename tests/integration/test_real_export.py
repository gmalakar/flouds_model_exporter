# =============================================================================
# File: tests/integration/test_real_export.py
# Copyright (c) 2026 Goutam Malakar.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================

"""Real exports: download a tiny model, export it, and run the result.

The unit suite replaces the exporter, the hub and the file helpers with fakes, so it
cannot show that an export works. These tests can. They need network access and the
full runtime stack, so they only run when asked for::

    pytest -m integration tests/integration
"""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

TINY_MODEL = "hf-internal-testing/tiny-random-BertModel"


@pytest.fixture()
def isolated_hub(tmp_path, monkeypatch):
    """A private Hugging Face home, so the run neither uses nor leaves credentials."""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "ONNX_PATH"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.mark.parametrize("use_subprocess", [False, True], ids=["in-process", "subprocess"])
def test_tiny_model_exports_and_runs(isolated_hub, use_subprocess):
    import numpy
    import onnxruntime

    from model_exporter import export

    output = Path(export(model_name=TINY_MODEL, model_for="fe", onnx_path=str(isolated_hub / "onnx"), use_subprocess=use_subprocess, force=True))

    assert output == isolated_hub / "onnx" / "models" / "fe" / "tiny-random-BertModel"
    assert (output / "model.onnx").is_file()
    assert (output / "config.json").is_file()
    assert not (output / ".export.lock").exists(), "the lock must be released"
    assert not (output / "export_fallback.json").exists(), "a plain export must not need a fallback"

    session = onnxruntime.InferenceSession(str(output / "model.onnx"), providers=["CPUExecutionProvider"])
    feed = {item.name: numpy.ones((1, 4), dtype=numpy.int64) for item in session.get_inputs()}
    hidden = session.run(None, feed)[0]
    assert hidden.shape[:2] == (1, 4)
    assert numpy.isfinite(hidden).all()

    # Nothing about the caller's credentials or environment changed.
    assert "HF_TOKEN" not in os.environ and "HUGGINGFACE_HUB_TOKEN" not in os.environ
    assert not list((isolated_hub / "hf_home").glob("token")) and not list((isolated_hub / "hf_home").glob("stored_tokens"))


@pytest.mark.parametrize(
    ("model_for", "model", "rank"),
    [
        ("sc", "hf-internal-testing/tiny-random-BertForSequenceClassification", 2),
        ("tc", "hf-internal-testing/tiny-random-BertForTokenClassification", 3),
    ],
)
def test_classifiers_export_with_their_logits(isolated_hub, model_for, model, rank):
    import numpy
    import onnxruntime

    from model_exporter import export

    output = Path(export(model_name=model, model_for=model_for, onnx_path=str(isolated_hub / "onnx"), force=True))

    assert output.parent == isolated_hub / "onnx" / "models" / model_for
    session = onnxruntime.InferenceSession(str(output / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_outputs()] == ["logits"]
    feed = {item.name: numpy.ones((2, 5), dtype=numpy.int64) for item in session.get_inputs()}
    logits = session.run(None, feed)[0]
    assert logits.ndim == rank and logits.shape[0] == 2


def test_existing_export_is_reused_without_force(isolated_hub):
    from model_exporter import export

    first = export(model_name=TINY_MODEL, model_for="fe", onnx_path=str(isolated_hub / "onnx"))
    stamp = (Path(first) / "model.onnx").stat().st_mtime_ns
    second = export(model_name=TINY_MODEL, model_for="fe", onnx_path=str(isolated_hub / "onnx"))
    assert second == first
    assert (Path(second) / "model.onnx").stat().st_mtime_ns == stamp


def test_missing_model_fails_with_a_reason(isolated_hub):
    from model_exporter import export
    from model_exporter.errors import ExporterError, ExportFailedError

    with pytest.raises(ExporterError) as raised:
        export(model_name="hf-internal-testing/this-model-does-not-exist-flouds", model_for="fe", onnx_path=str(isolated_hub / "onnx"))

    assert isinstance(raised.value, ExportFailedError)
    message = str(raised.value)
    assert message.startswith("All export attempts failed for model hf-internal-testing/this-model-does-not-exist-flouds")
    assert len(message) > len("All export attempts failed for model hf-internal-testing/this-model-does-not-exist-flouds"), "the reason is missing"
    # A failed export leaves no half-written model directory behind.
    assert not (isolated_hub / "onnx" / "models" / "fe" / "this-model-does-not-exist-flouds" / "model.onnx").exists()


TINY_DECODER = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def test_tiny_decoder_exports_as_one_int4_graph(isolated_hub):
    """2.1.0: a merged decoder quantized to weight-only 4-bit in place keeps one
    model.onnx that runs with its KV cache inputs (CPU; MatMulNBits also has CUDA kernels)."""
    import numpy
    import onnx
    import onnxruntime

    from model_exporter import export

    output = Path(
        export(
            model_name=TINY_DECODER,
            model_for="llm",
            onnx_path=str(isolated_hub / "onnx"),
            merge=True,
            quantize="int4",
            quantize_replace=True,
            skip_validator=True,
            force=True,
        )
    )

    assert sorted(p.name for p in output.glob("*.onnx")) == ["model.onnx"]
    assert not list(output.glob("*.int4.onnx")) and not list(output.glob("*_data"))
    # 2.1.1: the tokenizer is saved (fast one; the slow LlamaTokenizer needs sentencepiece)
    assert (output / "tokenizer.json").is_file()
    ops = [node.op_type for node in onnx.load(str(output / "model.onnx")).graph.node]
    assert "MatMulNBits" in ops

    session = onnxruntime.InferenceSession(str(output / "model.onnx"), providers=["CPUExecutionProvider"])
    feed = {}
    for item in session.get_inputs():
        if item.name.startswith("past_key_values"):
            # [batch, heads, past length, head size]: an empty cache for the first step
            feed[item.name] = numpy.zeros((1, item.shape[1], 0, item.shape[3]), dtype=numpy.float32)
        elif item.name == "position_ids":
            feed[item.name] = numpy.arange(4, dtype=numpy.int64)[None, :]
        else:
            feed[item.name] = numpy.ones((1, 4), dtype=numpy.int64)
    logits = session.run(["logits"], feed)[0]
    assert logits.shape[:2] == (1, 4)
    assert numpy.isfinite(logits).all()
