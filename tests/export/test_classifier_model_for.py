# =============================================================================
# File: tests/export/test_classifier_model_for.py
# Copyright (c) 2026 Goutam Malakar.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================

"""``sc`` and ``tc``: defaults, no KV cache, and the reference head of the validation."""

from types import SimpleNamespace

import pytest

from model_exporter.export import pipeline_helpers
from model_exporter.export.options import resolve_model_for_defaults
from model_exporter.validation import numeric


@pytest.mark.parametrize(("model_for", "task"), [("sc", "text-classification"), ("TC", "token-classification")])
def test_classifiers_have_their_own_default_task(model_for, task):
    assert resolve_model_for_defaults(model_for, None, None) == (model_for.lower(), task, "transformers")


@pytest.mark.parametrize("model_for", ["sc", "tc"])
def test_classifiers_export_without_a_cache(model_for):
    assert pipeline_helpers._auto_enable_use_cache("org/classifier", model_for, "text-generation-with-past") is False


@pytest.mark.parametrize(
    ("architectures", "expected"),
    [(["BertForTokenClassification"], True), (["BertForSequenceClassification"], False), (None, False)],
)
def test_the_reference_head_follows_the_config(monkeypatch, architectures, expected):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: SimpleNamespace(architectures=architectures))
    assert numeric._is_token_classifier("org/model") is expected
