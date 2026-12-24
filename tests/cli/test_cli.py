# =============================================================================
# File: test_cli.py
# Date: 2026-04-18
# Copyright (c) 2026 Goutam Malakar.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================

import textwrap

import pytest


def test_direct_flags_mode_is_rejected(cli_module):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(
            [
                "--model-name",
                "sentence-transformers/all-MiniLM-L6-v2",
                "--task",
                "feature-extraction",
            ]
        )

    assert captured["calls"] == []


def test_export_subcommand_uses_canonical_cli_names(cli_module, monkeypatch, tmp_path):
    module, captured = cli_module
    onnx_dir = tmp_path / "onnx-output"
    monkeypatch.setenv("ONNX_PATH", str(onnx_dir))

    module.main(
        [
            "export",
            "--model-name",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--task",
            "feature-extraction",
            "--model-for",
            "fe",
            "--opset-version",
            "17",
            "--trust-remote-code",
            "--use-sub-process",
            "--cleanup",
            "--prune-canonical",
        ]
    )

    assert captured["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert captured["task"] == "feature-extraction"
    assert captured["model_for"] == "fe"
    assert captured["opset_version"] == 17
    assert captured["trust_remote_code"] is True
    assert captured["use_subprocess"] is True
    assert captured["cleanup"] is True
    assert captured["prune_canonical"] is True
    assert captured["onnx_path"] == str(onnx_dir)


def test_export_subcommand_forwards_to_export_pipeline(cli_module, monkeypatch, tmp_path):
    module, captured = cli_module
    onnx_dir = tmp_path / "onnx-output"
    monkeypatch.setenv("ONNX_PATH", str(onnx_dir))

    module.main(
        [
            "export",
            "--model-name",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--task",
            "feature-extraction",
            "--model-for",
            "fe",
            "--opset-version",
            "17",
        ]
    )

    assert captured["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert captured["task"] == "feature-extraction"
    assert captured["model_for"] == "fe"
    assert captured["opset_version"] == 17
    assert captured["onnx_path"] == str(onnx_dir)


def test_export_subcommand_defaults_task_and_library_from_model_for(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "microsoft/phi-2",
            "--model-for",
            "llm",
        ]
    )

    assert captured["model_for"] == "llm"
    assert captured["task"] == "text-generation-with-past"
    assert captured["library"] == "transformers"


def test_export_subcommand_defaults_task_and_library_from_vision_model_for(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "google/vit-base-patch16-224",
            "--model-for",
            "vision",
        ]
    )

    assert captured["model_for"] == "vision"
    assert captured["task"] == "feature-extraction"
    assert captured["library"] == "transformers"


def test_export_subcommand_defaults_task_and_library_from_vlm_model_for(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "llava-hf/llava-1.5-7b-hf",
            "--model-for",
            "vlm",
        ]
    )

    assert captured["model_for"] == "vlm"
    assert captured["task"] == "text-generation-with-past"
    assert captured["library"] == "transformers"


def test_export_subcommand_keeps_user_task_and_library(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "t5-small",
            "--model-for",
            "s2s",
            "--task",
            "text2text-generation-with-past",
            "--library",
            "custom-library",
        ]
    )

    assert captured["task"] == "text2text-generation-with-past"
    assert captured["library"] == "custom-library"


def test_export_subcommand_forwards_huggingface_hub_token(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--task",
            "feature-extraction",
            "--huggingface_hub_token",
            "hf_test",
        ]
    )

    assert captured["huggingface_hub_token"] == "hf_test"


def test_export_subcommand_forwards_memory_threshold(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--task",
            "feature-extraction",
            "--min-free-memory-gb",
            "4.5",
            "--require-sufficient-memory",
        ]
    )

    assert captured["min_free_memory_gb"] == 4.5
    assert captured["require_sufficient_memory"] is True


def test_export_subcommand_forwards_quantize(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--task",
            "feature-extraction",
            "--quantize",
            "dynamic_int8",
        ]
    )

    assert captured["quantize"] == "dynamic_int8"


def test_export_subcommand_normalizes_quantize_both(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--task",
            "feature-extraction",
            "--quantize",
            "both",
        ]
    )

    assert captured["quantize"] is True


def test_export_subcommand_accepts_optimization_options_when_enabled(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "test-model",
            "--task",
            "feature-extraction",
            "--optimize",
            "--optimization-level",
            "2",
            "--portable",
        ]
    )

    assert captured["optimize"] is True
    assert captured["optimization_level"] == 2
    assert captured["portable"] is True


def test_export_subcommand_accepts_llm_only_options_for_llms(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "test-model",
            "--task",
            "text-generation-with-past",
            "--model-for",
            "llm",
            "--merge",
            "--no-local-prep",
        ]
    )

    assert captured["model_for"] == "llm"
    assert captured["merge"] is True
    assert captured["no_local_prep"] is True


def test_batch_subcommand_runs_recommended_preset(cli_module, monkeypatch, tmp_path):
    module, captured = cli_module
    onnx_dir = tmp_path / "onnx-output"
    monkeypatch.setenv("ONNX_PATH", str(onnx_dir))

    module.main(["batch", "--preset", "recommended", "--min-free-memory-gb", "0"])

    assert len(captured["calls"]) == 2
    assert captured["calls"][0]["model_name"] == "BAAI/bge-base-en-v1.5"
    assert captured["calls"][1]["model_name"] == "cross-encoder/ms-marco-MiniLM-L-12-v2"
    assert captured["calls"][0]["onnx_path"] == str(onnx_dir)


def test_batch_subcommand_loads_custom_config(cli_module, tmp_path):
    module, captured = cli_module
    config_path = tmp_path / "batch-config.yaml"
    config_path.write_text(
        textwrap.dedent(
            """
            {
              "batch_presets": {
                "custom": [
                  {
                    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                    "model_for": "fe",
                    "huggingface_hub_token": "hf_test",
                    "optimize": true,
                    "optimization_level": 2,
                    "quantize": "fp16"
                  }
                ]
              }
            }
            """
        ).strip(),
        encoding="utf-8",
    )

    module.main(
        [
            "batch",
            "--config",
            str(config_path),
            "--preset",
            "custom",
            "--min-free-memory-gb",
            "0",
        ]
    )

    assert len(captured["calls"]) == 1
    assert captured["calls"][0]["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert captured["calls"][0]["task"] == "feature-extraction"
    assert captured["calls"][0]["library"] == "transformers"
    assert captured["calls"][0]["huggingface_hub_token"] == "hf_test"
    assert captured["calls"][0]["optimize"] is True
    assert captured["calls"][0]["optimization_level"] == 2
    assert captured["calls"][0]["quantize"] == "fp16"


def test_batch_subcommand_applies_optimization_level_override(cli_module, monkeypatch):
    module, captured = cli_module
    monkeypatch.delenv("ONNX_PATH", raising=False)

    module.main(
        [
            "batch",
            "--preset",
            "recommended",
            "--min-free-memory-gb",
            "0",
            "--optimize",
            "--optimization-level",
            "2",
        ]
    )

    assert len(captured["calls"]) == 2
    assert captured["calls"][0]["optimize"] is True
    assert captured["calls"][0]["optimization_level"] == 2
    assert captured["calls"][1]["optimization_level"] == 2


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--optimization-level", "2"],
        ["--portable"],
        ["--prune-canonical"],
        ["--no-local-prep"],
    ],
)
def test_batch_subcommand_rejects_invalid_global_options(cli_module, extra_args):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(["batch", "--preset", "recommended", *extra_args])

    assert captured["calls"] == []


def test_batch_subcommand_rejects_global_skip_validator_for_validator_entries(
    cli_module,
):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(
            [
                "batch",
                "--preset",
                "recommended",
                "--skip-validator",
                "--min-free-memory-gb",
                "0",
            ]
        )

    assert captured["calls"] == []


def test_validate_subcommand_forwards_to_validator(cli_module):
    module, captured = cli_module

    rc = module.main(
        [
            "validate",
            "--model-dir",
            "onnx/models/fe/all-MiniLM-L6-v2",
            "--reference-model",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--device",
            "cpu",
            "--atol",
            "0.001",
            "--rtol",
            "0.01",
            "--normalize-embeddings",
        ]
    )

    assert rc == 0
    assert captured["validate_argv"] == [
        "--model-dir",
        "onnx/models/fe/all-MiniLM-L6-v2",
        "--reference-model",
        "sentence-transformers/all-MiniLM-L6-v2",
        "--device",
        "cpu",
        "--atol",
        "0.001",
        "--rtol",
        "0.01",
        "--normalize-embeddings",
    ]


def test_optimize_subcommand_forwards_to_optimizer(cli_module):
    module, captured = cli_module

    rc = module.main(
        [
            "optimize",
            "--model-dir",
            "onnx/models/fe/all-MiniLM-L6-v2",
            "--model-for",
            "fe",
            "--optimization-level",
            "2",
            "--portable",
        ]
    )

    assert rc == 0
    assert captured["optimize_call"] == {
        "model_dir": "onnx/models/fe/all-MiniLM-L6-v2",
        "model_for": "fe",
        "logger_name": "model_exporter.optimize",
        "optimization_level": 2,
        "portable": True,
    }


def test_optimize_subcommand_rejects_an_unknown_model_for(cli_module):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(
            [
                "optimize",
                "--model-dir",
                "onnx/models/ranker/test-model",
                "--model-for",
                "classifier",
            ]
        )

    assert captured.get("optimize_call") is None


@pytest.mark.parametrize(
    "invalid_flag",
    [
        "--model_for",
        "--trust_remote_code",
        "--opset_version",
        "--prune_canonical",
        "--use_sub_process",
        "--pack-single-threshold-mb",
        "--low-memory-env",
    ],
)
def test_invalid_export_flags_are_rejected(cli_module, invalid_flag):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(
            [
                "export",
                "--model-name",
                "test-model",
                "--task",
                "feature-extraction",
                invalid_flag,
            ]
        )

    assert captured["calls"] == []


def test_unknown_model_for_is_rejected_with_clear_error(cli_module, capsys):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(
            [
                "export",
                "--model-name",
                "test-model",
                "--model-for",
                "classifier",
            ]
        )

    assert captured["calls"] == []
    assert "Unknown --model-for value" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--portable"],
        ["--optimization-level", "2"],
        ["--prune-canonical"],
        ["--skip-validator", "--require-validator"],
        ["--skip-validator", "--normalize-embeddings"],
        ["--require-sufficient-memory"],
        ["--no-local-prep"],
        ["--merge"],
    ],
)
def test_invalid_export_option_combinations_are_rejected(cli_module, extra_args):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(
            [
                "export",
                "--model-name",
                "test-model",
                "--task",
                "feature-extraction",
                *extra_args,
            ]
        )

    assert captured["calls"] == []


@pytest.mark.parametrize(
    "argv",
    [
        [
            "export",
            "--model-name",
            "test-model",
            "--task",
            "feature-extraction",
            "--optimize",
            "--optimization-level",
            "42",
        ],
        [
            "optimize",
            "--model-dir",
            "onnx/models/fe/all-MiniLM-L6-v2",
            "--model-for",
            "fe",
            "--optimization-level",
            "42",
        ],
        [
            "batch",
            "--preset",
            "recommended",
            "--optimization-level",
            "42",
        ],
    ],
)
def test_invalid_optimization_levels_are_rejected(cli_module, argv):
    module, captured = cli_module

    with pytest.raises(SystemExit):
        module.main(argv)

    assert captured["calls"] == []


def test_export_subcommand_forwards_int4_with_replace(cli_module):
    module, captured = cli_module

    module.main(
        [
            "export",
            "--model-name",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "--model-for",
            "llm",
            "--quantize",
            "int4",
            "--quantize-replace",
        ]
    )

    assert captured["quantize"] == "int4"
    assert captured["quantize_replace"] is True


def test_export_subcommand_refuses_replace_without_one_type(cli_module):
    module, _captured = cli_module

    with pytest.raises(SystemExit):
        module.main(
            [
                "export",
                "--model-name",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "--model-for",
                "llm",
                "--quantize",
                "both",
                "--quantize-replace",
            ]
        )
