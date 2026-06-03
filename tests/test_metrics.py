import json

import pytest

from pico import metrics as metrics_module
from pico.metrics import (
    HUMAN_INTERVENTION_METRICS_SCHEMA,
    HUMAN_INTERVENTION_METRICS_SCHEMA_VERSION,
    MODEL_ROI_METRICS_SCHEMA,
    MODEL_ROI_METRICS_SCHEMA_VERSION,
    TOOL_QUALITY_METRICS_SCHEMA,
    TOOL_QUALITY_METRICS_SCHEMA_VERSION,
    aggregate_run_artifacts,
    collect_resume_metrics,
    derive_human_intervention_metrics,
    derive_model_roi_metrics,
    derive_tool_quality_metrics,
    estimate_model_cost_usd,
    run_context_ablation_v2,
    run_memory_ablation_v2,
    run_recovery_ablation_v2,
    render_large_scale_experiment_report,
    render_resume_metrics_markdown,
    validate_human_intervention_metrics_schema,
    validate_model_roi_metrics_schema,
    validate_tool_quality_metrics_schema,
    write_benchmark_core_report,
)


def test_provider_profile_prefers_pico_openai_namespace_from_project_env(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "PICO_OPENAI_API_KEY=sk-project-openai",
                "PICO_OPENAI_MODEL=project-openai-model",
                "PICO_OPENAI_API_BASE=https://project-openai.example/v1",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-legacy-openai")
    monkeypatch.setenv("OPENAI_MODEL", "legacy-openai-model")
    monkeypatch.setenv("OPENAI_API_BASE", "https://legacy-openai.example/v1")

    profile = metrics_module._provider_profile("gpt")

    assert profile["status"] == "ready"
    assert profile["api_key"] == "sk-project-openai"
    assert profile["model"] == "project-openai-model"
    assert profile["base_url"] == "https://project-openai.example/v1"


def test_provider_profile_prefers_pico_anthropic_namespace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PICO_ANTHROPIC_API_KEY", "sk-pico-anthropic")
    monkeypatch.setenv("PICO_ANTHROPIC_MODEL", "pico-anthropic-model")
    monkeypatch.setenv("PICO_ANTHROPIC_API_BASE", "https://pico-anthropic.example/v1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-legacy-anthropic")
    monkeypatch.setenv("ANTHROPIC_MODEL", "legacy-anthropic-model")
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://legacy-anthropic.example/v1")

    profile = metrics_module._provider_profile("claude")

    assert profile["status"] == "ready"
    assert profile["api_key"] == "sk-pico-anthropic"
    assert profile["model"] == "pico-anthropic-model"
    assert profile["base_url"] == "https://pico-anthropic.example/v1"


def test_provider_profile_reports_pico_or_legacy_missing_reason(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PICO_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PICO_ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert metrics_module._provider_profile("gpt") == {
        "provider": "gpt",
        "status": "blocked",
        "reason": "PICO_OPENAI_API_KEY or OPENAI_API_KEY missing",
    }
    assert metrics_module._provider_profile("claude") == {
        "provider": "claude",
        "status": "blocked",
        "reason": "PICO_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY missing",
    }


def test_derive_tool_quality_metrics_matches_schema_and_rates():
    status_counts = {"ok": 6, "error": 2, "rejected": 1, "partial_success": 1, "unknown": 3}
    error_code_counts = {
        "invalid_arguments": 1,
        "tool_failed": 1,
        "approval_denied": 1,
        "tool_partial_success": 1,
    }
    security_event_counts = {"approval_denied": 1, "read_only_block": 1, "path_escape": 1}

    metrics = derive_tool_quality_metrics(status_counts, error_code_counts, security_event_counts)

    assert set(metrics) == set(TOOL_QUALITY_METRICS_SCHEMA)
    assert validate_tool_quality_metrics_schema(metrics) is metrics
    assert metrics["schema_version"] == TOOL_QUALITY_METRICS_SCHEMA_VERSION
    assert metrics["tool_call_count"] == 13
    assert metrics["tool_ok_count"] == 6
    assert metrics["tool_error_count"] == 2
    assert metrics["tool_rejected_count"] == 1
    assert metrics["tool_partial_success_count"] == 1
    assert metrics["tool_error_rate"] == 2 / 13
    assert metrics["tool_rejected_rate"] == 1 / 13
    assert metrics["tool_partial_success_rate"] == 1 / 13
    assert metrics["tool_non_ok_rate"] == 4 / 13
    assert metrics["tool_error_code_counts"] == error_code_counts
    assert metrics["tool_error_code_rates"]["invalid_arguments"] == 1 / 13
    assert metrics["human_intervention_count"] == 2
    assert metrics["human_intervention_rate"] == 2 / 13


def test_derive_tool_quality_metrics_zero_tools_returns_zero_rates():
    metrics = derive_tool_quality_metrics({}, {}, {})

    assert metrics["tool_call_count"] == 0
    assert metrics["tool_error_rate"] == 0.0
    assert metrics["tool_rejected_rate"] == 0.0
    assert metrics["tool_partial_success_rate"] == 0.0
    assert metrics["tool_non_ok_rate"] == 0.0
    assert metrics["human_intervention_rate"] == 0.0


def test_validate_tool_quality_metrics_schema_rejects_missing_or_wrong_fields():
    metrics = derive_tool_quality_metrics({"ok": 1}, {}, {})
    missing = dict(metrics)
    missing.pop("tool_call_count")
    try:
        validate_tool_quality_metrics_schema(missing)
    except ValueError as exc:
        assert "tool_call_count" in str(exc)
    else:
        raise AssertionError("missing field should fail schema validation")

    wrong_type = dict(metrics)
    wrong_type["tool_error_rate"] = 0
    try:
        validate_tool_quality_metrics_schema(wrong_type)
    except ValueError as exc:
        assert "tool_error_rate" in str(exc)
    else:
        raise AssertionError("wrong field type should fail schema validation")

    bad_count_value = dict(metrics)
    bad_count_value["tool_error_code_counts"] = {"tool_failed": 1.0}
    try:
        validate_tool_quality_metrics_schema(bad_count_value)
    except ValueError as exc:
        assert "tool_error_code_counts[tool_failed]" in str(exc)
    else:
        raise AssertionError("non-int error code count should fail schema validation")

    bad_rate_value = dict(metrics)
    bad_rate_value["tool_error_code_rates"] = {"tool_failed": 1}
    try:
        validate_tool_quality_metrics_schema(bad_rate_value)
    except ValueError as exc:
        assert "tool_error_code_rates[tool_failed]" in str(exc)
    else:
        raise AssertionError("non-float error code rate should fail schema validation")


def test_aggregate_run_artifacts_includes_tool_quality_schema(tmp_path):
    runs_root = tmp_path / ".pico" / "runs"
    run_dir = runs_root / "run_x"
    run_dir.mkdir(parents=True)
    (run_dir / "report.json").write_text(
        json.dumps({"tool_steps": 4, "attempts": 1, "prompt_metadata": {}, "stop_reason": "final_answer_returned"}),
        encoding="utf-8",
    )
    events = [
        {"event": "tool_executed", "name": "read_file", "tool_status": "ok", "duration_ms": 1},
        {
            "event": "tool_executed",
            "name": "run_shell",
            "tool_status": "error",
            "tool_error_code": "tool_failed",
            "duration_ms": 2,
        },
        {
            "event": "tool_executed",
            "name": "write_file",
            "tool_status": "rejected",
            "tool_error_code": "approval_denied",
            "security_event_type": "approval_denied",
            "duration_ms": 3,
        },
        {
            "event": "tool_executed",
            "name": "run_shell",
            "tool_status": "partial_success",
            "tool_error_code": "tool_partial_success",
            "security_event_type": "read_only_block",
            "duration_ms": 4,
        },
    ]
    (run_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    result = aggregate_run_artifacts(runs_root)
    tool_quality = result["tool_quality"]

    assert result["tool_status_counts"] == {
        "ok": 1,
        "error": 1,
        "rejected": 1,
        "partial_success": 1,
    }
    assert result["tool_error_code_counts"] == {
        "tool_failed": 1,
        "approval_denied": 1,
        "tool_partial_success": 1,
    }
    assert result["security_event_counts"] == {"approval_denied": 1, "read_only_block": 1}
    assert validate_tool_quality_metrics_schema(tool_quality) is tool_quality
    assert tool_quality["schema_version"] == 1
    assert tool_quality["tool_call_count"] == 4
    assert tool_quality["tool_error_rate"] == 0.25
    assert tool_quality["tool_rejected_rate"] == 0.25
    assert tool_quality["tool_partial_success_rate"] == 0.25
    assert tool_quality["tool_non_ok_rate"] == 0.75
    assert tool_quality["human_intervention_count"] == 2
    assert tool_quality["human_intervention_rate"] == 0.5


def test_aggregate_run_artifacts_includes_context_diagnostics_trends(tmp_path):
    runs_root = tmp_path / ".pico" / "runs"
    run_a = runs_root / "run_a"
    run_b = runs_root / "run_b"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)
    (run_a / "report.json").write_text(
        json.dumps(
            {
                "tool_steps": 2,
                "attempts": 1,
                "stop_reason": "final_answer_returned",
                "prompt_metadata": {
                    "context_diagnostics": {
                        "reduction_hits_by_section": {"history": 3, "relevant_memory": 1},
                        "dominant_reduction_section": "history",
                        "dropped_history_by_grade": {"noise": 4},
                        "dropped_history_by_role": {"assistant": 3, "tool": 1},
                        "reduced_history_by_grade": {"normal": 2},
                        "reduced_history_by_role": {"tool": 2},
                        "dominant_dropped_grade": "noise",
                        "dominant_dropped_role": "assistant",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_b / "report.json").write_text(
        json.dumps(
            {
                "tool_steps": 1,
                "attempts": 1,
                "stop_reason": "final_answer_returned",
                "prompt_metadata": {
                    "context_diagnostics": {
                        "reduction_hits_by_section": {"history": 1, "memory": 2},
                        "dominant_reduction_section": "memory",
                        "dropped_history_by_grade": {"noise": 1, "normal": 1},
                        "dropped_history_by_role": {"assistant": 1, "user": 1},
                        "reduced_history_by_grade": {"normal": 1, "important": 1},
                        "reduced_history_by_role": {"tool": 1, "assistant": 1},
                        "dominant_dropped_grade": "noise",
                        "dominant_dropped_role": "assistant",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_a / "trace.jsonl").write_text("", encoding="utf-8")
    (run_b / "trace.jsonl").write_text("", encoding="utf-8")

    result = aggregate_run_artifacts(runs_root)
    diagnostics = result["context_diagnostics"]

    assert diagnostics["runs_with_context_diagnostics"] == 2
    assert diagnostics["context_diagnostics_coverage_rate"] == 1.0
    assert diagnostics["reduction_hits_by_section"] == {
        "history": 4,
        "relevant_memory": 1,
        "memory": 2,
    }
    assert diagnostics["dominant_reduction_section_counts"] == {"history": 1, "memory": 1}
    assert diagnostics["dominant_reduction_section"] == "history"
    assert diagnostics["dropped_history_by_grade"] == {"noise": 5, "normal": 1}
    assert diagnostics["dropped_history_by_role"] == {"assistant": 4, "tool": 1, "user": 1}
    assert diagnostics["reduced_history_by_grade"] == {"normal": 3, "important": 1}
    assert diagnostics["reduced_history_by_role"] == {"tool": 3, "assistant": 1}
    assert diagnostics["dominant_dropped_grade_counts"] == {"noise": 2}
    assert diagnostics["dominant_dropped_role_counts"] == {"assistant": 2}
    assert diagnostics["dominant_dropped_grade"] == "noise"
    assert diagnostics["dominant_dropped_role"] == "assistant"


def test_aggregate_run_artifacts_leaves_dominant_reduction_blank_when_no_reductions(tmp_path):
    runs_root = tmp_path / ".pico" / "runs"
    run_dir = runs_root / "run_a"
    run_dir.mkdir(parents=True)
    (run_dir / "report.json").write_text(
        json.dumps(
            {
                "tool_steps": 1,
                "attempts": 1,
                "stop_reason": "final_answer_returned",
                "prompt_metadata": {
                    "context_diagnostics": {
                        "reduction_hits_by_section": {"history": 0, "memory": 0},
                        "dominant_reduction_section": "",
                        "dropped_history_by_grade": {},
                        "dropped_history_by_role": {},
                        "reduced_history_by_grade": {},
                        "reduced_history_by_role": {},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "trace.jsonl").write_text("", encoding="utf-8")

    diagnostics = aggregate_run_artifacts(runs_root)["context_diagnostics"]

    assert diagnostics["reduction_hits_by_section"] == {"history": 0, "memory": 0}
    assert diagnostics["dominant_reduction_section"] == ""


def test_aggregate_run_artifacts_includes_skills_diagnostics_trends(tmp_path):
    runs_root = tmp_path / ".pico" / "runs"
    run_a = runs_root / "run_a"
    run_b = runs_root / "run_b"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)
    (run_a / "report.json").write_text(
        json.dumps(
            {
                "tool_steps": 2,
                "attempts": 1,
                "stop_reason": "final_answer_returned",
                "prompt_metadata": {
                    "skills_diagnostics": {
                        "skill_proposed_count": 2,
                        "skill_load_count": 2,
                        "loaded_skill_names": ["policy_guard", "python_test_debug"],
                        "loaded_skill_kinds": ["policy", "execution"],
                        "routing_reject_reasons": {"blocked_by_dont_use_when": 1},
                        "permission_reject_reasons": {"read_only_external_write": 1},
                        "injected_skill_chars": 420,
                        "multi_skill_load": True,
                        "sticky_kept_count": 2,
                        "sticky_released_count": 0,
                        "skills_detail_budget_reject_count": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_b / "report.json").write_text(
        json.dumps(
            {
                "tool_steps": 1,
                "attempts": 1,
                "stop_reason": "final_answer_returned",
                "prompt_metadata": {
                    "skills_diagnostics": {
                        "skill_proposed_count": 1,
                        "skill_load_count": 1,
                        "loaded_skill_names": ["python_test_debug"],
                        "loaded_skill_kinds": ["execution"],
                        "routing_reject_reasons": {"no_positive_match": 1},
                        "permission_reject_reasons": {},
                        "injected_skill_chars": 180,
                        "multi_skill_load": False,
                        "sticky_kept_count": 1,
                        "sticky_released_count": 1,
                        "skills_detail_budget_reject_count": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run_a / "trace.jsonl").write_text("", encoding="utf-8")
    (run_b / "trace.jsonl").write_text("", encoding="utf-8")

    result = aggregate_run_artifacts(runs_root)
    diagnostics = result["skills_diagnostics"]

    assert diagnostics["runs_with_skills_diagnostics"] == 2
    assert diagnostics["skills_diagnostics_coverage_rate"] == 1.0
    assert diagnostics["avg_skill_load_count"] == 1.5
    assert diagnostics["multi_skill_load_rate"] == 0.5
    assert diagnostics["top_loaded_skills"] == {"policy_guard": 1, "python_test_debug": 2}
    assert diagnostics["loaded_skill_kind_counts"] == {"policy": 1, "execution": 2}
    assert diagnostics["routing_reject_reasons"] == {"blocked_by_dont_use_when": 1, "no_positive_match": 1}
    assert diagnostics["permission_reject_reasons"] == {"read_only_external_write": 1}
    assert diagnostics["avg_injected_skill_chars"] == 300.0
    assert diagnostics["sticky_kept_total"] == 3
    assert diagnostics["sticky_released_total"] == 1
    assert diagnostics["skills_detail_budget_reject_total"] == 1


def test_derive_human_intervention_metrics_matches_schema_and_rates():
    metrics = derive_human_intervention_metrics(
        10,
        {"run_shell": 2, "write_file": 1},
        {"approval_denied": 2, "read_only_block": 1, "path_escape": 4},
        {"approval_denied": 3, "tool_failed": 2},
    )

    assert set(metrics) == set(HUMAN_INTERVENTION_METRICS_SCHEMA)
    assert validate_human_intervention_metrics_schema(metrics) is metrics
    assert metrics["schema_version"] == HUMAN_INTERVENTION_METRICS_SCHEMA_VERSION
    assert metrics["intervention_count"] == 3
    assert metrics["intervention_rate"] == 0.3
    assert metrics["approval_denied_count"] == 2
    assert metrics["approval_denied_rate"] == 0.2
    assert metrics["read_only_block_count"] == 1
    assert metrics["read_only_block_rate"] == 0.1
    assert metrics["intervention_by_tool"] == {"run_shell": 2, "write_file": 1}
    assert metrics["intervention_by_event"] == {"approval_denied": 2, "read_only_block": 1}
    assert metrics["intervention_by_error_code"] == {"approval_denied": 3}


def test_derive_human_intervention_metrics_zero_tools_returns_zero_rates():
    metrics = derive_human_intervention_metrics(
        0,
        {},
        {"approval_denied": 1, "read_only_block": 1},
        {"approval_denied": 2},
    )

    assert metrics["intervention_count"] == 2
    assert metrics["intervention_rate"] == 0.0
    assert metrics["approval_denied_rate"] == 0.0
    assert metrics["read_only_block_rate"] == 0.0


def test_validate_human_intervention_metrics_schema_rejects_missing_or_wrong_fields():
    metrics = derive_human_intervention_metrics(1, {"run_shell": 1}, {"approval_denied": 1}, {"approval_denied": 1})
    missing = dict(metrics)
    missing.pop("intervention_count")
    try:
        validate_human_intervention_metrics_schema(missing)
    except ValueError as exc:
        assert "intervention_count" in str(exc)
    else:
        raise AssertionError("missing field should fail schema validation")

    wrong_count = dict(metrics)
    wrong_count["approval_denied_count"] = 1.0
    try:
        validate_human_intervention_metrics_schema(wrong_count)
    except ValueError as exc:
        assert "approval_denied_count" in str(exc)
    else:
        raise AssertionError("wrong count type should fail schema validation")

    wrong_rate = dict(metrics)
    wrong_rate["intervention_rate"] = 1
    try:
        validate_human_intervention_metrics_schema(wrong_rate)
    except ValueError as exc:
        assert "intervention_rate" in str(exc)
    else:
        raise AssertionError("wrong rate type should fail schema validation")

    bad_nested = dict(metrics)
    bad_nested["intervention_by_tool"] = {"run_shell": 1.0}
    try:
        validate_human_intervention_metrics_schema(bad_nested)
    except ValueError as exc:
        assert "intervention_by_tool[run_shell]" in str(exc)
    else:
        raise AssertionError("non-int nested count should fail schema validation")


def test_aggregate_run_artifacts_includes_human_intervention_schema(tmp_path):
    runs_root = tmp_path / ".pico" / "runs"
    run_dir = runs_root / "run_human"
    run_dir.mkdir(parents=True)
    (run_dir / "report.json").write_text(
        json.dumps({"tool_steps": 4, "attempts": 1, "prompt_metadata": {}, "stop_reason": "final_answer_returned"}),
        encoding="utf-8",
    )
    events = [
        {
            "event": "tool_executed",
            "name": "run_shell",
            "tool_status": "rejected",
            "tool_error_code": "approval_denied",
            "security_event_type": "approval_denied",
        },
        {
            "event": "tool_executed",
            "name": "write_file",
            "tool_status": "rejected",
            "tool_error_code": "approval_denied",
            "security_event_type": "read_only_block",
        },
        {"event": "tool_executed", "name": "read_file", "tool_status": "ok"},
        {
            "event": "tool_executed",
            "name": "read_file",
            "tool_status": "rejected",
            "tool_error_code": "invalid_arguments",
            "security_event_type": "path_escape",
        },
    ]
    (run_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    result = aggregate_run_artifacts(runs_root)
    human_intervention = result["human_intervention"]

    assert validate_human_intervention_metrics_schema(human_intervention) is human_intervention
    assert human_intervention["schema_version"] == 1
    assert human_intervention["intervention_count"] == 2
    assert human_intervention["intervention_rate"] == 0.5
    assert human_intervention["approval_denied_count"] == 1
    assert human_intervention["approval_denied_rate"] == 0.25
    assert human_intervention["read_only_block_count"] == 1
    assert human_intervention["read_only_block_rate"] == 0.25
    assert human_intervention["intervention_by_tool"] == {"run_shell": 1, "write_file": 1}
    assert human_intervention["intervention_by_event"] == {"approval_denied": 1, "read_only_block": 1}
    assert human_intervention["intervention_by_error_code"] == {"approval_denied": 2}
    assert result["security_event_counts"] == {"approval_denied": 1, "read_only_block": 1, "path_escape": 1}
    assert result["tool_error_code_counts"] == {"approval_denied": 2, "invalid_arguments": 1}
    assert "tool_quality" in result


def test_estimate_model_cost_usd_uses_gpt_54_mini_prices():
    assert estimate_model_cost_usd("gpt-5.4-mini", 1_000_000, 1_000_000, 200_000) == pytest.approx(1.023)
    assert estimate_model_cost_usd("unknown-model", 1_000_000, 1_000_000, 200_000) == 0.0


def test_derive_model_roi_metrics_matches_schema_and_rates():
    metrics = derive_model_roi_metrics(
        [
            {
                "model": "gpt-5.4-mini",
                "duration_ms": 100,
                "input_tokens": 1_000_000,
                "output_tokens": 1_000_000,
                "total_tokens": 2_000_000,
                "cached_tokens": 200_000,
                "cache_hit": True,
            },
            {
                "model": "gpt-5.4-mini",
                "duration_ms": 300,
                "input_tokens": 1_000,
                "output_tokens": 200,
                "total_tokens": 1_200,
                "cached_tokens": 0,
                "cache_hit": False,
            },
        ]
    )

    assert set(metrics) == set(MODEL_ROI_METRICS_SCHEMA)
    assert validate_model_roi_metrics_schema(metrics) is metrics
    assert metrics["schema_version"] == MODEL_ROI_METRICS_SCHEMA_VERSION
    assert metrics["model_call_count"] == 2
    assert metrics["input_tokens"] == 1_001_000
    assert metrics["output_tokens"] == 1_000_200
    assert metrics["total_tokens"] == 2_001_200
    assert metrics["cached_tokens"] == 200_000
    assert metrics["cache_hit_count"] == 1
    assert metrics["cache_hit_rate"] == 0.5
    assert metrics["cached_token_ratio"] == 200_000 / 1_001_000
    assert metrics["estimated_cost_usd"] == pytest.approx(1.02333)
    assert metrics["avg_estimated_cost_usd"] == pytest.approx(1.02333 / 2)
    assert metrics["avg_model_duration_ms"] == 200.0


def test_derive_model_roi_metrics_zero_calls_returns_zero_values():
    metrics = derive_model_roi_metrics([])

    assert metrics["model_call_count"] == 0
    assert metrics["input_tokens"] == 0
    assert metrics["output_tokens"] == 0
    assert metrics["total_tokens"] == 0
    assert metrics["cached_tokens"] == 0
    assert metrics["cache_hit_rate"] == 0.0
    assert metrics["cached_token_ratio"] == 0.0
    assert metrics["estimated_cost_usd"] == 0.0
    assert metrics["avg_estimated_cost_usd"] == 0.0
    assert metrics["avg_model_duration_ms"] == 0.0


def test_validate_model_roi_metrics_schema_rejects_missing_or_wrong_fields():
    metrics = derive_model_roi_metrics([])
    missing = dict(metrics)
    missing.pop("model_call_count")
    try:
        validate_model_roi_metrics_schema(missing)
    except ValueError as exc:
        assert "model_call_count" in str(exc)
    else:
        raise AssertionError("missing field should fail schema validation")

    wrong_count = dict(metrics)
    wrong_count["input_tokens"] = 1.0
    try:
        validate_model_roi_metrics_schema(wrong_count)
    except ValueError as exc:
        assert "input_tokens" in str(exc)
    else:
        raise AssertionError("wrong count type should fail schema validation")

    wrong_float = dict(metrics)
    wrong_float["cache_hit_rate"] = 0
    try:
        validate_model_roi_metrics_schema(wrong_float)
    except ValueError as exc:
        assert "cache_hit_rate" in str(exc)
    else:
        raise AssertionError("wrong float type should fail schema validation")


def test_aggregate_run_artifacts_includes_model_roi_schema(tmp_path):
    runs_root = tmp_path / ".pico" / "runs"
    run_dir = runs_root / "run_model"
    run_dir.mkdir(parents=True)
    (run_dir / "report.json").write_text(
        json.dumps({"tool_steps": 0, "attempts": 2, "prompt_metadata": {}, "stop_reason": "final_answer_returned"}),
        encoding="utf-8",
    )
    events = [
        {
            "event": "model_parsed",
            "duration_ms": 100,
            "completion_metadata": {
                "model": "gpt-5.4-mini",
                "input_tokens": 1_000_000,
                "output_tokens": 1_000_000,
                "total_tokens": 2_000_000,
                "cached_tokens": 200_000,
                "cache_hit": True,
            },
        },
        {
            "event": "model_completed",
            "model": "gpt-5.4-mini",
            "duration_ms": 300,
            "input_tokens": 1_000,
            "output_tokens": 200,
            "total_tokens": 1_200,
            "cached_tokens": 0,
            "cache_hit": False,
        },
    ]
    (run_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )

    result = aggregate_run_artifacts(runs_root)
    model_roi = result["model_roi"]

    assert validate_model_roi_metrics_schema(model_roi) is model_roi
    assert model_roi["schema_version"] == 1
    assert model_roi["model_call_count"] == 2
    assert model_roi["input_tokens"] == 1_001_000
    assert model_roi["output_tokens"] == 1_000_200
    assert model_roi["cached_tokens"] == 200_000
    assert model_roi["cache_hit_count"] == 1
    assert model_roi["avg_model_duration_ms"] == 200.0
    assert "tool_quality" in result
    assert "human_intervention" in result


def test_run_context_ablation_v2_writes_expected_artifact(tmp_path):
    artifact_path = tmp_path / "artifacts" / "context-ablation-v2.json"

    artifact = run_context_ablation_v2(
        artifact_path=artifact_path,
        repetitions=1,
    )

    assert artifact_path.exists()
    assert artifact["artifact_type"] == "context-ablation-v2"
    assert artifact["config_count"] == 12
    assert len(artifact["configs"]) == 12
    assert "current_request_preserved_rate" in artifact["summary"]


def test_run_memory_ablation_v2_writes_expected_artifact(tmp_path):
    artifact_path = tmp_path / "artifacts" / "memory-ablation-v2.json"

    artifact = run_memory_ablation_v2(
        artifact_path=artifact_path,
        repetitions=1,
    )

    assert artifact_path.exists()
    assert artifact["artifact_type"] == "memory-ablation-v2"
    assert artifact["task_count"] == 12
    assert set(artifact["variants"]) == {"memory_on", "memory_off", "memory_irrelevant"}
    assert "memory_hit_rate" in artifact["variants"]["memory_on"]


def test_run_recovery_ablation_v2_writes_expected_artifact(tmp_path):
    artifact_path = tmp_path / "artifacts" / "recovery-ablation-v2.json"

    artifact = run_recovery_ablation_v2(
        artifact_path=artifact_path,
        repetitions=1,
    )

    assert artifact_path.exists()
    assert artifact["artifact_type"] == "recovery-ablation-v2"
    assert artifact["task_count"] == 10
    assert set(artifact["variants"]) == {"resume_enabled", "resume_disabled"}
    assert set(artifact["variants"]["resume_enabled"]["summary"]) >= {
        "resume_success_rate",
        "stale_reanchor_rate",
        "workspace_drift_detection_rate",
        "resume_false_accept_rate",
    }


def test_write_benchmark_core_report_marks_resume_safe_metrics(tmp_path):
    run_context_ablation_v2(tmp_path / "artifacts" / "context-ablation-v2.json", repetitions=1)
    run_memory_ablation_v2(tmp_path / "artifacts" / "memory-ablation-v2.json", repetitions=1)
    run_recovery_ablation_v2(tmp_path / "artifacts" / "recovery-ablation-v2.json", repetitions=1)
    harness_artifact_path = tmp_path / "artifacts" / "harness-regression-v2.json"
    harness_artifact_path.write_text(
        '{"summary":{"total_tasks":12,"pass_rate":1.0,"within_budget_rate":1.0,"verifier_pass_rate":1.0},"failure_category_counts":{}}',
        encoding="utf-8",
    )

    report_path = tmp_path / "docs" / "metrics" / "pico-benchmark-core-report.md"
    report_text = write_benchmark_core_report(
        report_path=report_path,
        harness_artifact_path=harness_artifact_path,
        context_artifact_path=tmp_path / "artifacts" / "context-ablation-v2.json",
        memory_artifact_path=tmp_path / "artifacts" / "memory-ablation-v2.json",
        recovery_artifact_path=tmp_path / "artifacts" / "recovery-ablation-v2.json",
    )

    assert report_path.exists()
    assert "可以安全写进简历的指标" in report_text
    assert "只适合放文档/面试展开的指标" in report_text
    assert "resume_success_rate" in report_text
    assert "memory_hit_rate" in report_text


def _sample_metrics_payload_for_render():
    return {
        "experiment_mode": "synthetic",
        "real_provider": "",
        "facts": {"model_backend_count": 2, "tool_count": 7, "run_artifact_count": 3},
        "benchmark": {"task_count": 12, "pass_rate": 1.0},
        "runs": {
            "run_count": 4,
            "avg_tool_steps": 1.25,
            "avg_attempts": 2.0,
            "cache_hit_rate": 0.5,
            "context_diagnostics": {
                "runs_with_context_diagnostics": 4,
                "context_diagnostics_coverage_rate": 1.0,
                "reduction_hits_by_section": {"history": 6, "memory": 2},
                "dominant_reduction_section": "history",
                "dropped_history_by_grade": {"noise": 7, "normal": 2},
                "dropped_history_by_role": {"assistant": 6, "tool": 3},
                "reduced_history_by_grade": {"normal": 5, "important": 1},
                "reduced_history_by_role": {"tool": 4, "assistant": 2},
                "dominant_dropped_grade": "noise",
                "dominant_dropped_role": "assistant",
            },
            "skills_diagnostics": {
                "runs_with_skills_diagnostics": 4,
                "skills_diagnostics_coverage_rate": 1.0,
                "avg_skill_load_count": 1.25,
                "multi_skill_load_rate": 0.25,
                "avg_injected_skill_chars": 231.5,
                "sticky_kept_total": 6,
                "sticky_released_total": 2,
                "skills_detail_budget_reject_total": 2,
                "top_loaded_skills": {"python_test_debug": 3, "frontend_debug": 2},
                "loaded_skill_kind_counts": {"execution": 4, "policy": 1},
                "routing_reject_reasons": {"no_positive_match": 1, "blocked_by_dont_use_when": 1},
                "permission_reject_reasons": {"read_only_external_write": 1},
            },
        },
        "stress_ablation": {
            "full": {"prompt_chars": 400},
            "no_context_reduction": {"prompt_chars": 800},
        },
        "memory_experiment": {"memory_on": {"repeated_reads": 1}, "memory_off": {"repeated_reads": 6}},
        "memory_large_experiment": {
            "task_count": 12,
            "variants": {
                "memory_on": {"repeated_reads": 8, "avg_tool_steps": 1.1},
                "memory_off": {"repeated_reads": 31, "avg_tool_steps": 2.7},
            },
        },
        "context_experiment": {
            "config_count": 12,
            "summary": {
                "avg_full_prompt_chars": 400.0,
                "avg_raw_prompt_chars": 800.0,
                "avg_prompt_compression_ratio": 0.4,
                "max_prompt_compression_ratio": 0.7,
                "current_request_preserved_rate": 1.0,
            },
        },
        "security_experiment": {
            "scenario_count": 10,
            "security_event_counts": {"path_escape": 2},
            "tool_error_code_counts": {"invalid_arguments": 3},
        },
        "provider_experiments": {"providers": []},
        "resume_highlights": ["placeholder highlight"],
    }


def test_render_resume_metrics_markdown_includes_run_context_diagnostics_section():
    markdown = render_resume_metrics_markdown(_sample_metrics_payload_for_render())

    assert "## Context Experiment Diagnostics" in markdown
    assert "- Average prompt compression ratio: 40.00%" in markdown
    assert "- Max prompt compression ratio: 70.00%" in markdown
    assert "- Current request preserved rate: 100.00%" in markdown
    assert "## Run Context Diagnostics" in markdown
    assert "- Runs with diagnostics: 4" in markdown
    assert "- Diagnostics coverage rate: 100.00%" in markdown
    assert "- Pruning observed: yes" in markdown
    assert "- Dominant reduction section: history" in markdown
    assert "- Dominant dropped grade: noise" in markdown
    assert '- Reduction hits by section: {"history": 6, "memory": 2}' in markdown
    assert "## Skills Diagnostics" in markdown
    assert "- Average skill load count: 1.25" in markdown
    assert "- Skills detail budget rejects: 2" in markdown
    assert '- Top loaded skills: {"frontend_debug": 2, "python_test_debug": 3}' in markdown


def test_render_large_scale_experiment_report_includes_run_context_diagnostics_section():
    report = render_large_scale_experiment_report(_sample_metrics_payload_for_render())

    assert "## Run Context Diagnostics" in report
    assert "- Runs with diagnostics: 4" in report
    assert "- Diagnostics coverage rate: 100.00%" in report
    assert "- Dominant reduction section: history" in report
    assert "- Dominant dropped role: assistant" in report
    assert '- Dropped history by grade: {"noise": 7, "normal": 2}' in report
    assert "## Skills Diagnostics" in report
    assert "- Sticky kept total: 6" in report
    assert '- Routing reject reasons: {"blocked_by_dont_use_when": 1, "no_positive_match": 1}' in report


def test_collect_resume_metrics_end_to_end_sample_artifacts_include_context_diagnostics_trends(tmp_path, monkeypatch):
    benchmark_artifact = tmp_path / "benchmark.json"
    benchmark_artifact.write_text(
        json.dumps(
            {
                "summary": {
                    "total_tasks": 1,
                    "passed": 1,
                    "failed": 0,
                    "pass_rate": 1.0,
                    "within_budget": 1,
                    "verifier_passes": 1,
                    "failure_category_counts": {},
                },
                "rows": [{"category": "documentation", "tool_steps": 1, "attempts": 1}],
            }
        ),
        encoding="utf-8",
    )
    runs_root = tmp_path / ".pico" / "runs"
    run_dir = runs_root / "run_a"
    run_dir.mkdir(parents=True)
    (run_dir / "report.json").write_text(
        json.dumps(
            {
                "tool_steps": 1,
                "attempts": 1,
                "stop_reason": "final_answer_returned",
                "prompt_metadata": {
                    "prompt_chars": 120,
                    "cached_tokens": 20,
                    "cache_hit": True,
                    "input_tokens": 200,
                    "context_diagnostics": {
                        "reduction_hits_by_section": {"history": 2},
                        "dominant_reduction_section": "history",
                        "dropped_history_by_grade": {"noise": 3},
                        "dropped_history_by_role": {"assistant": 3},
                        "reduced_history_by_grade": {"normal": 1},
                        "reduced_history_by_role": {"tool": 1},
                        "dominant_dropped_grade": "noise",
                        "dominant_dropped_role": "assistant",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "trace.jsonl").write_text(
        json.dumps({"event": "run_started", "created_at": "2026-04-08T10:00:00+00:00"}) + "\n"
        + json.dumps({"event": "run_finished", "created_at": "2026-04-08T10:00:01+00:00"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "pico.metrics.build_stress_agent_metrics",
        lambda: {"full": {"prompt_chars": 400}, "no_context_reduction": {"prompt_chars": 800}},
    )
    monkeypatch.setattr(
        "pico.metrics.run_memory_dependency_experiment",
        lambda repetitions=1: {
            "memory_on": {"repeated_reads": 1, "avg_tool_steps": 1.0, "avg_attempts": 1.0, "correct_rate": 1.0},
            "memory_off": {"repeated_reads": 4, "avg_tool_steps": 2.0, "avg_attempts": 2.0, "correct_rate": 0.5},
            "memory_irrelevant": {"repeated_reads": 3, "avg_tool_steps": 1.5, "avg_attempts": 1.5, "correct_rate": 0.6},
        },
    )
    monkeypatch.setattr(
        "pico.metrics.run_large_scale_memory_experiment",
        lambda repetitions=1: {
            "task_count": 12,
            "variants": {
                "memory_on": {"repeated_reads": 8, "avg_tool_steps": 1.1, "avg_attempts": 1.0, "correct_rate": 1.0, "memory_hit_rate": 0.9},
                "memory_off": {"repeated_reads": 31, "avg_tool_steps": 2.7, "avg_attempts": 2.0, "correct_rate": 0.6, "memory_hit_rate": 0.2},
                "memory_irrelevant": {"repeated_reads": 20, "avg_tool_steps": 2.0, "avg_attempts": 1.8, "correct_rate": 0.7, "memory_hit_rate": 0.3},
            },
            "rows": {"memory_on": [], "memory_off": [], "memory_irrelevant": []},
            "runs_per_variant": 12,
            "category_counts": {"fact_lookup": 4, "edit_dependency": 4, "history_reference": 4},
        },
    )
    monkeypatch.setattr(
        "pico.metrics.run_context_stress_matrix",
        lambda repetitions=1: {
            "config_count": 12,
            "configs": [],
            "summary": {
                "avg_full_prompt_chars": 400.0,
                "avg_raw_prompt_chars": 800.0,
                "avg_prompt_compression_ratio": 0.5,
                "max_prompt_compression_ratio": 0.7,
                "min_prompt_compression_ratio": 0.2,
                "current_request_preserved_rate": 1.0,
            },
        },
    )
    monkeypatch.setattr(
        "pico.metrics.run_security_experiment_suite",
        lambda repetitions=1: {
            "scenario_count": 10,
            "runs": 10,
            "security_event_counts": {"path_escape": 1},
            "tool_error_code_counts": {"invalid_arguments": 1},
            "rows": [],
        },
    )

    metrics = collect_resume_metrics(
        benchmark_artifact,
        runs_root,
        experiment_mode="synthetic",
        memory_repetitions=1,
        large_memory_repetitions=1,
        context_repetitions=1,
        security_repetitions=1,
    )
    resume_md = render_resume_metrics_markdown(metrics)
    large_md = render_large_scale_experiment_report(metrics)

    assert metrics["runs"]["context_diagnostics"]["dominant_reduction_section"] == "history"
    assert metrics["runs"]["context_diagnostics"]["dominant_dropped_grade"] == "noise"
    assert metrics["runs"]["context_diagnostics"]["dominant_dropped_role"] == "assistant"
    assert any("dominant budget reduction section is history" in line for line in metrics["resume_highlights"])
    assert "## Run Context Diagnostics" in resume_md
    assert "Dominant reduction section: history" in resume_md
    assert "## Resume-Safe Claims" in large_md
    assert "Run-level context diagnostics: dominant reduction section is history" in large_md
    collect_resume_metrics,
