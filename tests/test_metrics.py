import json

import pytest

from pico.metrics import (
    HUMAN_INTERVENTION_METRICS_SCHEMA,
    HUMAN_INTERVENTION_METRICS_SCHEMA_VERSION,
    MODEL_ROI_METRICS_SCHEMA,
    MODEL_ROI_METRICS_SCHEMA_VERSION,
    TOOL_QUALITY_METRICS_SCHEMA,
    TOOL_QUALITY_METRICS_SCHEMA_VERSION,
    aggregate_run_artifacts,
    derive_human_intervention_metrics,
    derive_model_roi_metrics,
    derive_tool_quality_metrics,
    estimate_model_cost_usd,
    run_context_ablation_v2,
    run_memory_ablation_v2,
    run_recovery_ablation_v2,
    validate_human_intervention_metrics_schema,
    validate_model_roi_metrics_schema,
    validate_tool_quality_metrics_schema,
    write_benchmark_core_report,
)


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
