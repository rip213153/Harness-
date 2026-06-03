import os
from unittest.mock import patch

from pico import FakeModelClient, MiniAgent, SessionStore, WorkspaceContext
from pico.sandbox import (
    NETWORK_ASK,
    NETWORK_DENY,
    REASON_NETWORK_ACCESS,
    REASON_READ_ONLY_WRITE,
    REASON_UNKNOWN_SHELL_RISK,
    SANDBOX_ACTION_ASK,
    SANDBOX_ACTION_DENY,
    SANDBOX_MODE_OFF,
    SandboxConfig,
    evaluate_shell,
)


def build_workspace(tmp_path):
    (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
    return WorkspaceContext.build(tmp_path)


def build_agent(tmp_path, outputs=(), **kwargs):
    return MiniAgent(
        model_client=FakeModelClient(list(outputs)),
        workspace=build_workspace(tmp_path),
        session_store=SessionStore(tmp_path / ".pico" / "sessions"),
        approval_policy=kwargs.pop("approval_policy", "auto"),
        **kwargs,
    )


def test_read_only_blocks_shell_redirection_writes(tmp_path):
    config = SandboxConfig()

    commands = [
        "echo hi > README.md",
        "echo hi >> README.md",
        "python script.py 2> err.txt",
        "powershell *> out.txt",
    ]

    for command in commands:
        decision = evaluate_shell(command, read_only=True, config=config, repo_root=tmp_path)
        assert decision.action == SANDBOX_ACTION_DENY
        assert REASON_READ_ONLY_WRITE in decision.reasons


def test_read_only_blocks_powershell_write_commands(tmp_path):
    config = SandboxConfig()

    for command in ["Set-Content README.md hi", "Add-Content log.txt hi", "echo hi | Out-File out.txt", "echo hi | Tee-Object out.txt"]:
        decision = evaluate_shell(command, read_only=True, config=config, repo_root=tmp_path)
        assert decision.action == SANDBOX_ACTION_DENY
        assert REASON_READ_ONLY_WRITE in decision.reasons


def test_network_policy_denies_or_asks(tmp_path):
    denied = evaluate_shell(
        "curl https://example.com",
        config=SandboxConfig(network=NETWORK_DENY),
        repo_root=tmp_path,
    )
    asked = evaluate_shell(
        "curl https://example.com",
        config=SandboxConfig(network=NETWORK_ASK),
        repo_root=tmp_path,
    )

    assert denied.action == SANDBOX_ACTION_DENY
    assert asked.action == SANDBOX_ACTION_ASK
    assert REASON_NETWORK_ACCESS in denied.reasons
    assert REASON_NETWORK_ACCESS in asked.reasons


def test_complex_command_is_not_auto_allowed(tmp_path):
    decision = evaluate_shell("printf hi && pytest -q", config=SandboxConfig(), repo_root=tmp_path)

    assert decision.action == SANDBOX_ACTION_ASK
    assert REASON_UNKNOWN_SHELL_RISK in decision.reasons


def test_sandbox_off_uses_no_guarded_decision(tmp_path):
    decision = evaluate_shell(
        "curl https://example.com",
        config=SandboxConfig.from_values(mode=SANDBOX_MODE_OFF),
        repo_root=tmp_path,
    )

    assert decision.mode == SANDBOX_MODE_OFF
    assert decision.to_metadata()["sandbox_enabled"] is False


def test_network_ask_and_risky_shell_use_one_approval_prompt(tmp_path):
    agent = build_agent(tmp_path, approval_policy="auto")
    prompts = []

    with patch("builtins.input", side_effect=lambda prompt: prompts.append(prompt) or "n"):
        result = agent.run_tool("run_shell", {"command": "curl https://example.com", "timeout": 20})

    assert result == "error: approval denied for run_shell"
    assert len(prompts) == 1
    assert "network_access" in prompts[0]
    assert agent._last_tool_result_metadata["sandbox_decision"] == SANDBOX_ACTION_ASK


def test_sandbox_metadata_is_recorded_for_allowed_shell(tmp_path):
    agent = build_agent(tmp_path, approval_policy="auto")

    with patch("pico.tools.subprocess.run") as fake_run:
        fake_run.return_value = type("Result", (), {"returncode": 0, "stdout": "ok\n", "stderr": ""})()
        result = agent.run_tool("run_shell", {"command": "python --version", "timeout": 20})

    assert "ok" in result
    assert agent._last_tool_result_metadata["sandbox_mode"] == "guarded"
    assert agent._last_tool_result_metadata["sandbox_decision"] == "allow"


def test_sandbox_config_env_and_cli_precedence(tmp_path):
    from pico import cli

    with patch.dict(
        os.environ,
        {"PICO_SANDBOX": "off", "PICO_SANDBOX_NETWORK": "deny", "PICO_SANDBOX_FAIL_IF_UNAVAILABLE": "1"},
        clear=True,
    ):
        args = cli.build_arg_parser().parse_args(
            [
                "--cwd",
                str(tmp_path),
                "--sandbox",
                "guarded",
                "--sandbox-network",
                "allow",
                "--no-sandbox-fail-if-unavailable",
            ]
        )
        config = cli._sandbox_config(args)

    assert config.mode == "guarded"
    assert config.network == "allow"
    assert config.fail_if_unavailable is False


def test_build_agent_wires_sandbox_config(tmp_path):
    from pico import cli

    (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
    args = cli.build_arg_parser().parse_args(
        [
            "--cwd",
            str(tmp_path),
            "--provider",
            "ollama",
            "--sandbox",
            "off",
            "--sandbox-network",
            "deny",
        ]
    )

    agent = cli.build_agent(args)

    assert agent.sandbox_config.mode == "off"
    assert agent.sandbox_config.network == "deny"
