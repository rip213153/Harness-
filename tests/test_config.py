import os

import pytest

from pico.config import _parse_env_line, find_project_env, load_project_env, provider_env


def test_parse_env_line_supports_comments_export_and_quotes():
    assert _parse_env_line("") is None
    assert _parse_env_line("# comment") is None
    assert _parse_env_line("PICO_OPENAI_MODEL=gpt-5.4-mini") == ("PICO_OPENAI_MODEL", "gpt-5.4-mini")
    assert _parse_env_line("export PICO_OPENAI_API_KEY='sk-project'") == ("PICO_OPENAI_API_KEY", "sk-project")
    assert _parse_env_line('PICO_OPENAI_API_BASE="https://api.example/v1"') == (
        "PICO_OPENAI_API_BASE",
        "https://api.example/v1",
    )


def test_parse_env_line_rejects_invalid_lines():
    with pytest.raises(ValueError, match="invalid .env line"):
        _parse_env_line("PICO_OPENAI_API_KEY")
    with pytest.raises(ValueError, match="invalid .env variable name"):
        _parse_env_line("PICO-OPENAI-API-KEY=sk")


def test_find_project_env_walks_up_from_nested_directory(tmp_path):
    (tmp_path / ".env").write_text("PICO_OPENAI_API_KEY=sk-project\n", encoding="utf-8")
    nested = tmp_path / "src" / "pkg"
    nested.mkdir(parents=True)

    assert find_project_env(nested) == tmp_path / ".env"


def test_load_project_env_overrides_existing_environment(tmp_path):
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "# local provider config",
                "PICO_OPENAI_API_KEY=sk-project",
                "export PICO_OPENAI_MODEL='project-model'",
            ]
        ),
        encoding="utf-8",
    )

    old_key = os.environ.get("PICO_OPENAI_API_KEY")
    old_model = os.environ.get("PICO_OPENAI_MODEL")
    try:
        os.environ["PICO_OPENAI_API_KEY"] = "sk-shell"
        loaded = load_project_env(tmp_path)

        assert loaded == {
            "PICO_OPENAI_API_KEY": "sk-project",
            "PICO_OPENAI_MODEL": "project-model",
        }
        assert os.environ["PICO_OPENAI_API_KEY"] == "sk-project"
        assert os.environ["PICO_OPENAI_MODEL"] == "project-model"
    finally:
        if old_key is None:
            os.environ.pop("PICO_OPENAI_API_KEY", None)
        else:
            os.environ["PICO_OPENAI_API_KEY"] = old_key
        if old_model is None:
            os.environ.pop("PICO_OPENAI_MODEL", None)
        else:
            os.environ["PICO_OPENAI_MODEL"] = old_model


def test_provider_env_prefers_pico_namespace_then_legacy(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-legacy")
    assert provider_env("PICO_OPENAI_API_KEY", ("OPENAI_API_KEY",)) == "sk-legacy"

    monkeypatch.setenv("PICO_OPENAI_API_KEY", "sk-pico")
    assert provider_env("PICO_OPENAI_API_KEY", ("OPENAI_API_KEY",)) == "sk-pico"
