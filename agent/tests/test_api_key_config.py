"""API Key 配置：写入 / 更新 / 清除 .env 与脱敏展示（不触网）。"""
import os

import pytest

from agent.llm.client import (
    clear_api_key,
    get_api_key,
    mask_api_key,
    save_api_key,
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    yield
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


def test_save_api_key_creates_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    save_api_key("  sk-test-1234567890  ", env_path=env_file)
    text = env_file.read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY=sk-test-1234567890" in text
    assert "DEEPSEEK_BASE_URL=https://api.deepseek.com" in text
    assert "DEEPSEEK_MODEL=deepseek-chat" in text
    assert get_api_key() == "sk-test-1234567890"


def test_save_api_key_replaces_existing_and_keeps_other_lines(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# 注释\nDEEPSEEK_API_KEY=sk-old\nDEEPSEEK_MODEL=custom-model\n",
        encoding="utf-8",
    )
    save_api_key("sk-new-abcdef1234", env_path=env_file)
    lines = env_file.read_text(encoding="utf-8").splitlines()
    assert "# 注释" in lines
    assert lines.count("DEEPSEEK_API_KEY=sk-new-abcdef1234") == 1
    assert "DEEPSEEK_MODEL=custom-model" in lines
    assert not any(line.startswith("DEEPSEEK_API_KEY=sk-old") for line in lines)


@pytest.mark.parametrize("bad", ["", "   ", "not-a-key", "sk-bad key", "sk-\n注入"])
def test_save_api_key_rejects_invalid(tmp_path, bad):
    env_file = tmp_path / ".env"
    with pytest.raises(ValueError):
        save_api_key(bad, env_path=env_file)
    assert not env_file.exists()
    assert get_api_key() == ""


def test_clear_api_key_removes_entry(tmp_path):
    env_file = tmp_path / ".env"
    save_api_key("sk-test-1234567890", env_path=env_file)
    assert get_api_key() == "sk-test-1234567890"
    clear_api_key(env_path=env_file)
    text = env_file.read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY" not in text
    assert "DEEPSEEK_BASE_URL" in text
    assert get_api_key() == ""


def test_mask_api_key_hides_middle():
    assert mask_api_key("") == "未配置"
    assert mask_api_key("sk-test-1234567890") == "sk-…7890"
    assert mask_api_key("sk-1234") == "已配置"
