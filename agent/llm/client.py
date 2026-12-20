"""DeepSeek 客户端：JSON 模式、超时重试、本地缓存。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "llm_cache"
ENV_PATH = ROOT / ".env"
load_dotenv(ENV_PATH)


class LLMClientError(RuntimeError):
    pass


def get_api_key() -> str:
    """当前生效的 DeepSeek API key（环境变量优先）。"""
    return (os.getenv("DEEPSEEK_API_KEY") or "").strip()


def mask_api_key(key: str | None = None) -> str:
    """脱敏展示：只保留前缀和后 4 位，不泄露完整 key。"""
    key = (key if key is not None else get_api_key()).strip()
    if not key:
        return "未配置"
    if len(key) <= 8:
        return "已配置"
    return f"{key[:3]}…{key[-4:]}"


def _upsert_env_line(lines: list[str], name: str, value: str) -> list[str]:
    out: list[str] = []
    replaced = False
    prefix = f"{name}="
    for line in lines:
        if line.strip().startswith(prefix):
            if not replaced:
                out.append(f"{name}={value}")
                replaced = True
            continue
        out.append(line)
    if not replaced:
        out.append(f"{name}={value}")
    return out


def _write_env(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    tmp.replace(path)


def save_api_key(key: str, env_path: str | Path | None = None) -> None:
    """校验 key 并写入 .env，同时立即更新当前进程环境变量。"""
    key = key.strip()
    if not key:
        raise ValueError("API key 不能为空")
    if not key.startswith("sk-"):
        raise ValueError("DeepSeek API key 应以 sk- 开头")
    if any(ch.isspace() for ch in key):
        raise ValueError("API key 不能包含空白字符")
    path = Path(env_path) if env_path else ENV_PATH
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = _upsert_env_line(lines, "DEEPSEEK_API_KEY", key)
    if not any(line.strip().startswith("DEEPSEEK_BASE_URL=") for line in lines):
        lines = _upsert_env_line(lines, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    if not any(line.strip().startswith("DEEPSEEK_MODEL=") for line in lines):
        lines = _upsert_env_line(lines, "DEEPSEEK_MODEL", "deepseek-chat")
    _write_env(path, lines)
    os.environ["DEEPSEEK_API_KEY"] = key


def clear_api_key(env_path: str | Path | None = None) -> None:
    """从 .env 中移除 key，并清除当前进程的环境变量。"""
    path = Path(env_path) if env_path else ENV_PATH
    if path.exists():
        lines = [
            line for line in path.read_text(encoding="utf-8").splitlines()
            if not line.strip().startswith("DEEPSEEK_API_KEY=")
        ]
        _write_env(path, lines)
    os.environ.pop("DEEPSEEK_API_KEY", None)


class DeepSeekClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        cache_dir: str | Path | None = None,
    ):
        self.api_key = (api_key or get_api_key()).strip()
        if not self.api_key:
            raise LLMClientError("DEEPSEEK_API_KEY 未配置，请在界面左侧填写或编辑 .env")
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, system: str, user: str, temperature: float, max_tokens: int) -> Path:
        payload = {
            "model": self.model,
            "system": system,
            "user": user,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        key = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        use_cache: bool = True,
    ) -> tuple[dict, dict]:
        """返回 (JSON 对象, usage)。相同请求命中本地缓存。"""
        cache_path = self._cache_path(system, user, temperature, max_tokens)
        if use_cache and cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                return cached["content"], cached.get("usage", {})
            except (OSError, json.JSONDecodeError, KeyError):
                pass

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMClientError(f"LLM 请求失败: {exc}") from exc

        content = resp.choices[0].message.content or ""
        try:
            obj = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM 返回的不是合法 JSON: {exc}") from exc

        usage = {
            "model": getattr(resp, "model", self.model),
            "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0),
            "completion_tokens": getattr(resp.usage, "completion_tokens", 0),
            "total_tokens": getattr(resp.usage, "total_tokens", 0),
        }
        if use_cache:
            cache_path.write_text(
                json.dumps({"content": obj, "usage": usage}, ensure_ascii=False),
                encoding="utf-8",
            )
        return obj, usage


__all__ = [
    "CACHE_DIR", "ENV_PATH", "DeepSeekClient", "LLMClientError",
    "get_api_key", "mask_api_key", "save_api_key", "clear_api_key",
]
