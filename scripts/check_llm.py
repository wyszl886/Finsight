"""阶段 0 自检：DeepSeek API 连通性与 JSON 输出能力。不打印 key。"""
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(ROOT / ".env")

def main() -> None:
    key = os.getenv("DEEPSEEK_API_KEY", "")
    assert key.startswith("sk-"), "DEEPSEEK_API_KEY 未配置"
    client = OpenAI(api_key=key, base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    prompt = (
        "把用户的话解析成 JSON，只输出 JSON，不要解释。格式："
        '{"query_type":"screen","conditions":[{"field":"pe","op":"<=","value":30}],"limit":5}'
        "\n用户：市盈率低于30，找5只"
    )
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=200,
        response_format={"type": "json_object"},
    )
    dt = time.time() - t0
    content = resp.choices[0].message.content
    print(f"model={resp.model} latency={dt:.2f}s "
          f"tokens={resp.usage.prompt_tokens}+{resp.usage.completion_tokens}")
    print("raw:", content)
    obj = json.loads(content)
    assert obj["query_type"] == "screen"
    assert obj["conditions"][0]["field"] == "pe"
    print("CHECK_OK")

if __name__ == "__main__":
    main()
