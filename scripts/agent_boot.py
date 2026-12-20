"""Agent 启动入口：检查并在后台触发每日数据更新。

Streamlit / CLI / 其他入口启动时调用 `ensure_fresh_data()` 即可。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from agent.auto_update import ensure_fresh_data, get_status  # noqa: E402


def main() -> None:
    status = ensure_fresh_data()
    print(json.dumps(status, ensure_ascii=False, indent=2, default=str))
    print("\n当前状态：")
    print(json.dumps(get_status(), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
