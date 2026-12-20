"""生成安全的代码分享压缩包（白名单打包 + 密钥扫描 + 解压冒烟测试）。

用法（在 FinSight 项目目录或任意目录均可）：
    ./.venv/Scripts/python.exe scripts/make_package.py
    ./.venv/Scripts/python.exe scripts/make_package.py --output D:/path/xxx.zip

设计原则：
1. 只打包白名单中的源码/文档/静态数据，不整目录压缩；
2. 明确排除 .env、.venv、缓存、个人记忆库、日志等运行态/敏感文件；
3. 打包后再用 .env 中的真实 key 对包内文本做一次泄露扫描（不打印 key）；
4. 解压到临时目录运行完整 pytest，确认包内功能自洽。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]  # d:\nlpproject

DEFAULT_ZIP_NAME = "FinSight.zip"

# 根目录白名单文件
ROOT_FILES = [
    "README.md",
    "阶段记录.md",
    "分享说明.md",
    "数据更新机制.md",
    "风险判定标准.md",
    "股市专业内容清单.md",
    "requirements.txt",
    "requirements-lock.txt",
    ".env.example",
    ".gitignore",
    "更新数据.bat",
]

# 目录白名单：目录 -> 允许的扩展名（None 表示全部，但仍经过排除规则）
DIR_RULES: dict[str, set[str] | None] = {
    "agent": None,
    "eval": {".py", ".jsonl"},
    "scripts": {".py"},
    "reports": {".md", ".json"},
}

# data 下只包含静态快照/日历/指针，不包含运行态缓存与记忆
DATA_FILES = [
    "data/current.json",
    "data/trade_calendar.parquet",
    "data/scan_latest.parquet",
    "data/scan_latest_meta.json",
    "data/snapshots/scan_2026-10-09.meta.json",
    "data/snapshots/scan_2026-10-09.parquet",
    "data/snapshots/scan_2026-10-09.sha256",
    "data/snapshots/scan_2026-12-14.meta.json",
    "data/snapshots/scan_2026-12-14.parquet",
    "data/snapshots/scan_2026-12-14.sha256",
]

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".jsonl", ".bat", ".sh", ".yml", ".yaml",
    ".toml", ".cfg", ".ini", ".example", ".sha256",
}

FORBIDDEN_PARTS = {
    ".venv", ".git", ".pytest_cache", "__pycache__", "llm_cache", "logs",
}
FORBIDDEN_NAMES = {
    ".env", "memory.sqlite", "update_state.json",
}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".tmp", ".zip"}


def _is_forbidden(rel: Path) -> bool:
    parts = set(rel.parts)
    if parts & FORBIDDEN_PARTS:
        return True
    if rel.name in FORBIDDEN_NAMES:
        return True
    if rel.name.startswith("memory.sqlite"):
        return True
    if rel.name.startswith(".env.") and rel.name != ".env.example":
        return True
    if rel.suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    return False


def collect_files() -> list[Path]:
    files: list[Path] = []

    for name in ROOT_FILES:
        p = ROOT / name
        if not p.exists():
            raise FileNotFoundError(f"缺少白名单文件: {p}")
        files.append(p)

    for dirname, suffixes in DIR_RULES.items():
        base = ROOT / dirname
        if not base.exists():
            raise FileNotFoundError(f"缺少目录: {base}")
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if _is_forbidden(rel):
                continue
            if suffixes is not None and p.suffix.lower() not in suffixes:
                continue
            files.append(p)

    for rel_str in DATA_FILES:
        p = ROOT / rel_str
        if not p.exists():
            raise FileNotFoundError(f"缺少数据文件: {p}")
        files.append(p)

    # 去重 + 排序，确保输出稳定
    seen: set[Path] = set()
    out: list[Path] = []
    for p in files:
        rel = p.relative_to(ROOT)
        if _is_forbidden(rel):
            continue
        if rel in seen:
            continue
        seen.add(rel)
        out.append(p)
    return sorted(out, key=lambda p: p.relative_to(ROOT).as_posix())


def build_zip(output: Path) -> list[str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    top_prefix = output.stem  # 例如 FinSight
    files = collect_files()
    tmp = output.with_suffix(output.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            arcname = f"{top_prefix}/{rel}"
            zf.write(p, arcname)
    tmp.replace(output)
    return [f"{top_prefix}/{p.relative_to(ROOT).as_posix()}" for p in files]


def _read_local_api_key() -> str:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip().startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def verify_names(names: list[str]) -> None:
    bad: list[str] = []
    for arc in names:
        rel = arc.split("/", 1)[-1]
        p = Path(rel)
        if _is_forbidden(p):
            bad.append(arc)
    if bad:
        raise AssertionError("包内包含禁止文件：" + "；".join(bad[:10]))


def verify_no_secret(zip_path: Path) -> int:
    real_key = _read_local_api_key()
    leaks: list[str] = []
    key_re = re.compile(r"sk-[A-Za-z0-9]{20,}")
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            suffix = Path(name).suffix.lower()
            if suffix not in TEXT_SUFFIXES and not name.endswith(".env.example") \
                    and not name.endswith(".gitignore"):
                continue
            data = zf.read(info)
            text = data.decode("utf-8", errors="ignore")
            if real_key and len(real_key) >= 8 and real_key in text:
                leaks.append(f"{name} (包含本地 .env 中的真实 key)")
            if key_re.search(text) and not name.endswith(".env.example"):
                leaks.append(f"{name} (匹配 sk- 长字符串)")
    if leaks:
        raise AssertionError("密钥泄露扫描未通过：" + "；".join(leaks))
    return len(leaks)


def smoke_test(zip_path: Path) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="finsight_pkg_") as td:
        tmp_root = Path(td)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp_root)
        top = next(tmp_root.iterdir())
        pkg_dir = top
        if not (pkg_dir / "agent").exists():
            raise AssertionError("解压后未找到 agent 目录")
        env = dict(os.environ)
        env.pop("DEEPSEEK_API_KEY", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["FINSIGHT_MEMORY_DB"] = str(tmp_root / "smoke_memory.sqlite")
        proc = subprocess.run(
            [
                sys.executable, "-m", "pytest", "agent/tests", "-q",
                "-p", "no:cacheprovider",
            ],
            cwd=str(pkg_dir),
            env=env,
            text=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        return proc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    output = Path(args.output) if args.output else REPO_ROOT / DEFAULT_ZIP_NAME
    output = output.resolve()

    names = build_zip(output)
    print(f"已生成: {output}")
    print(f"文件数: {len(names)}  大小: {output.stat().st_size / 1024 / 1024:.2f} MB")

    with zipfile.ZipFile(output) as zf:
        all_names = zf.namelist()
    verify_names(all_names)
    print("文件名安全检查: OK（无 .env/.venv/缓存/记忆库/日志）")

    verify_no_secret(output)
    print("密钥泄露扫描: OK（0 命中）")

    if not args.skip_smoke:
        proc = smoke_test(output)
        tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
        summary = tail[-1] if tail else ""
        print("解压冒烟测试:", summary)
        if proc.returncode != 0:
            print("\n".join(tail[-60:]))
            return 1
    print("PACKAGE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
