"""
코딩 워크플로우 도구

기존 windows_tools (run_powershell, read_file, write_file, list_directory) 를
보완하는 코드-특화 도구들:

  edit_file       — 파일 일부분만 정확히 교체 (Claude Code 스타일)
  search_code     — 디렉터리 재귀 정규식 검색 (file:line:content 출력)
  glob_files      — 글롭 패턴으로 파일 찾기 (** 지원)
  tree            — 디렉터리 트리 출력 (venv/node_modules 자동 제외)
  run_command     — 임의 셸 (powershell/cmd/bash) + working_dir 지정 실행
  git_status      — git status -sb
  git_diff        — git diff (또는 --staged)
  git_log         — git log --oneline -n
"""
from __future__ import annotations

import asyncio
import re
import subprocess
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool


_EXCLUDE_DIRS = {
    "venv", ".venv", "__pycache__", "node_modules", ".git",
    "dist", "build", ".next", ".nuxt", "target", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".idea", ".vscode",
}


def _trunc(s: str, n: int = 1500) -> str:
    s = s or ""
    if len(s) <= n:
        return s
    return s[:n] + f"\n...(생략 {len(s) - n}자)"


# ==========================================
# 셸 실행 헬퍼
# ==========================================
def _run_shell_sync(
    command: str,
    working_dir: str = "",
    shell: str = "powershell",
    timeout_sec: int = 120,
) -> str:
    cwd = working_dir if working_dir else None
    if cwd and not Path(cwd).exists():
        return f"ERROR working_dir 없음: {working_dir}"

    if shell == "powershell":
        args = [
            "powershell.exe", "-NoProfile", "-NonInteractive",
            "-ExecutionPolicy", "Bypass", "-Command", command,
        ]
    elif shell == "cmd":
        args = ["cmd.exe", "/c", command]
    elif shell == "bash":
        candidates = [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
        ]
        bash = next((b for b in candidates if Path(b).exists()), None)
        if not bash:
            return "ERROR bash 미설치 (Git for Windows 필요)"
        args = [bash, "-c", command]
    else:
        return f"ERROR 지원 안 하는 shell: {shell} (powershell/cmd/bash)"

    try:
        r = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout_sec,
            encoding="utf-8", errors="replace", cwd=cwd,
        )
        parts = []
        if r.stdout:
            parts.append("[stdout]\n" + r.stdout.strip())
        if r.stderr:
            parts.append("[stderr]\n" + r.stderr.strip())
        parts.append(f"[exit_code] {r.returncode}")
        if cwd:
            parts.append(f"[cwd] {cwd}")
        return _trunc("\n".join(parts))
    except subprocess.TimeoutExpired:
        return f"ERROR {timeout_sec}초 초과"
    except Exception as e:
        return f"ERROR 실행 실패: {e}"


# ==========================================
# Tool 함수들
# ==========================================
@tool
async def edit_file(
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> str:
    """파일에서 old_string을 찾아 new_string으로 교체. (Claude Code 스타일 안전 편집)

    - old_string은 들여쓰기와 공백을 포함해 파일에 정확히 일치해야 함
    - 기본은 파일에 정확히 한 번만 나타날 때만 교체 (안전성)
    - 여러 곳 교체 시 replace_all=True
    - 새 파일은 write_file 사용

    예: edit_file("app.py", "def foo():\\n    return 1", "def foo():\\n    return 2")
    """
    def _run() -> str:
        try:
            p = Path(file_path)
            if not p.exists():
                return f"ERROR 파일 없음: {file_path}"
            text = p.read_text(encoding="utf-8")
            count = text.count(old_string)
            if count == 0:
                return "ERROR old_string이 파일에 없음. 들여쓰기·공백 확인하세요."
            if not replace_all and count > 1:
                return (f"ERROR old_string이 {count}번 나타남. "
                        f"더 긴 컨텍스트 포함하거나 replace_all=True 사용.")
            if old_string == new_string:
                return "ERROR old_string과 new_string이 동일함"
            if replace_all:
                new_text = text.replace(old_string, new_string)
            else:
                new_text = text.replace(old_string, new_string, 1)
            p.write_text(new_text, encoding="utf-8")
            return f"OK {count if replace_all else 1}개 교체됨 → {file_path}"
        except Exception as e:
            return f"ERROR: {e}"
    return await asyncio.to_thread(_run)


@tool
async def search_code(
    pattern: str,
    path: str,
    file_glob: str = "*",
    max_results: int = 50,
) -> str:
    """디렉터리에서 정규식 패턴 검색. ripgrep 스타일 file:line:content 출력.

    pattern: Python 정규식 (예: r"def \\w+_handler")
    path: 검색 루트 폴더 (절대경로)
    file_glob: 파일 글롭. 예: "*.py" / "*.{ts,tsx}는 불가, 두 번 호출하세요"
    max_results: 최대 결과 수 (기본 50)

    제외 폴더: venv, __pycache__, node_modules, .git, dist, build 등 자동.
    """
    def _run() -> str:
        try:
            root = Path(path)
            if not root.exists():
                return f"ERROR 경로 없음: {path}"
            try:
                regex = re.compile(pattern)
            except re.error as e:
                return f"ERROR 정규식 오류: {e}"

            results = []
            for filepath in root.rglob(file_glob):
                if any(part in _EXCLUDE_DIRS for part in filepath.parts):
                    continue
                if not filepath.is_file():
                    continue
                try:
                    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                        for lineno, line in enumerate(f, 1):
                            if regex.search(line):
                                stripped = line.rstrip("\n")[:200]
                                results.append(f"{filepath}:{lineno}: {stripped}")
                                if len(results) >= max_results:
                                    return f"매칭 {len(results)}건 (max_results 도달):\n" + "\n".join(results)
                except Exception:
                    continue
            if not results:
                return "(매칭 없음)"
            return f"매칭 {len(results)}건:\n" + "\n".join(results)
        except Exception as e:
            return f"ERROR: {e}"
    return await asyncio.to_thread(_run)


@tool
async def glob_files(pattern: str, path: str = ".") -> str:
    """글롭 패턴으로 파일 찾기. ** 재귀 지원.

    예: glob_files("**/*.py", "C:/Users/lkh/myapp")
        glob_files("src/**/*.tsx", "/path/to/project")
    """
    def _run() -> str:
        try:
            root = Path(path)
            if not root.exists():
                return f"ERROR 경로 없음: {path}"
            files = []
            for p in root.glob(pattern):
                if any(part in _EXCLUDE_DIRS for part in p.parts):
                    continue
                files.append(str(p))
                if len(files) >= 100:
                    files.append("... (100개 초과 생략)")
                    break
            if not files:
                return "(매칭 없음)"
            return f"{len(files)}개:\n" + "\n".join(files)
        except Exception as e:
            return f"ERROR: {e}"
    return await asyncio.to_thread(_run)


@tool
async def tree(path: str, max_depth: int = 3) -> str:
    """디렉터리 트리 출력 (최대 200줄).
    venv, __pycache__, node_modules, .git 등 자동 제외.
    """
    def _run() -> str:
        try:
            root = Path(path)
            if not root.exists():
                return f"ERROR 경로 없음: {path}"
            lines = [f"{root}/"]

            def walk(d: Path, prefix: str, depth: int):
                if depth >= max_depth or len(lines) >= 200:
                    return
                try:
                    children = sorted(
                        d.iterdir(),
                        key=lambda x: (not x.is_dir(), x.name.lower()),
                    )
                except PermissionError:
                    return
                children = [c for c in children if c.name not in _EXCLUDE_DIRS]
                for i, c in enumerate(children):
                    if len(lines) >= 200:
                        lines.append(f"{prefix}... (200줄 초과 생략)")
                        return
                    is_last = (i == len(children) - 1)
                    branch = "└── " if is_last else "├── "
                    suffix = "/" if c.is_dir() else ""
                    lines.append(f"{prefix}{branch}{c.name}{suffix}")
                    if c.is_dir():
                        ext = "    " if is_last else "│   "
                        walk(c, prefix + ext, depth + 1)

            walk(root, "", 0)
            return "\n".join(lines)
        except Exception as e:
            return f"ERROR: {e}"
    return await asyncio.to_thread(_run)


@tool
async def run_command(
    command: str,
    working_dir: str = "",
    shell: str = "powershell",
    timeout_sec: int = 120,
) -> str:
    """명령을 지정된 셸에서 실행. working_dir 지정 시 그 폴더에서 실행.

    shell: 'powershell' (기본) / 'cmd' / 'bash' (Git Bash)
    timeout_sec: 최대 실행 시간 (기본 120초, 빌드/테스트에는 더 길게)

    예시:
      run_command("pytest -q", "C:/Users/lkh/myapp")
      run_command("npm test", "C:/Users/lkh/myapp", shell="cmd")
      run_command("python -m ruff check .", "C:/.../proj")
    """
    return await asyncio.to_thread(
        _run_shell_sync, command, working_dir, shell, timeout_sec
    )


@tool
async def git_status(path: str) -> str:
    """git status -sb (브랜치 + 간결 변경사항). path는 저장소 폴더."""
    return await asyncio.to_thread(
        _run_shell_sync, "git status -sb", path, "powershell", 30
    )


@tool
async def git_diff(path: str, staged: bool = False) -> str:
    """git diff (또는 --staged) 출력. path는 저장소 폴더."""
    cmd = "git diff --staged" if staged else "git diff"
    return await asyncio.to_thread(
        _run_shell_sync, cmd, path, "powershell", 30
    )


@tool
async def git_log(path: str, n: int = 10) -> str:
    """git log --oneline -n N. path는 저장소 폴더."""
    return await asyncio.to_thread(
        _run_shell_sync, f"git log --oneline -n {n}", path, "powershell", 30
    )


CODING_TOOLS = [
    edit_file,
    search_code,
    glob_files,
    tree,
    run_command,
    git_status,
    git_diff,
    git_log,
]
