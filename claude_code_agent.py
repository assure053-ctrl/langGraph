"""
Claude Code-like Agent
Anthropic SDK + LangGraph

파일 읽기/쓰기/편집, 쉘 명령 실행, 코드 검색 기능을 갖춘
대화형 코딩 에이전트

설치:
    pip install anthropic langgraph python-dotenv

실행:
    python claude_code_agent.py                   # 대화형
    python claude_code_agent.py "작업 내용"       # 단발 실행
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, Literal, Optional

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
import anthropic

load_dotenv()

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------

MODEL = "claude-opus-4-7"
MAX_ITERATIONS = 50

client = anthropic.Anthropic()

SYSTEM_PROMPT = """You are an expert software engineering assistant, similar to Claude Code.
You have access to tools that let you read, write, and edit files, run shell commands,
search for files, and grep through code.

Guidelines:
- When modifying files, ALWAYS read them first to understand the current content.
- Use edit_file for targeted changes; use write_file only for new files or complete rewrites.
- Prefer small, focused changes over large rewrites.
- Run tests or the relevant command after making changes to verify correctness.
- Be concise — explain what you're doing and why, but skip obvious commentary.
- If a task is ambiguous, ask a clarifying question before diving in.
- Think step-by-step for complex tasks.
- Always respond in the same language the user used."""

# ---------------------------------------------------------------------------
# 툴 스키마
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "read_file",
        "description": "Read a file and return its contents with line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Absolute or relative path to the file"},
                "offset": {"type": "integer", "description": "Line number to start reading from (0-indexed)", "default": 0},
                "limit": {"type": "integer", "description": "Maximum number of lines to return", "default": 2000},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write (create or overwrite) a file with given content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the file to write"},
                "content": {"type": "string", "description": "Full content to write"},
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Replace an exact string in a file with a new string. "
            "old_string must match exactly (including whitespace/indentation). "
            "Fails if old_string appears 0 or more than 1 time."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string", "description": "Exact text to find and replace"},
                "new_string": {"type": "string", "description": "Text to replace it with"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "bash",
        "description": "Execute a shell command and return stdout + stderr. Timeout max 120s.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default 30, max 120)", "default": 30},
            },
            "required": ["command"],
        },
    },
    {
        "name": "glob_search",
        "description": "Find files matching a glob pattern, sorted by modification time.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern like '**/*.py' or 'src/**/*.ts'"},
                "path": {"type": "string", "description": "Directory to search in (default: current directory)"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "grep_search",
        "description": "Search file contents using a regex pattern.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression to search for"},
                "path": {"type": "string", "description": "File or directory to search in"},
                "file_glob": {"type": "string", "description": "Glob to filter files, e.g. '*.py'"},
                "case_insensitive": {"type": "boolean", "default": False},
                "context_lines": {"type": "integer", "description": "Lines of context around each match", "default": 2},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "list_directory",
        "description": "List files and directories at a given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path (default: current directory)", "default": "."},
            },
            "required": [],
        },
    },
]

# ---------------------------------------------------------------------------
# 툴 구현
# ---------------------------------------------------------------------------

def _read_file(file_path: str, offset: int = 0, limit: int = 2000) -> str:
    path = Path(file_path)
    if not path.exists():
        return f"Error: File not found: {file_path}"
    if not path.is_file():
        return f"Error: Not a file: {file_path}"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[offset: offset + limit]
        numbered = "\n".join(f"{offset + i + 1}\t{line}" for i, line in enumerate(selected))
        header = f"[File: {file_path} ({len(lines)} lines total, showing {offset+1}-{offset+len(selected)})]"
        return f"{header}\n{numbered}"
    except Exception as e:
        return f"Error reading file: {e}"


def _write_file(file_path: str, content: str) -> str:
    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Written {content.count(chr(10)) + 1} lines to {file_path}"
    except Exception as e:
        return f"Error writing file: {e}"


def _edit_file(file_path: str, old_string: str, new_string: str) -> str:
    path = Path(file_path)
    if not path.exists():
        return f"Error: File not found: {file_path}"
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        count = content.count(old_string)
        if count == 0:
            return f"Error: old_string not found in {file_path}"
        if count > 1:
            return f"Error: old_string appears {count} times. Provide more context to make it unique."
        path.write_text(content.replace(old_string, new_string, 1), encoding="utf-8")
        return f"Successfully edited {file_path}"
    except Exception as e:
        return f"Error editing file: {e}"


def _bash(command: str, timeout: int = 30) -> str:
    timeout = min(int(timeout), 120)
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            timeout=timeout, encoding="utf-8", errors="replace",
        )
        parts = []
        if result.stdout:
            parts.append(result.stdout)
        if result.stderr:
            parts.append(f"[stderr]\n{result.stderr}")
        if result.returncode != 0:
            parts.append(f"[exit code: {result.returncode}]")
        return "\n".join(parts) if parts else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout}s"
    except Exception as e:
        return f"Error: {e}"


def _glob_search(pattern: str, path: Optional[str] = None) -> str:
    base = Path(path) if path else Path.cwd()
    try:
        matches = sorted(base.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        if not matches:
            return f"No files matched: {pattern}"
        lines = [str(m) for m in matches[:200]]
        result = "\n".join(lines)
        if len(matches) > 200:
            result += f"\n... and {len(matches) - 200} more"
        return result
    except Exception as e:
        return f"Error: {e}"


def _has_rg() -> bool:
    try:
        subprocess.run(["rg", "--version"], capture_output=True, timeout=3)
        return True
    except Exception:
        return False


def _grep_search(
    pattern: str,
    path: Optional[str] = None,
    file_glob: Optional[str] = None,
    case_insensitive: bool = False,
    context_lines: int = 2,
) -> str:
    if _has_rg():
        cmd = ["rg", "--no-heading", "-n"]
        if case_insensitive:
            cmd.append("-i")
        if context_lines:
            cmd += ["-C", str(context_lines)]
        if file_glob:
            cmd += ["-g", file_glob]
        cmd.append(pattern)
        if path:
            cmd.append(path)
    else:
        cmd = ["grep", "-r", "-n"]
        if case_insensitive:
            cmd.append("-i")
        if context_lines:
            cmd += [f"-C{context_lines}"]
        if file_glob:
            cmd += ["--include", file_glob]
        cmd.append(pattern)
        if path:
            cmd.append(path)

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=30, encoding="utf-8", errors="replace",
        )
        output = result.stdout.strip()
        if not output:
            return f"No matches found for: {pattern}"
        lines = output.splitlines()
        if len(lines) > 500:
            output = "\n".join(lines[:500]) + f"\n... ({len(lines) - 500} more lines)"
        return output
    except Exception as e:
        return f"Error: {e}"


def _list_directory(path: str = ".") -> str:
    p = Path(path)
    if not p.exists():
        return f"Error: Path does not exist: {path}"
    if not p.is_dir():
        return f"Error: Not a directory: {path}"
    try:
        entries = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
        lines = []
        for entry in entries:
            if entry.is_dir():
                lines.append(f"[DIR]  {entry.name}/")
            else:
                lines.append(f"[FILE] {entry.name}  ({entry.stat().st_size:,} bytes)")
        if not lines:
            return f"Empty directory: {path}"
        return f"Contents of {p.resolve()}:\n" + "\n".join(lines)
    except PermissionError:
        return f"Error: Permission denied: {path}"
    except Exception as e:
        return f"Error: {e}"


TOOL_HANDLERS = {
    "read_file":      lambda i: _read_file(**i),
    "write_file":     lambda i: _write_file(**i),
    "edit_file":      lambda i: _edit_file(**i),
    "bash":           lambda i: _bash(**i),
    "glob_search":    lambda i: _glob_search(**i),
    "grep_search":    lambda i: _grep_search(**i),
    "list_directory": lambda i: _list_directory(i.get("path", ".")),
}

# ---------------------------------------------------------------------------
# 상태
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: list
    pending_tools: list
    stop_reason: str
    iterations: int
    total_usage: dict


# ---------------------------------------------------------------------------
# 토큰 사용량
# ---------------------------------------------------------------------------

def _accumulate_usage(usage, cumulative: dict):
    input_tok   = usage.input_tokens
    output_tok  = usage.output_tokens
    cache_read  = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    step_cost   = (input_tok / 1_000_000) * 5.0 + (output_tok / 1_000_000) * 25.0

    print(
        f"  \033[2m[토큰] 입력 {input_tok:,}  출력 {output_tok:,}"
        f"  캐시읽기 {cache_read:,}  비용 ${step_cost:.4f}\033[0m"
    )

    cumulative["input_tokens"]                += input_tok
    cumulative["output_tokens"]               += output_tok
    cumulative["cache_read_input_tokens"]     += cache_read
    cumulative["cache_creation_input_tokens"] += cache_write
    cumulative["total_cost_usd"]              += step_cost


def print_cumulative_usage(cumulative: dict):
    krw = cumulative["total_cost_usd"] * 1380
    print(
        f"\n\033[2m총 입력 {cumulative['input_tokens']:,}  "
        f"출력 {cumulative['output_tokens']:,}  "
        f"비용 ${cumulative['total_cost_usd']:.4f} (약 {krw:.0f}원)\033[0m"
    )


# ---------------------------------------------------------------------------
# LangGraph 노드
# ---------------------------------------------------------------------------

def call_claude(state: AgentState) -> AgentState:
    step = state["iterations"] + 1
    print(f"\n\033[2m[스텝 {step}] Claude 호출 중...\033[0m")

    response = client.messages.create(
        model=MODEL,
        max_tokens=8096,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        messages=state["messages"],
    )

    cumulative = dict(state["total_usage"])
    _accumulate_usage(response.usage, cumulative)

    assistant_content = []
    pending_tools = []

    for block in response.content:
        assistant_content.append(block.model_dump())
        if block.type == "text" and block.text:
            print(f"\n\033[1;37m{block.text}\033[0m")
        elif block.type == "tool_use":
            preview = _tool_preview(block.name, block.input)
            print(f"\n  \033[1;34m[{block.name}]\033[0m {preview}")
            pending_tools.append({"id": block.id, "name": block.name, "input": block.input})

    return {
        **state,
        "messages": state["messages"] + [{"role": "assistant", "content": assistant_content}],
        "pending_tools": pending_tools,
        "stop_reason": response.stop_reason,
        "iterations": step,
        "total_usage": cumulative,
    }


def run_tools(state: AgentState) -> AgentState:
    tool_results = []

    for tool in state["pending_tools"]:
        name = tool["name"]
        try:
            result = TOOL_HANDLERS[name](tool["input"])
        except Exception as e:
            result = f"Error: {e}"

        display = result if len(result) <= 400 else result[:400] + f"\n  ... [{len(result) - 400} chars truncated]"
        print(f"  \033[0;33m→ {display}\033[0m")

        tool_results.append({
            "type": "tool_result",
            "tool_use_id": tool["id"],
            "content": result,
        })

    return {
        **state,
        "messages": state["messages"] + [{"role": "user", "content": tool_results}],
        "pending_tools": [],
    }


def router(state: AgentState) -> Literal["run_tools", "__end__"]:
    if state["iterations"] >= MAX_ITERATIONS:
        print(f"\n최대 반복 수({MAX_ITERATIONS}) 도달 — 종료합니다.")
        return END
    if state["pending_tools"]:
        return "run_tools"
    return END


def _tool_preview(name: str, inp: dict) -> str:
    if name == "bash":
        cmd = inp.get("command", "")
        return cmd[:120] + ("..." if len(cmd) > 120 else "")
    if name in ("read_file", "write_file", "edit_file"):
        return inp.get("file_path", "")
    if name == "glob_search":
        return inp.get("pattern", "")
    if name == "grep_search":
        p = inp.get("pattern", "")
        g = inp.get("file_glob", "")
        return f"{p}  {g}".strip()
    if name == "list_directory":
        return inp.get("path", ".")
    return ""


# ---------------------------------------------------------------------------
# 그래프 빌드
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("call_claude", call_claude)
    graph.add_node("run_tools", run_tools)
    graph.set_entry_point("call_claude")
    graph.add_conditional_edges("call_claude", router, {"run_tools": "run_tools", END: END})
    graph.add_edge("run_tools", "call_claude")
    return graph.compile()


def _empty_usage() -> dict:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "total_cost_usd": 0.0,
    }


# ---------------------------------------------------------------------------
# CLI 대화 루프
# ---------------------------------------------------------------------------

def run_interactive():
    app = build_graph()
    history: list = []
    session_usage = _empty_usage()

    print("=" * 55)
    print(f"  Claude Code Agent  ({MODEL})")
    print("  종료: exit   히스토리 초기화: /clear   비용: /cost")
    print("=" * 55)

    while True:
        try:
            user_input = input("\n\033[1;32m> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        if user_input == "/clear":
            history.clear()
            print("히스토리 초기화됨.")
            continue

        if user_input == "/cost":
            print_cumulative_usage(session_usage)
            continue

        history.append({"role": "user", "content": user_input})

        state: AgentState = {
            "messages": history,
            "pending_tools": [],
            "stop_reason": "",
            "iterations": 0,
            "total_usage": _empty_usage(),
        }

        try:
            result = app.invoke(state, config={"recursion_limit": MAX_ITERATIONS * 3})
        except KeyboardInterrupt:
            print("\n[중단됨]")
            history.pop()
            continue
        except Exception as e:
            print(f"\033[1;31mError: {e}\033[0m")
            history.pop()
            continue

        # 누적 비용 갱신
        for k in session_usage:
            session_usage[k] += result["total_usage"].get(k, 0)

        print_cumulative_usage(result["total_usage"])

        # 다음 턴을 위해 히스토리 업데이트 (tool_result 메시지 제외하고 user/assistant만 유지)
        history = [
            m for m in result["messages"]
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
            and not (
                isinstance(m.get("content"), list)
                and m["content"]
                and isinstance(m["content"][0], dict)
                and m["content"][0].get("type") == "tool_result"
            )
        ]


# ---------------------------------------------------------------------------
# 단발 실행
# ---------------------------------------------------------------------------

def run_once(prompt: str):
    app = build_graph()
    state: AgentState = {
        "messages": [{"role": "user", "content": prompt}],
        "pending_tools": [],
        "stop_reason": "",
        "iterations": 0,
        "total_usage": _empty_usage(),
    }
    result = app.invoke(state, config={"recursion_limit": MAX_ITERATIONS * 3})
    print_cumulative_usage(result["total_usage"])


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_once(" ".join(sys.argv[1:]))
    else:
        run_interactive()
