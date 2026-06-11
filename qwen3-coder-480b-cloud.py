#!/usr/bin/env python3
"""
Claude Code-like coding agent using qwen3-coder:480b-cloud via LangGraph.

Required packages:
    pip install langgraph langchain langchain-openai

Environment variables:
    QWEN_API_KEY   - API key (default: "ollama" for local Ollama)
    QWEN_BASE_URL  - API base URL (default: http://localhost:11434/v1)
    QWEN_MODEL     - Model name (default: qwen3-coder:480b-cloud)
"""

import os
import subprocess
import glob as glob_module
import re
import sys
from pathlib import Path
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

MODEL_NAME = os.environ.get("QWEN_MODEL", "qwen3-coder:480b-cloud")
BASE_URL    = os.environ.get("QWEN_BASE_URL", "http://192.168.0.201:11435/v1")
API_KEY     = os.environ.get("QWEN_API_KEY", "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBBY9CaTWNhbj16c1/vwrv8gzY+xOdqECKH46wSYZtZy")

llm = ChatOpenAI(
    model=MODEL_NAME,
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=0,
    streaming=False,
)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def read_file(file_path: str, offset: int = 0, limit: int = 2000) -> str:
    """Read a file and return its contents with line numbers.

    Args:
        file_path: Absolute or relative path to the file.
        offset: Line number to start reading from (0-indexed).
        limit: Maximum number of lines to return.
    """
    path = Path(file_path)
    if not path.exists():
        return f"Error: File not found: {file_path}"
    if not path.is_file():
        return f"Error: Not a file: {file_path}"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[offset : offset + limit]
        numbered = "\n".join(f"{offset + i + 1}\t{line}" for i, line in enumerate(selected))
        total = len(lines)
        header = f"[File: {file_path} ({total} lines total, showing {offset+1}-{offset+len(selected)})]"
        return f"{header}\n{numbered}"
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def write_file(file_path: str, content: str) -> str:
    """Write (create or overwrite) a file with given content.

    Args:
        file_path: Path to the file to write.
        content: Full content to write to the file.
    """
    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        lines = content.count("\n") + (1 if content else 0)
        return f"Written {lines} lines to {file_path}"
    except Exception as e:
        return f"Error writing file: {e}"


@tool
def edit_file(file_path: str, old_string: str, new_string: str) -> str:
    """Replace an exact string in a file with a new string. The old_string must match exactly (including whitespace/indentation).

    Args:
        file_path: Path to the file to edit.
        old_string: The exact text to find and replace.
        new_string: The text to replace it with.
    """
    path = Path(file_path)
    if not path.exists():
        return f"Error: File not found: {file_path}"
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        count = content.count(old_string)
        if count == 0:
            return f"Error: old_string not found in {file_path}"
        if count > 1:
            return f"Error: old_string appears {count} times in {file_path}. Provide more context to make it unique."
        new_content = content.replace(old_string, new_string, 1)
        path.write_text(new_content, encoding="utf-8")
        return f"Successfully edited {file_path}"
    except Exception as e:
        return f"Error editing file: {e}"


@tool
def bash(command: str, timeout: int = 30) -> str:
    """Execute a shell command and return stdout + stderr.

    Args:
        command: Shell command to execute.
        timeout: Timeout in seconds (default 30, max 120).
    """
    timeout = min(int(timeout), 120)
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        output_parts = []
        if result.stdout:
            output_parts.append(result.stdout)
        if result.stderr:
            output_parts.append(f"[stderr]\n{result.stderr}")
        if result.returncode != 0:
            output_parts.append(f"[exit code: {result.returncode}]")
        return "\n".join(output_parts) if output_parts else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout}s"
    except Exception as e:
        return f"Error: {e}"


@tool
def glob_search(pattern: str, path: Optional[str] = None) -> str:
    """Find files matching a glob pattern, sorted by modification time.

    Args:
        pattern: Glob pattern like '**/*.py' or 'src/**/*.ts'.
        path: Directory to search in (defaults to current directory).
    """
    base = Path(path) if path else Path.cwd()
    try:
        matches = sorted(
            base.glob(pattern),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not matches:
            return f"No files matched: {pattern}"
        lines = [str(m) for m in matches[:200]]
        result = "\n".join(lines)
        if len(matches) > 200:
            result += f"\n... and {len(matches) - 200} more"
        return result
    except Exception as e:
        return f"Error: {e}"


@tool
def grep_search(
    pattern: str,
    path: Optional[str] = None,
    file_glob: Optional[str] = None,
    case_insensitive: bool = False,
    context_lines: int = 2,
) -> str:
    """Search file contents using a regex pattern (ripgrep-style).

    Args:
        pattern: Regular expression to search for.
        path: Directory or file to search in.
        file_glob: Glob pattern to filter files, e.g. '*.py'.
        case_insensitive: Whether to ignore case.
        context_lines: Lines of context before/after each match.
    """
    cmd_parts = ["rg" if _has_rg() else "grep -r"]
    if _has_rg():
        cmd_parts = ["rg", "--no-heading", "-n"]
        if case_insensitive:
            cmd_parts.append("-i")
        if context_lines:
            cmd_parts += ["-C", str(context_lines)]
        if file_glob:
            cmd_parts += ["-g", file_glob]
        cmd_parts.append(pattern)
        if path:
            cmd_parts.append(path)
    else:
        cmd_parts = ["grep", "-r", "-n"]
        if case_insensitive:
            cmd_parts.append("-i")
        if context_lines:
            cmd_parts += [f"-C{context_lines}"]
        if file_glob:
            cmd_parts += ["--include", file_glob]
        cmd_parts.append(pattern)
        if path:
            cmd_parts.append(path)

    try:
        result = subprocess.run(
            cmd_parts,
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        output = result.stdout.strip()
        if not output:
            return f"No matches found for: {pattern}"
        lines = output.splitlines()
        if len(lines) > 500:
            output = "\n".join(lines[:500]) + f"\n... ({len(lines)-500} more lines)"
        return output
    except Exception as e:
        return f"Error: {e}"


def _has_rg() -> bool:
    try:
        subprocess.run(["rg", "--version"], capture_output=True, timeout=3)
        return True
    except Exception:
        return False


@tool
def list_directory(path: str = ".") -> str:
    """List files and directories at a given path.

    Args:
        path: Directory path to list (default: current directory).
    """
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
                size = entry.stat().st_size
                lines.append(f"[FILE] {entry.name}  ({size:,} bytes)")
        if not lines:
            return f"Empty directory: {path}"
        return f"Contents of {p.resolve()}:\n" + "\n".join(lines)
    except PermissionError:
        return f"Error: Permission denied: {path}"
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert software engineering assistant, similar to Claude Code.
You have access to tools that let you read, write, and edit files, run shell commands,
search for files, and grep through code.

Guidelines:
- When modifying files, ALWAYS read them first to understand the current content.
- Use edit_file for targeted changes; use write_file only for new files or full rewrites.
- Prefer small, focused changes over large rewrites.
- Run tests or the relevant command after making changes to verify correctness.
- Be concise — explain what you're doing and why, but skip obvious commentary.
- If a task is ambiguous, ask a clarifying question before diving in.
- Think step-by-step for complex tasks.
"""

# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

TOOLS = [
    read_file,
    write_file,
    edit_file,
    bash,
    glob_search,
    grep_search,
    list_directory,
]

agent = create_react_agent(
    model=llm,
    tools=TOOLS,
    prompt=SYSTEM_PROMPT,
)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_banner() -> None:
    print("=" * 60)
    print(f"  Qwen3-Coder Agent  ({MODEL_NAME})")
    print(f"  Endpoint: {BASE_URL}")
    print("  Type 'exit' or 'quit' to exit, '/clear' to reset history")
    print("=" * 60)
    print()


def run_cli() -> None:
    print_banner()
    conversation_history: list = []

    while True:
        try:
            user_input = input("\033[1;32m> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        if user_input == "/clear":
            conversation_history.clear()
            print("Conversation history cleared.")
            continue

        conversation_history.append(HumanMessage(content=user_input))

        print()
        try:
            result = agent.invoke({"messages": conversation_history})
            messages = result["messages"]
            # Print assistant messages and tool results
            for msg in messages[len(conversation_history):]:
                role = getattr(msg, "type", type(msg).__name__)
                if role in ("ai", "AIMessage") or hasattr(msg, "content") and not hasattr(msg, "tool_call_id"):
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            print(f"\033[1;34m[Tool call: {tc['name']}]\033[0m")
                            args_str = str(tc.get("args", {}))
                            if len(args_str) > 200:
                                args_str = args_str[:200] + "..."
                            print(f"  Args: {args_str}")
                    if msg.content:
                        print(f"\033[1;37m{msg.content}\033[0m")
                elif hasattr(msg, "tool_call_id"):
                    content = msg.content
                    if len(content) > 500:
                        content = content[:500] + f"\n... [{len(msg.content) - 500} chars truncated]"
                    print(f"\033[0;33m[Tool result]\033[0m {content}")
            # Update history with full conversation
            conversation_history = list(messages)
        except KeyboardInterrupt:
            print("\n[Interrupted]")
        except Exception as e:
            print(f"\033[1;31mError: {e}\033[0m")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Non-interactive: treat all args as a single prompt
        prompt = " ".join(sys.argv[1:])
        result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
        for msg in result["messages"]:
            if msg.content and not hasattr(msg, "tool_call_id"):
                if not (hasattr(msg, "tool_calls") and msg.tool_calls and not msg.content):
                    print(msg.content)
    else:
        run_cli()
