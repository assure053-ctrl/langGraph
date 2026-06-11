"""
gemma4:31b-cloud 기반 자율 에이전트 (LangGraph)

- 코드 작성·실행, 쉘 명령, Windows GUI 제어 (pyautogui)를 모두 수행
- JSON 액션 프로토콜 사용 (gemma는 native tool calling 미지원)
- 변수 상태는 스텝 간 유지됨 (continuation)

설치:
    pip install langgraph langchain-openai python-dotenv pyautogui pyperclip pillow mss

실행:
    python gemma_agent.py
    python gemma_agent.py --task "메모장 열고 안녕하세요 입력해줘"

⚠️ 보안: LLM이 작성한 임의 Python 코드를 그대로 실행합니다.
"""

import asyncio
import io
import json
import os
import re
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from typing import Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

load_dotenv()

# ── 설정 ─────────────────────────────────────────────────────────────────────

OLLAMA_BASE_URL = os.getenv("OLLAMA_BROWSER_BASE_URL", "http://192.168.0.201:11435") + "/v1"
MODEL_NAME      = os.getenv("GEMMA_AGENT_MODEL", "gemma4:31b-cloud")
MAX_STEPS       = 20
LLM_TIMEOUT     = int(os.getenv("LLM_TIMEOUT", "300"))

llm = ChatOpenAI(
    base_url=OLLAMA_BASE_URL,
    api_key="ollama",
    model=MODEL_NAME,
    temperature=0,
    timeout=LLM_TIMEOUT,
    max_tokens=2048,
    streaming=False,
)


# ── 상태 ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    task: str
    history: list[dict]
    locals_dict: dict
    step: int
    last_action: str
    last_code: str
    last_action_data: dict   # full action params for file ops
    last_stdout: str
    last_stderr: str
    done: bool
    final_message: str


# ── 시스템 프롬프트 ──────────────────────────────────────────────────────────

PLANNER_PROMPT_TEMPLATE = r"""당신은 Windows 컴퓨터를 자율적으로 제어하는 AI 에이전트입니다.
사용자의 작업을 보고 다음에 실행할 단일 액션을 JSON으로 응답합니다.

## 환경
- OS: Windows 10
- 작업 디렉터리: C:\langgraph-agent
- Python 가상환경 (변수는 스텝 간 유지됨)

## 사용 가능한 라이브러리
- os, sys, subprocess, json, glob, re, shutil, datetime, time, pathlib.Path
- pyautogui (마우스/키보드)
- pyperclip (클립보드 — 한국어 입력 시 필수)
- PIL.ImageGrab, mss (스크린샷)
- pandas, openpyxl (엑셀)
- requests (HTTP)

## 액션 종류 (반드시 하나)

1) 코드 실행:
{{"thought": "현재 디렉터리 확인", "action": "code", "code": "import os\nprint(os.getcwd())"}}

2) PowerShell 명령:
{{"thought": "설치된 파이썬 패키지 목록 확인", "action": "bash", "command": "pip list"}}

3) 파일 읽기 (라인번호 포함 출력):
{{"thought": "main.py 내용 확인", "action": "read_file", "path": "main.py"}}

4) 파일 쓰기 (생성 또는 덮어쓰기):
{{"thought": "새 스크립트 생성", "action": "write_file", "path": "output.py", "content": "print('hello')"}}

5) 파일 수정 (old_str → new_str 정확 치환, 반드시 read_file 후 사용):
{{"thought": "함수명 변경", "action": "edit_file", "path": "main.py", "old_str": "def old_func():", "new_str": "def new_func():"}}

6) 파일 목록 (glob 패턴):
{{"thought": "Python 파일 목록 확인", "action": "list_files", "pattern": "**/*.py"}}

7) 작업 완료:
{{"thought": "모든 작업이 끝남", "action": "done", "message": "최종 결과 요약"}}

## 응답 규칙
1. 응답은 단일 JSON 객체만. 마크다운(```) 금지. 다른 설명 텍스트도 금지.
2. thought 필드는 30자 이내로 짧게.
3. 한 번에 하나의 작은 단계만 실행.
4. 파일을 수정하기 전에 반드시 read_file로 먼저 내용을 확인.
5. edit_file의 old_str은 파일에서 읽은 정확한 문자열이어야 함 (공백/들여쓰기 포함).
6. code 액션에서 print()로 결과를 출력해야 다음 스텝에서 볼 수 있음.
7. 완료되면 반드시 "done" 액션.

## Windows GUI 제어 패턴 (참고용 — 필요할 때만 사용)

# 앱 실행
import subprocess
subprocess.Popen(["notepad.exe"])
import time; time.sleep(1)

# 한국어 텍스트 입력 (반드시 클립보드 경유)
import pyperclip, pyautogui
pyperclip.copy("안녕하세요")
pyautogui.hotkey("ctrl", "v")

# 영어/숫자 입력
pyautogui.write("Hello 123", interval=0.03)

# 키 조합
pyautogui.hotkey("ctrl", "s")
pyautogui.press("enter")

# 클릭 (좌표는 화면을 본 후에만 사용)
pyautogui.click(500, 300)

# 실행 대화상자 열기
pyautogui.hotkey("win", "r")
time.sleep(0.5)
pyperclip.copy("calc")
pyautogui.hotkey("ctrl", "v")
pyautogui.press("enter")

# 스크린샷 저장 (모델은 이미지를 볼 수 없으므로 파일에만 저장)
from PIL import ImageGrab
ImageGrab.grab().save("screen.png")
print("스크린샷 저장 완료")

## 현재 작업
{task}

## 이전 스텝 (최근 3개)
{history}

## 직전 stdout
{last_stdout}

## 직전 stderr (오류가 있다면)
{last_stderr}

다음 단일 액션을 JSON으로만 응답하세요.
"""


def _format_history(history: list[dict]) -> str:
    if not history:
        return "(없음)"
    lines = []
    for h in history[-3:]:
        thought = (h.get("thought") or "")[:60]
        action  = h.get("action", "?")
        body    = (h.get("code") or h.get("command") or "")[:120]
        out     = (h.get("stdout") or "")[:120]
        err     = (h.get("stderr") or "")[:120]
        lines.append(f"[스텝 {h['step']}] {action} | {thought}")
        if body:
            lines.append(f"  → {body}")
        if out:
            lines.append(f"  stdout: {out}")
        if err:
            lines.append(f"  stderr: {err}")
    return "\n".join(lines)


# ── JSON 파싱 (gemma의 마크다운/think 대응) ──────────────────────────────────

def _parse_json(raw: str) -> dict | None:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # 1) ```json 블록 우선
    md = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if md:
        try:
            return json.loads(md.group(1))
        except json.JSONDecodeError:
            pass

    # 2) 그대로 파싱
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # 3) 첫 번째 { ... } 추출
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    # 4) 필드 단위 복구
    action_m  = re.search(r'"action"\s*:\s*"(\w+)"', raw)
    code_m    = re.search(r'"code"\s*:\s*"(.*?)(?:"\s*[,}]|$)', raw, re.DOTALL)
    cmd_m     = re.search(r'"command"\s*:\s*"(.*?)(?:"\s*[,}]|$)', raw, re.DOTALL)
    msg_m     = re.search(r'"message"\s*:\s*"(.*?)(?:"\s*[,}]|$)', raw, re.DOTALL)
    if action_m:
        action = action_m.group(1)
        result = {"action": action, "thought": "(복구됨)"}
        if action == "code" and code_m:
            val = code_m.group(1).replace('\\"', '"').replace("\\n", "\n")
            if "실행할" in val or "Python 코드" in val or "코드 작성" in val:
                return None
            result["code"] = val
        elif action == "bash" and cmd_m:
            result["command"] = cmd_m.group(1).replace('\\"', '"').replace("\\n", "\n")
        elif action == "done":
            result["message"] = msg_m.group(1) if msg_m else "작업 완료"
        return result

    return None


# ── 노드 1: 계획 ─────────────────────────────────────────────────────────────

async def plan(state: AgentState) -> AgentState:
    prompt = PLANNER_PROMPT_TEMPLATE.format(
        task=state["task"],
        history=_format_history(state["history"]),
        last_stdout=(state.get("last_stdout") or "(없음)")[:1500],
        last_stderr=(state.get("last_stderr") or "(없음)")[:800],
    )

    try:
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        raw = resp.content.strip()
    except Exception as e:
        print(f"[STEP {state['step']}] ⚠️ LLM 호출 실패: {e}")
        state["done"] = True
        state["final_message"] = f"LLM 오류: {e}"
        return state

    action = _parse_json(raw)
    if action is None:
        print(f"[STEP {state['step']}] ⚠️ JSON 파싱 실패: {raw[:300]}")
        state["done"] = True
        state["final_message"] = f"파싱 실패: {raw[:300]}"
        return state

    name = action.get("action")
    thought = (action.get("thought") or "")[:120]
    print(f"\n[STEP {state['step']}] 🧠 {name} | {thought}")

    if name == "done":
        state["done"] = True
        state["final_message"] = action.get("message", "작업 완료")
        state["history"].append({
            "step": state["step"], "action": "done",
            "thought": thought, "code": "", "command": "",
            "stdout": "", "stderr": "",
        })
        return state

    if name == "code":
        code = (action.get("code") or "").strip()
        if not code:
            state["done"] = True
            state["final_message"] = "code가 비어있음"
            return state
        state["last_action"] = "code"
        state["last_code"] = code
        state["last_action_data"] = {}
        state["history"].append({
            "step": state["step"], "action": "code",
            "thought": thought, "code": code, "command": "",
            "stdout": "", "stderr": "",
        })
        preview = code if len(code) < 300 else code[:300] + "..."
        print(f"[STEP {state['step']}] 📝 code:\n{preview}")
        return state

    if name == "bash":
        cmd = (action.get("command") or "").strip()
        if not cmd:
            state["done"] = True
            state["final_message"] = "command가 비어있음"
            return state
        state["last_action"] = "bash"
        state["last_code"] = cmd
        state["last_action_data"] = {}
        state["history"].append({
            "step": state["step"], "action": "bash",
            "thought": thought, "code": "", "command": cmd,
            "stdout": "", "stderr": "",
        })
        print(f"[STEP {state['step']}] 💻 PowerShell: {cmd[:200]}")
        return state

    if name == "read_file":
        path = (action.get("path") or "").strip()
        if not path:
            state["done"] = True
            state["final_message"] = "read_file: path가 비어있음"
            return state
        state["last_action"] = "read_file"
        state["last_code"] = path
        state["last_action_data"] = {"path": path}
        state["history"].append({
            "step": state["step"], "action": "read_file",
            "thought": thought, "code": "", "command": f"read: {path}",
            "stdout": "", "stderr": "",
        })
        print(f"[STEP {state['step']}] 📖 read_file: {path}")
        return state

    if name == "write_file":
        path = (action.get("path") or "").strip()
        content = action.get("content", "")
        if not path:
            state["done"] = True
            state["final_message"] = "write_file: path가 비어있음"
            return state
        state["last_action"] = "write_file"
        state["last_code"] = path
        state["last_action_data"] = {"path": path, "content": content}
        state["history"].append({
            "step": state["step"], "action": "write_file",
            "thought": thought, "code": "", "command": f"write: {path}",
            "stdout": "", "stderr": "",
        })
        print(f"[STEP {state['step']}] ✍️  write_file: {path} ({len(content)} chars)")
        return state

    if name == "edit_file":
        path = (action.get("path") or "").strip()
        old_str = action.get("old_str", "")
        new_str = action.get("new_str", "")
        if not path or not old_str:
            state["done"] = True
            state["final_message"] = "edit_file: path 또는 old_str이 비어있음"
            return state
        state["last_action"] = "edit_file"
        state["last_code"] = path
        state["last_action_data"] = {"path": path, "old_str": old_str, "new_str": new_str}
        state["history"].append({
            "step": state["step"], "action": "edit_file",
            "thought": thought, "code": "", "command": f"edit: {path}",
            "stdout": "", "stderr": "",
        })
        print(f"[STEP {state['step']}] ✏️  edit_file: {path}")
        return state

    if name == "list_files":
        pattern = (action.get("pattern") or "**/*").strip()
        state["last_action"] = "list_files"
        state["last_code"] = pattern
        state["last_action_data"] = {"pattern": pattern}
        state["history"].append({
            "step": state["step"], "action": "list_files",
            "thought": thought, "code": "", "command": f"glob: {pattern}",
            "stdout": "", "stderr": "",
        })
        print(f"[STEP {state['step']}] 📂 list_files: {pattern}")
        return state

    state["done"] = True
    state["final_message"] = f"알 수 없는 action: {name}"
    return state


# ── 노드 2: 실행 ─────────────────────────────────────────────────────────────

def execute(state: AgentState) -> AgentState:
    if state["done"]:
        return state

    action = state.get("last_action", "")
    body = state.get("last_code", "")
    if not body:
        return state

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    if action == "code":
        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exec(body, state["locals_dict"], state["locals_dict"])
        except Exception:
            stderr_buf.write(traceback.format_exc())

    elif action == "bash":
        import subprocess
        try:
            result = subprocess.run(
                body, shell=True, capture_output=True, text=True,
                timeout=120, encoding="utf-8", errors="replace",
            )
            stdout_buf.write(result.stdout or "")
            if result.stderr:
                stderr_buf.write(result.stderr)
            if result.returncode != 0:
                stderr_buf.write(f"\n[exit code: {result.returncode}]")
        except subprocess.TimeoutExpired:
            stderr_buf.write("Error: Command timed out (120s)")
        except Exception as e:
            stderr_buf.write(f"Error: {e}")

    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()

    if len(stdout) > 2000:
        stdout = stdout[:2000] + "\n...(잘림)"
    if len(stderr) > 1000:
        stderr = stderr[:1000] + "\n...(잘림)"

    state["last_stdout"] = stdout
    state["last_stderr"] = stderr

    if state["history"]:
        state["history"][-1]["stdout"] = stdout
        state["history"][-1]["stderr"] = stderr

    if stdout:
        print(f"[STEP {state['step']}] 📤 stdout:\n{stdout[:500]}")
    if stderr:
        print(f"[STEP {state['step']}] ❌ stderr:\n{stderr[:500]}")

    state["step"] += 1
    return state


# ── 라우팅 ───────────────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> Literal["continue", "end"]:
    if state["done"]:
        return "end"
    if state["step"] > MAX_STEPS:
        state["final_message"] = f"⚠️ 최대 스텝({MAX_STEPS}) 도달"
        return "end"
    return "continue"


# ── 그래프 ───────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("execute", execute)
    g.set_entry_point("plan")
    g.add_edge("plan", "execute")
    g.add_conditional_edges("execute", should_continue, {"continue": "plan", "end": END})
    return g.compile()


graph = build_graph()


# ── 진입점 ───────────────────────────────────────────────────────────────────

async def run_task(task: str) -> str:
    state: AgentState = {
        "task": task,
        "history": [],
        "locals_dict": {"__name__": "__agent__"},
        "step": 1,
        "last_action": "",
        "last_code": "",
        "last_stdout": "",
        "last_stderr": "",
        "done": False,
        "final_message": "",
    }
    result = await graph.ainvoke(state, config={"recursion_limit": MAX_STEPS * 4 + 10})
    return result["final_message"] or "작업 완료 (메시지 없음)"


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Gemma Windows Agent")
    parser.add_argument("--task", "-t", type=str, default=None, help="실행할 작업")
    args = parser.parse_args()

    print(f"=== Gemma Windows Agent ({MODEL_NAME}) ===")
    print(f"서버: {OLLAMA_BASE_URL}")
    print(f"최대 스텝: {MAX_STEPS}")
    print("⚠️  LLM이 작성한 코드/명령을 직접 실행합니다.\n")

    if args.task:
        print(f"[task] {args.task}\n")
        try:
            result = await run_task(args.task)
            print(f"\n✅ [최종 결과]\n{result}")
        except Exception as e:
            print(f"\n❌ [오류] {e}")
        return

    # 대화형
    while True:
        try:
            task = input("\n작업 입력 (q=종료)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not task or task.lower() == "q":
            break

        #confirm = input(f"실행? '{task[:60]}' (y/N): ").strip().lower()
        #if confirm != "y":
        #    print("취소됨")
        #    continue

        #print()
        try:
            result = await run_task(task)
            print(f"\n✅ [최종 결과]\n{result}")
        except Exception as e:
            print(f"\n❌ [오류] {e}")


if __name__ == "__main__":
    asyncio.run(main())
