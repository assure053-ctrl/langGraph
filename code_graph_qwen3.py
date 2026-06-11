"""
LangGraph 기반 Python 코드 생성·실행 에이전트 (Qwen3-Coder 480B Cloud)
- Qwen3-Coder:480b-cloud 모델로 Python 코드를 생성하고 로컬에서 실행
- 변수 상태 유지 (continuation): 여러 스텝에서 변수 공유
- <think> 태그 자동 제거 후 JSON 파싱
- .env의 OLLAMA_BASE_URL 사용 (기본: http://localhost:11434)

⚠️  보안 경고: LLM이 작성한 임의 Python 코드를 그대로 실행합니다.
    파일 삭제, 시스템 변경 등이 가능하므로 신뢰 가능한 환경에서만 사용하세요.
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
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME = os.getenv("QWEN3_MODEL", "qwen3-coder:480b-cloud")
MAX_STEPS = 15

llm = ChatOllama(
    model=MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
    num_ctx=16384,
    num_predict=2048,
)


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    task: str
    history: list[dict]       # {step, code, stdout, stderr, thought}
    locals_dict: dict         # 코드 실행 변수 유지 (continuation)
    step: int
    last_code: str
    last_stdout: str
    last_stderr: str
    done: bool
    final_message: str


# ── 시스템 프롬프트 ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """/no_think
당신은 Python 코드 자동화 에이전트입니다.
사용자의 작업을 분석하여 Python 코드를 단계별로 작성·실행합니다.

## 환경
- OS: Windows 10
- Python 가상환경 (C:\\Users\\lkh\\langgraph-agent\\venv)
- 작업 디렉토리: C:\\Users\\lkh\\langgraph-agent
- 변수는 스텝 간에 유지됩니다

## 응답 형식 (반드시 JSON 한 줄만, 마크다운 금지)
코드 실행: {"thought":"간단한 사고","action":"code","code":"실행할 파이썬 코드"}
작업 완료: {"thought":"완료","action":"done","message":"최종 결과 요약"}

## 규칙
1. 응답은 반드시 JSON 단일 객체. 백틱이나 마크다운 절대 금지.
2. thought 필드는 50자 이내로 짧게 작성.
3. 한 번에 한 단계씩 코드 작성. 너무 긴 코드 금지.
4. print()로 결과 출력하면 다음 스텝에서 확인 가능.
5. 오류 발생 시 원인 분석 후 수정 코드 작성.
6. 작업 완료 시 반드시 "done" action 반환.
7. 파일 삭제 등 위험한 작업은 사용자가 명시한 경우만.
"""

PLANNER_PROMPT_TEMPLATE = """## 현재 작업
{task}

## 이전 실행 기록 (최근 3개 스텝)
{history}

## 직전 실행 stdout
{last_stdout}

## 직전 실행 stderr
{last_stderr}

다음 액션을 JSON으로 응답하세요."""


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def _strip_thinking(raw: str) -> str:
    """Qwen3 <think>...</think> 블록 제거"""
    return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()


def _parse_json(raw: str) -> dict | None:
    """LLM 응답에서 JSON 추출. 잘린 JSON도 복구 시도."""
    text = _strip_thinking(raw).strip()

    # 1) 직접 파싱
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2) 첫 번째 { ... } 블록 추출
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # 3) 잘린 JSON 복구: action 필드만 추출
    action_match = re.search(r'"action"\s*:\s*"(\w+)"', text)
    code_match = re.search(r'"code"\s*:\s*"(.*?)(?:"\s*[,}]|$)', text, re.DOTALL)
    message_match = re.search(r'"message"\s*:\s*"(.*?)(?:"\s*[,}]|$)', text, re.DOTALL)
    if action_match:
        action = action_match.group(1)
        result: dict = {"action": action, "thought": "(복구됨)"}
        if action == "code" and code_match:
            result["code"] = code_match.group(1).replace('\\"', '"').replace("\\n", "\n")
        elif action == "done":
            result["message"] = message_match.group(1) if message_match else "작업 완료"
        return result

    return None


def _format_history(history: list[dict]) -> str:
    if not history:
        return "(없음)"
    lines = []
    for h in history[-3:]:
        code = (h.get("code") or "")[:200]
        out = (h.get("stdout") or "")[:200]
        err = (h.get("stderr") or "")[:200]
        lines.append(f"[스텝 {h['step']}] {h.get('thought', '')[:60]}")
        if code:
            lines.append(f"  code: {code}")
        if out:
            lines.append(f"  stdout: {out}")
        if err:
            lines.append(f"  stderr: {err}")
    return "\n".join(lines)


# ── 노드 1: LLM 계획 ──────────────────────────────────────────────────────────

async def plan(state: AgentState) -> AgentState:
    user_prompt = PLANNER_PROMPT_TEMPLATE.format(
        task=state["task"],
        history=_format_history(state["history"]),
        last_stdout=(state.get("last_stdout") or "(없음)")[:2000],
        last_stderr=(state.get("last_stderr") or "(없음)")[:800],
    )

    try:
        response = await llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])
        raw = response.content.strip()
    except Exception as e:
        print(f"[STEP {state['step']}] ⚠️ LLM 호출 실패: {e}")
        state["done"] = True
        state["final_message"] = f"LLM 오류: {e}"
        return state

    action = _parse_json(raw)
    if action is None:
        print(f"[STEP {state['step']}] ⚠️ JSON 파싱 실패:\n{raw[:400]}")
        state["done"] = True
        state["final_message"] = f"JSON 파싱 실패: {raw[:300]}"
        return state

    name = action.get("action")
    thought = (action.get("thought") or "")[:120]
    print(f"[STEP {state['step']}] 🧠 {name} | {thought}")

    if name == "done":
        state["done"] = True
        state["final_message"] = action.get("message", "작업 완료")
        state["history"].append({
            "step": state["step"],
            "thought": thought,
            "code": "",
            "stdout": "",
            "stderr": "",
        })
        return state

    if name == "code":
        code = (action.get("code") or "").strip()
        if not code:
            print(f"[STEP {state['step']}] ⚠️ 코드 비어있음")
            state["done"] = True
            state["final_message"] = "코드 누락"
            return state

        state["last_code"] = code
        state["history"].append({
            "step": state["step"],
            "thought": thought,
            "code": code,
            "stdout": "",
            "stderr": "",
        })
        preview = code if len(code) < 300 else code[:300] + "..."
        print(f"[STEP {state['step']}] 📝 코드:\n{preview}")
        return state

    # 알 수 없는 action
    print(f"[STEP {state['step']}] ⚠️ 알 수 없는 action: {name}")
    state["done"] = True
    state["final_message"] = f"알 수 없는 action: {name}"
    return state


# ── 노드 2: 코드 실행 ─────────────────────────────────────────────────────────

def execute_code(state: AgentState) -> AgentState:
    """LLM이 생성한 코드를 실행하고 stdout/stderr 캡처"""
    if state["done"]:
        return state

    code = state.get("last_code", "")
    if not code:
        return state

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, state["locals_dict"], state["locals_dict"])
    except Exception:
        stderr_buf.write(traceback.format_exc())

    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()

    if len(stdout) > 3000:
        stdout = stdout[:3000] + "\n...(잘림)"
    if len(stderr) > 1500:
        stderr = stderr[:1500] + "\n...(잘림)"

    state["last_stdout"] = stdout
    state["last_stderr"] = stderr

    if state["history"]:
        state["history"][-1]["stdout"] = stdout
        state["history"][-1]["stderr"] = stderr

    if stdout:
        print(f"[STEP {state['step']}] 📤 stdout:\n{stdout[:600]}")
    if stderr:
        print(f"[STEP {state['step']}] ❌ stderr:\n{stderr[:600]}")

    state["step"] += 1
    return state


# ── 조건부 엣지 ────────────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> Literal["continue", "end"]:
    if state["done"]:
        return "end"
    if state["step"] > MAX_STEPS:
        state["final_message"] = f"⚠️ 최대 스텝({MAX_STEPS}) 초과"
        return "end"
    return "continue"


# ── 그래프 빌드 ────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("execute", execute_code)

    g.set_entry_point("plan")
    g.add_edge("plan", "execute")
    g.add_conditional_edges(
        "execute",
        should_continue,
        {"continue": "plan", "end": END},
    )
    return g.compile()


graph = build_graph()


# ── 공개 API ──────────────────────────────────────────────────────────────────

async def run_task(task: str) -> str:
    """비동기 실행. 외부에서 await run_task(...) 형태로 호출."""
    state: AgentState = {
        "task": task,
        "history": [],
        "locals_dict": {"__name__": "__qwen3_interpreter__"},
        "step": 1,
        "last_code": "",
        "last_stdout": "",
        "last_stderr": "",
        "done": False,
        "final_message": "",
    }
    result = await graph.ainvoke(
        state,
        config={"recursion_limit": MAX_STEPS * 4 + 10},
    )
    return result["final_message"] or "작업 완료 (메시지 없음)"


def run_task_sync(task: str) -> str:
    """동기 래퍼. 다른 모듈에서 import 후 간단하게 호출."""
    return asyncio.run(run_task(task))


# ── CLI ────────────────────────────────────────────────────────────────────────

async def _main():
    import argparse

    parser = argparse.ArgumentParser(
        description=f"LangGraph Code Agent ({MODEL_NAME})"
    )
    parser.add_argument("--task", "-t", type=str, default=None,
                        help="실행할 작업 (지정 시 비대화형 단일 실행)")
    args = parser.parse_args()

    if args.task:
        print(f"[task] {args.task}")
        try:
            result = await run_task(args.task)
            print(f"\n✅ [최종 결과]\n{result}")
        except Exception as e:
            print(f"\n❌ [오류] {e}")
        return

    print(f"=== Qwen3-Coder Code Agent ({MODEL_NAME}) ===")
    print(f"서버: {OLLAMA_BASE_URL}")
    print(f"최대 스텝: {MAX_STEPS}")
    print("⚠️  LLM이 작성한 코드를 직접 실행합니다.")
    print("종료: Ctrl+C 또는 'q'\n")

    while True:
        try:
            task = input("작업 입력: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료")
            break
        if not task or task.lower() == "q":
            break

        confirm = input(f"실행? '{task}' (y/N): ").strip().lower()
        if confirm != "y":
            print("취소됨\n")
            continue

        print("\n실행 중...\n")
        try:
            result = await run_task(task)
            print(f"\n✅ [최종 결과]\n{result}\n")
        except Exception as e:
            print(f"\n❌ [오류] {e}\n")


if __name__ == "__main__":
    asyncio.run(_main())
