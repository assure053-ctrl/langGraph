"""
LangGraph 기반 Computer-Use 에이전트
- Gemini 2.5 Flash로 스크린샷 분석 → JSON 액션 결정
- pyautogui로 실제 마우스/키보드 조작
- LangGraph로 루프 제어 (screenshot → decide → execute → check)
"""
import asyncio
import base64
import io
import json
import os
import re
import time
from typing import Annotated, Literal
from typing_extensions import TypedDict

import mss
import pyautogui
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, END

load_dotenv()

# 안전 가드 — 모서리 5px 마진 (LLM이 0,0 근처 좌표 반환해도 죽지 않게)
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.3
SAFE_MARGIN = 10  # 화면 가장자리 최소 마진 (픽셀)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(".env에 GEMINI_API_KEY를 설정하세요.")

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-2.5-flash"
MAX_STEPS = 20


# ── State 정의 ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    task: str                       # 사용자 요청
    screenshot: bytes | None        # 현재 스크린샷 (JPEG bytes)
    screen_size: tuple[int, int]    # (width, height)
    history: list[dict]             # 이전 액션 로그
    next_action: dict | None        # LLM이 결정한 다음 액션
    step: int                       # 현재 스텝 번호
    done: bool                      # 작업 완료 여부
    final_message: str              # 최종 결과 메시지


# ── 노드 1: 스크린샷 캡처 ────────────────────────────────────────────────────

def capture_screenshot(state: AgentState) -> AgentState:
    """현재 화면을 캡처해서 JPEG로 저장"""
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # 주 모니터
        img = sct.grab(monitor)
        pil_img = Image.frombytes("RGB", img.size, img.bgra, "raw", "BGRX")

        # 토큰 절약을 위해 1280px 너비로 리사이즈
        if pil_img.width > 1280:
            ratio = 1280 / pil_img.width
            pil_img = pil_img.resize(
                (1280, int(pil_img.height * ratio)),
                Image.LANCZOS
            )

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=80)
        screenshot_bytes = buf.getvalue()

    state["screenshot"] = screenshot_bytes
    state["screen_size"] = (pil_img.width, pil_img.height)
    print(f"[STEP {state['step']}] 📸 스크린샷 캡처: {pil_img.width}x{pil_img.height}")
    return state


# ── 노드 2: 다음 액션 결정 (Gemini) ──────────────────────────────────────────

PLANNER_PROMPT_TEMPLATE = """당신은 사용자 컴퓨터 화면을 제어하는 자동화 에이전트입니다.

## 사용 가능한 액션 (JSON으로만 응답하세요)

{{"action": "click", "x": 좌표X, "y": 좌표Y, "reason": "왜 이걸 클릭하는지"}}
{{"action": "double_click", "x": 좌표X, "y": 좌표Y, "reason": "..."}}
{{"action": "right_click", "x": 좌표X, "y": 좌표Y, "reason": "..."}}
{{"action": "type", "text": "입력할 텍스트", "reason": "..."}}
{{"action": "key", "key": "enter|tab|escape|win|ctrl+c 등", "reason": "..."}}
{{"action": "scroll", "direction": "up|down", "amount": 3, "reason": "..."}}
{{"action": "wait", "seconds": 2, "reason": "로딩 대기 등"}}
{{"action": "done", "message": "작업 완료. 최종 결과 설명", "reason": "..."}}

## 좌표 시스템
- 좌표는 **스크린샷 이미지의 픽셀 좌표** (좌상단 0,0)
- 이미지는 {width}x{height} 크기입니다
- 실제 화면 크기로 자동 변환됩니다

## 규칙
1. 반드시 단일 JSON 객체로만 응답
2. 마크다운, 설명, 다른 텍스트 금지 (오직 JSON만)
3. 작업 완료 시 반드시 "done" 액션 반환
4. 클릭 좌표는 버튼/링크의 **중심점**을 정확히 지정
5. 한국어 입력 필요 시 그냥 "type" 으로 한국어 텍스트 전송

## 현재 작업
{task}

## 이전 액션 로그 (최근 5개)
{history}

## 현재 스크린샷
이미지를 분석하고, 작업 완료를 위한 **다음 단일 액션**을 JSON으로 응답하세요.
"""


def decide_action(state: AgentState) -> AgentState:
    """Gemini가 스크린샷을 보고 다음 액션을 결정"""
    history_str = json.dumps(state["history"][-5:], ensure_ascii=False, indent=2) if state["history"] else "(없음)"
    prompt = PLANNER_PROMPT_TEMPLATE.format(
        width=state["screen_size"][0],
        height=state["screen_size"][1],
        task=state["task"],
        history=history_str,
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_text(text=prompt),
            types.Part.from_bytes(data=state["screenshot"], mime_type="image/jpeg"),
        ],
        config=types.GenerateContentConfig(temperature=0.2),
    )

    raw = response.text.strip()

    # JSON 추출
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        print(f"[STEP {state['step']}] ⚠️ JSON 파싱 실패: {raw[:200]}")
        state["next_action"] = {"action": "done", "message": f"파싱 실패: {raw[:200]}"}
        return state

    try:
        action = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        print(f"[STEP {state['step']}] ⚠️ JSON 디코드 실패: {e}")
        state["next_action"] = {"action": "done", "message": f"JSON 오류: {e}"}
        return state

    print(f"[STEP {state['step']}] 🧠 액션: {action.get('action')} | {action.get('reason', '')[:80]}")
    state["next_action"] = action
    return state


# ── 노드 3: 액션 실행 (pyautogui) ────────────────────────────────────────────

def _scale_coords(state: AgentState, x: int, y: int) -> tuple[int, int]:
    """스크린샷 좌표 → 실제 화면 좌표 변환 + 모서리 마진 강제"""
    real_w, real_h = pyautogui.size()
    img_w, img_h = state["screen_size"]
    rx = int(x * real_w / img_w)
    ry = int(y * real_h / img_h)
    # 4모서리 SAFE_MARGIN 픽셀 안으로 강제 이동 (FAILSAFE 회피)
    rx = max(SAFE_MARGIN, min(real_w - SAFE_MARGIN, rx))
    ry = max(SAFE_MARGIN, min(real_h - SAFE_MARGIN, ry))
    return rx, ry


def _safe_move_and_click(x: int, y: int, click_fn):
    """마우스를 천천히 이동시켜 FAILSAFE 회피"""
    pyautogui.moveTo(x, y, duration=0.3)
    click_fn(x, y)


def execute_action(state: AgentState) -> AgentState:
    """pyautogui로 실제 액션 수행"""
    action = state["next_action"]
    if not action:
        return state

    name = action.get("action")
    log_entry = {"step": state["step"], "action": name}

    try:
        if name == "click":
            x, y = _scale_coords(state, action["x"], action["y"])
            _safe_move_and_click(x, y, lambda px, py: pyautogui.click(px, py))
            log_entry.update({"x": x, "y": y})

        elif name == "double_click":
            x, y = _scale_coords(state, action["x"], action["y"])
            _safe_move_and_click(x, y, lambda px, py: pyautogui.doubleClick(px, py))
            log_entry.update({"x": x, "y": y})

        elif name == "right_click":
            x, y = _scale_coords(state, action["x"], action["y"])
            _safe_move_and_click(x, y, lambda px, py: pyautogui.rightClick(px, py))
            log_entry.update({"x": x, "y": y})

        elif name == "type":
            text = action.get("text", "")
            # 한글 입력은 clipboard 우회
            if any(ord(c) > 127 for c in text):
                import pyperclip
                pyperclip.copy(text)
                pyautogui.hotkey("ctrl", "v")
            else:
                pyautogui.typewrite(text, interval=0.03)
            log_entry["text"] = text

        elif name == "key":
            key = action.get("key", "")
            if "+" in key:
                pyautogui.hotkey(*[k.strip() for k in key.split("+")])
            else:
                pyautogui.press(key)
            log_entry["key"] = key

        elif name == "scroll":
            amount = action.get("amount", 3) * 120
            if action.get("direction") == "up":
                pyautogui.scroll(amount)
            else:
                pyautogui.scroll(-amount)
            log_entry["scroll"] = action.get("direction")

        elif name == "wait":
            time.sleep(action.get("seconds", 1))
            log_entry["wait"] = action.get("seconds")

        elif name == "done":
            state["done"] = True
            state["final_message"] = action.get("message", "작업 완료")
            log_entry["message"] = state["final_message"]

        else:
            print(f"[STEP {state['step']}] ⚠️ 알 수 없는 액션: {name}")
            log_entry["error"] = f"unknown action: {name}"

    except Exception as e:
        print(f"[STEP {state['step']}] ❌ 실행 오류: {e}")
        log_entry["error"] = str(e)

    state["history"].append(log_entry)
    state["step"] += 1

    # 액션 후 잠시 대기 (UI 반응 시간)
    time.sleep(0.5)
    return state


# ── 조건부 엣지 ──────────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> Literal["continue", "end"]:
    if state["done"]:
        return "end"
    if state["step"] >= MAX_STEPS:
        state["final_message"] = f"⚠️ 최대 스텝({MAX_STEPS}) 도달"
        return "end"
    return "continue"


# ── 그래프 빌드 ──────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("screenshot", capture_screenshot)
    graph.add_node("decide", decide_action)
    graph.add_node("execute", execute_action)

    graph.set_entry_point("screenshot")
    graph.add_edge("screenshot", "decide")
    graph.add_edge("decide", "execute")
    graph.add_conditional_edges(
        "execute",
        should_continue,
        {"continue": "screenshot", "end": END},
    )

    return graph.compile()


agent_graph = build_graph()


# ── 진입점 ──────────────────────────────────────────────────────────────────

def run_computer_use(task: str) -> str:
    """동기 진입점"""
    initial: AgentState = {
        "task": task,
        "screenshot": None,
        "screen_size": (0, 0),
        "history": [],
        "next_action": None,
        "step": 1,
        "done": False,
        "final_message": "",
    }
    result = agent_graph.invoke(initial, config={"recursion_limit": MAX_STEPS * 3 + 10})
    return result["final_message"] or "작업 완료 (메시지 없음)"


async def run_computer_use_async(task: str) -> str:
    """비동기 래퍼"""
    return await asyncio.to_thread(run_computer_use, task)


# ── CLI 실행 ─────────────────────────────────────────────────────────────────

def main():
    print("=== LangGraph Computer-Use Agent (Gemini 2.5 Flash + pyautogui) ===")
    print(f"⚠️  실행 중 마우스가 자동으로 움직입니다. 중단: 마우스를 화면 좌상단(0,0)으로 이동")
    print(f"⚠️  최대 {MAX_STEPS}스텝 후 자동 종료\n")

    while True:
        try:
            task = input("작업 입력 (종료: q): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not task or task.lower() == "q":
            break

        confirm = input(f"실행하시겠습니까? '{task}' (y/N): ").strip().lower()
        if confirm != "y":
            print("취소됨\n")
            continue

        print("\n3초 후 시작합니다... (다른 창으로 이동하세요)")
        time.sleep(3)

        try:
            result = run_computer_use(task)
            print(f"\n✅ [결과]\n{result}\n")
        except pyautogui.FailSafeException:
            print("\n🛑 FAILSAFE 발동 (마우스가 좌상단으로 이동됨)\n")
        except Exception as e:
            print(f"\n❌ [오류] {e}\n")


if __name__ == "__main__":
    import sys as _sys
    # --task 인수로 비대화형 실행 지원
    if len(_sys.argv) > 1 and _sys.argv[1] == "--task":
        _task = " ".join(_sys.argv[2:]).strip()
        if _task:
            print(f"[task] {_task}")
            print("3초 후 시작합니다...")
            time.sleep(3)
            try:
                print(run_computer_use(_task))
            except pyautogui.FailSafeException:
                print("🛑 FAILSAFE 발동 (마우스가 좌상단으로 이동됨)")
            except Exception as e:
                print(f"❌ 오류: {e}")
        else:
            print("사용법: python computer_use_graph.py --task '작업 내용'")
    else:
        main()
