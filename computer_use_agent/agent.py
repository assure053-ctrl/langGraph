"""
LangGraph + Claude Computer Use Agent
듀얼 모니터 지원 / 실시간 토큰 사용량 출력

설치:
    pip install -r requirements.txt

실행:
    python agent.py
"""

import anthropic
import base64
import io
import time
from typing import TypedDict, Literal

import pyautogui
import pyperclip
from dotenv import load_dotenv
from PIL import ImageGrab
from langgraph.graph import StateGraph, END

# .env 파일에서 API 키 자동 로드
load_dotenv()

# --- 모니터 설정 ---------------------------------------------------------------
#
# 아래 명령으로 모니터 배치를 확인하세요:
#   python -c "import screeninfo; [print(m) for m in screeninfo.get_monitors()]"
#
# 출력 예시:
#   Monitor(x=0,    y=0, width=1920, height=1080)  <- 모니터 1 (왼쪽)
#   Monitor(x=1920, y=0, width=1920, height=1080)  <- 모니터 2 (오른쪽)
#
# MONITOR_BBOX = (left, top, right, bottom)
# 모니터 1: (0,    0, 1920, 1080)
# 모니터 2: (1920, 0, 3840, 1080)

MONITOR_BBOX = (0, 0, 1920, 1080)   # <- 브라우저가 있는 모니터로 변경

SCREEN_WIDTH  = MONITOR_BBOX[2] - MONITOR_BBOX[0]
SCREEN_HEIGHT = MONITOR_BBOX[3] - MONITOR_BBOX[1]
MAX_ITERATIONS = 20

# --- 클라이언트 초기화 ----------------------------------------------------------
client = anthropic.Anthropic()  # ANTHROPIC_API_KEY 환경변수 또는 .env 자동 참조

COMPUTER_TOOLS = [
    {
        "type": "computer_20250124",
        "name": "computer",
        "display_width_px": SCREEN_WIDTH,
        "display_height_px": SCREEN_HEIGHT,
        "display_number": 1,
    }
]

SYSTEM_PROMPT = (
    "당신은 컴퓨터를 직접 제어하는 AI 에이전트입니다. "
    "computer 도구를 사용하여 마우스 클릭, 키보드 입력, 스크롤 등의 실제 작업을 수행합니다. "
    "각 액션 후 화면 상태를 확인하여 작업이 올바르게 진행되는지 검증하세요. "
    "작업이 완료되면 완료 사실을 명확히 알려주세요."
)


# --- 상태 정의 -----------------------------------------------------------------

class AgentState(TypedDict):
    messages: list
    task: str
    pending_tools: list
    stop_reason: str
    iterations: int
    total_usage: dict   # 누적 토큰 사용량


# --- 유틸리티 ------------------------------------------------------------------

def capture_screenshot() -> str:
    """지정된 모니터 영역만 캡처하여 base64 PNG 문자열로 반환"""
    # all_screens=True: 듀얼 모니터에서 보조 모니터도 올바르게 캡처
    screenshot = ImageGrab.grab(bbox=MONITOR_BBOX, all_screens=True)
    buf = io.BytesIO()
    screenshot.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def type_text(text: str):
    """한국어 등 비ASCII 문자를 포함한 텍스트 입력 (클립보드 경유)"""
    pyperclip.copy(text)
    pyautogui.hotkey("ctrl", "v")


def print_token_usage(usage, step: int, cumulative: dict):
    """스텝별 토큰 사용량 출력 및 누적 합산"""
    input_tok   = usage.input_tokens
    output_tok  = usage.output_tokens
    cache_read  = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0

    # claude-opus-4-7 기준: 입력 $5/1M, 출력 $25/1M
    step_cost = (input_tok / 1_000_000) * 5.0 + (output_tok / 1_000_000) * 25.0

    print(
        f"  [토큰 스텝{step:02d}]"
        f"  입력: {input_tok:,}"
        f"  출력: {output_tok:,}"
        f"  캐시읽기: {cache_read:,}"
        f"  캐시쓰기: {cache_write:,}"
        f"  비용: ${step_cost:.4f}"
    )

    cumulative["input_tokens"]                += input_tok
    cumulative["output_tokens"]               += output_tok
    cumulative["cache_read_input_tokens"]     += cache_read
    cumulative["cache_creation_input_tokens"] += cache_write
    cumulative["total_cost_usd"]              += step_cost


def print_cumulative_usage(cumulative: dict):
    """최종 누적 사용량 출력"""
    krw = cumulative["total_cost_usd"] * 1380
    print("\n" + "=" * 55)
    print("[누적 토큰 사용량]")
    print(f"  총 입력 토큰 : {cumulative['input_tokens']:,}")
    print(f"  총 출력 토큰 : {cumulative['output_tokens']:,}")
    print(f"  캐시 읽기    : {cumulative['cache_read_input_tokens']:,}")
    print(f"  캐시 쓰기    : {cumulative['cache_creation_input_tokens']:,}")
    print(f"  예상 비용    : ${cumulative['total_cost_usd']:.4f}  (약 {krw:.0f}원)")
    print("=" * 55)


def execute_action(action: dict) -> str:
    """Claude가 요청한 액션 실행 후 스크린샷 반환"""
    action_type = action.get("action", "")
    # 듀얼 모니터: Claude 좌표(모니터 내부 기준)에 MONITOR_BBOX offset 추가
    ox, oy = MONITOR_BBOX[0], MONITOR_BBOX[1]

    try:
        if action_type == "screenshot":
            pass

        elif action_type == "mouse_move":
            x, y = action["coordinate"]
            pyautogui.moveTo(x + ox, y + oy, duration=0.2)
            print(f"    -> 마우스 이동: ({x}, {y})")

        elif action_type == "left_click":
            x, y = action["coordinate"]
            pyautogui.click(x + ox, y + oy)
            print(f"    -> 좌클릭: ({x}, {y})")

        elif action_type == "right_click":
            x, y = action["coordinate"]
            pyautogui.rightClick(x + ox, y + oy)
            print(f"    -> 우클릭: ({x}, {y})")

        elif action_type == "double_click":
            x, y = action["coordinate"]
            pyautogui.doubleClick(x + ox, y + oy)
            print(f"    -> 더블클릭: ({x}, {y})")

        elif action_type == "left_click_drag":
            sx, sy = action["start_coordinate"]
            ex, ey = action["coordinate"]
            pyautogui.mouseDown(sx + ox, sy + oy)
            pyautogui.moveTo(ex + ox, ey + oy, duration=0.4)
            pyautogui.mouseUp()
            print(f"    -> 드래그: ({sx},{sy}) -> ({ex},{ey})")

        elif action_type == "type":
            type_text(action["text"])
            print(f"    -> 텍스트 입력: '{action['text']}'")

        elif action_type == "key":
            keys = action["text"].split("+")
            pyautogui.hotkey(*keys) if len(keys) > 1 else pyautogui.press(keys[0])
            print(f"    -> 키 입력: '{action['text']}'")

        elif action_type == "scroll":
            x, y = action["coordinate"]
            direction = action.get("direction", "down")
            amount = action.get("amount", 3)
            delta = amount if direction == "up" else -amount
            pyautogui.scroll(delta, x=x + ox, y=y + oy)
            print(f"    -> 스크롤 {direction}: ({x}, {y})")

        elif action_type == "cursor_position":
            cx, cy = pyautogui.position()
            print(f"    -> 현재 커서: ({cx}, {cy})")

        else:
            print(f"    -> 알 수 없는 액션: {action_type}")

    except Exception as e:
        print(f"    -> 오류 [{action_type}]: {e}")

    if action_type != "screenshot":
        time.sleep(0.5)

    return capture_screenshot()


# --- 노드 함수 -----------------------------------------------------------------

def call_claude(state: AgentState) -> AgentState:
    """Claude API 호출 (Computer Use + 토큰 실시간 출력)"""

    if not state["messages"]:
        screenshot_b64 = capture_screenshot()
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": screenshot_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": f"현재 화면입니다. 다음 작업을 수행해주세요:\n\n{state['task']}",
                    },
                ],
            }
        ]
    else:
        messages = state["messages"]

    step = state["iterations"] + 1
    print(f"\n[스텝 {step}/{MAX_ITERATIONS}] Claude 호출 중...")

    response = client.beta.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=COMPUTER_TOOLS,
        messages=messages,
        betas=["computer-use-2025-01-24"],
    )

    # dict() 복사로 원본 state 불변성 유지
    cumulative = dict(state["total_usage"])
    print_token_usage(response.usage, step, cumulative)

    # 응답 파싱
    assistant_content = []
    pending_tools = []

    for block in response.content:
        assistant_content.append(block.model_dump())

        if block.type == "text" and block.text:
            print(f"  Claude: {block.text}")
        elif block.type == "tool_use":
            coord = block.input.get("coordinate", block.input.get("text", ""))
            print(f"  [액션 요청] {block.input.get('action')}  {coord}")
            pending_tools.append({"id": block.id, "name": block.name, "input": block.input})

    return {
        **state,
        "messages": messages + [{"role": "assistant", "content": assistant_content}],
        "pending_tools": pending_tools,
        "stop_reason": response.stop_reason,
        "iterations": step,
        "total_usage": cumulative,
    }


def run_actions(state: AgentState) -> AgentState:
    """Claude가 요청한 모든 액션 실행 후 스크린샷을 메시지에 추가"""
    tool_results = []

    for tool in state["pending_tools"]:
        screenshot_b64 = execute_action(tool["input"])
        tool_results.append({
            "type": "tool_result",
            "tool_use_id": tool["id"],
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": screenshot_b64,
                    },
                }
            ],
        })

    return {
        **state,
        "messages": state["messages"] + [{"role": "user", "content": tool_results}],
        "pending_tools": [],
    }


# --- 라우팅 --------------------------------------------------------------------

def router(state: AgentState) -> Literal["run_actions", "__end__"]:
    if state["iterations"] >= MAX_ITERATIONS:
        print(f"\n최대 반복 수({MAX_ITERATIONS}) 도달 — 종료합니다.")
        return END
    if state["pending_tools"]:
        return "run_actions"
    return END


# --- 그래프 구성 ---------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("call_claude", call_claude)
    graph.add_node("run_actions", run_actions)
    graph.set_entry_point("call_claude")
    graph.add_conditional_edges(
        "call_claude",
        router,
        {"run_actions": "run_actions", END: END},
    )
    graph.add_edge("run_actions", "call_claude")
    return graph.compile()


# --- 실행 진입점 ---------------------------------------------------------------

def run(task: str) -> AgentState:
    print("=" * 55)
    print(f"작업: {task}")
    print(f"모니터 영역: {MONITOR_BBOX}  ({SCREEN_WIDTH}x{SCREEN_HEIGHT})")
    print("=" * 55)

    app = build_graph()

    initial_state: AgentState = {
        "messages": [],
        "task": task,
        "pending_tools": [],
        "stop_reason": "",
        "iterations": 0,
        "total_usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "total_cost_usd": 0.0,
        },
    }

    final_state = app.invoke(
        initial_state,
        config={"recursion_limit": MAX_ITERATIONS * 3},
    )

    print_cumulative_usage(final_state["total_usage"])
    print(f"완료! (총 {final_state['iterations']} 스텝)\n")
    return final_state


# --- CLI ----------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # 커맨드라인 인수로 전달: python agent.py "작업 내용"
        task = " ".join(sys.argv[1:])
        run(task)
    else:
        # 인수 없으면 대화형 루프
        print("Claude Computer Use Agent")
        print("종료하려면 'exit' 또는 빈 줄 입력\n")
        while True:
            try:
                task = input("작업 입력> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not task or task.lower() == "exit":
                print("Bye!")
                break
            run(task)
