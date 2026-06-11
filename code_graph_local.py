"""
LangGraph 기반 코드 실행 에이전트 (OpenInterpreter 스타일)
- LLM이 작업을 보고 Python 코드를 작성 → 실행 → 결과 확인 → 다음 액션
- 변수 상태 유지 (continuation): 여러 스텝에서 변수 공유
- 메인 에이전트와 동일한 LLM_BASE_URL / MODEL_NAME 사용 (.env)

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
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o")
MAX_STEPS = 12

llm = ChatOpenAI(
    base_url=LLM_BASE_URL,
    api_key="dummy",
    model=MODEL_NAME,
    temperature=0,
    timeout=300,
    max_tokens=1024,
)


# ── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    task: str
    history: list[dict]      # {step, code, stdout, stderr, thought}
    locals_dict: dict        # 코드 실행 변수 유지 (continuation)
    step: int
    last_code: str
    last_stdout: str
    last_stderr: str
    done: bool
    final_message: str


# ── 시스템 프롬프트 ──────────────────────────────────────────────────────────

PLANNER_PROMPT_TEMPLATE = """당신은 사용자의 Windows 컴퓨터에서 직접 Python 코드를 작성해 실행하는 자동화 에이전트입니다.

## 환경
- OS: Windows 10
- Python (가상환경)
- 작업 디렉토리: C:\\Users\\lkh\\langgraph-agent
- 변수는 스텝 간에 유지됩니다 (이전 스텝의 변수를 그대로 사용 가능)

## 사용 가능한 라이브러리 (필요시 import)
- os, sys, subprocess, json, glob, re, shutil, datetime
- pyautogui (마우스/키보드 제어)
- mss, PIL (스크린샷)
- requests (HTTP)
- pandas, openpyxl (엑셀)
- pypdf (PDF)
- playwright (브라우저 - sync API 사용)

## 응답 형식 (반드시 JSON 객체 하나만)

{{"thought": "다음 단계에 대한 사고", "action": "code", "code": "실행할 Python 코드"}}
{{"thought": "작업 완료", "action": "done", "message": "사용자에게 보여줄 최종 결과"}}

## 규칙
1. 응답은 단일 JSON. 마크다운 백틱 금지.
2. 한 번에 한 단계씩 (너무 큰 코드 작성 금지).
3. print()로 결과를 출력하면 다음 스텝에서 볼 수 있음.
4. 위험한 작업(파일 삭제 등)은 사용자가 명시한 경우만.
5. GUI 자동화 시 pyautogui.PAUSE = 0.3 권장.
6. 완료되면 반드시 "done" 액션.
7. "thought" 필드는 반드시 50자 이내로 짧게 작성. 설명을 길게 쓰면 JSON이 잘려 파싱 실패함.
8. 엑셀 데이터를 출력할 때는 각 시트당 헤더 + 최대 5행만 출력. 전체 데이터를 print하면 컨텍스트가 꽉 차서 실패함.

## 엑셀 파일 읽기 시 필수 규칙
- 엑셀은 여러 시트가 있음. **반드시 wb.sheetnames 루프로 모든 시트를 읽어야 함.**
- 올바른 코드 패턴:
  from openpyxl import load_workbook
  wb = load_workbook(excel_path, data_only=True)
  for tab in wb.sheetnames:
      ws = wb[tab]
      print(tab, ws.max_row)
      for r in ws.iter_rows(values_only=True):
          print(r)
- pd.read_excel() 사용 금지. openpyxl만 사용할 것.
- 읽은 후 반드시 시트 목록과 행 수를 출력해서 확인할 것.

## 엑셀 파일 생성 시 필수 규칙 ★★★ 매우 중요 ★★★
**절대 금지: 여러 컬럼의 데이터를 하나의 셀에 합쳐서 쓰는 것.**
각 데이터 항목은 반드시 별도 셀(컬럼)에 분리해서 저장해야 함.

### 표준 색상 (반드시 이 색상 사용)
- 섹션 제목행: bg=2E75B6 (파란색), 글씨=흰색, bold
- 컬럼 헤더행: bg=1F3864 (남색), 글씨=흰색, bold
- 홀수 데이터행: bg=DEEAF1 (연한 파란색)
- 짝수 데이터행: bg=FFFFFF (흰색)

### 반드시 따를 코드 패턴
```python
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

COLOR_TITLE  = "2E75B6"   # 섹션 제목
COLOR_HEADER = "1F3864"   # 컬럼 헤더
COLOR_ODD    = "DEEAF1"   # 홀수 데이터행
COLOR_EVEN   = "FFFFFF"   # 짝수 데이터행

def style_title(cell):
    cell.fill = PatternFill("solid", fgColor=COLOR_TITLE)
    cell.font = Font(bold=True, color="FFFFFF", name="맑은 고딕")
    cell.alignment = Alignment(horizontal="left", vertical="center")

def style_header(cell):
    cell.fill = PatternFill("solid", fgColor=COLOR_HEADER)
    cell.font = Font(bold=True, color="FFFFFF", name="맑은 고딕")
    cell.alignment = Alignment(horizontal="center", vertical="center")

def style_data(cell, row_idx):
    bg = COLOR_ODD if row_idx % 2 == 1 else COLOR_EVEN
    cell.fill = PatternFill("solid", fgColor=bg)
    cell.font = Font(name="맑은 고딕", size=10)
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

def set_col_width(ws):
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 50)

wb = Workbook()
ws = wb.active
ws.title = "시트명"

# 1) 섹션 제목 (A1, 병합 가능)
ws.merge_cells("A1:D1")
title_cell = ws["A1"]
title_cell.value = "섹션 제목"
style_title(title_cell)
ws.row_dimensions[1].height = 22

# 2) 컬럼 헤더 (각 컬럼 별도 셀)
headers = ["키워드", "기능", "파일", "비고"]
for col_idx, h in enumerate(headers, 1):
    cell = ws.cell(row=2, column=col_idx, value=h)
    style_header(cell)
ws.row_dimensions[2].height = 18

# 3) 데이터 (각 항목을 반드시 별도 컬럼에)
data_rows = [
    ["키워드1", "기능 설명", "파일명.py", "비고"],
    ["키워드2", "기능 설명", "파일명.py", "비고"],
]
for i, row_data in enumerate(data_rows):
    excel_row = i + 3
    for col_idx, val in enumerate(row_data, 1):
        cell = ws.cell(row=excel_row, column=col_idx, value=val)
        style_data(cell, i)  # i=0부터 → 짝홀 교대

set_col_width(ws)
wb.save("output.xlsx")
print("저장 완료")
```

### 텍스트 파일 → 엑셀 변환 시 파싱 규칙
- `|` 구분자로 된 테이블: `line.split("|")` 후 strip() 해서 각 셀에 분리 저장
- `-` 구분선(---): 데이터 행으로 포함하지 않고 스킵
- `===` 또는 `━━━` 구분: 섹션 제목으로 인식
- 섹션마다 별도 시트 생성 권장

## 엑셀 → PDF 변환 시 필수 규칙
- 엑셀 파일에는 보통 여러 시트가 있음. **반드시 모든 시트를 PDF에 포함**해야 함.
- 권장 방법 (Windows): `win32com.client`로 Excel COM 사용
  ```
  import win32com.client
  excel = win32com.client.Dispatch("Excel.Application")
  excel.Visible = False
  wb = excel.Workbooks.Open(xlsx_path)
  # ⚠️ 핵심: 전체 워크북을 PDF로 (시트 하나만 선택하면 안 됨)
  wb.ExportAsFixedFormat(0, pdf_path)  # 0 = xlTypePDF
  wb.Close(False)
  excel.Quit()
  ```
  `wb.ExportAsFixedFormat(0, pdf_path)`는 워크북 전체 시트를 자동으로 모두 변환함.
  특정 시트만 `Sheets(1).ExportAsFixedFormat(...)`로 호출하면 그 시트만 변환되니 절대 금지.
- 시트별 인쇄 영역이 어긋나면 변환 전 각 시트에 `ws.PageSetup.Zoom = False; ws.PageSetup.FitToPagesWide = 1; ws.PageSetup.FitToPagesTall = False` 로 한 페이지 너비 맞춤 적용.
- 변환 후 `wb.Sheets.Count`와 `len(PdfReader(pdf_path).pages)`를 출력해 시트 수가 모두 반영됐는지 검증.
- win32com이 없으면 `pip install pywin32` 안내. 대체로 LibreOffice의 `soffice --headless --convert-to pdf` 도 모든 시트를 변환함.

## 현재 작업
{task}

## 이전 스텝 기록 (최근 4개)
{history}

## 직전 stdout (마지막 실행 결과)
{last_stdout}

## 직전 stderr (오류가 있다면)
{last_stderr}

다음 단일 액션을 JSON으로 응답하세요.
"""


# ── 노드 1: 코드 계획 ────────────────────────────────────────────────────────

def _format_history(history: list[dict]) -> str:
    if not history:
        return "(없음)"
    lines = []
    for h in history[-3:]:
        code = (h.get("code") or "")[:150]
        out = (h.get("stdout") or "")[:150]
        err = (h.get("stderr") or "")[:150]
        lines.append(f"[스텝 {h['step']}] {h.get('thought', '')[:50]}")
        if code:
            lines.append(f"  code: {code}")
        if out:
            lines.append(f"  stdout: {out}")
        if err:
            lines.append(f"  stderr: {err}")
    return "\n".join(lines)


async def plan(state: AgentState) -> AgentState:
    prompt = PLANNER_PROMPT_TEMPLATE.format(
        task=state["task"],
        history=_format_history(state["history"]),
        last_stdout=(state.get("last_stdout") or "(없음)")[:1500],
        last_stderr=(state.get("last_stderr") or "(없음)")[:800],
    )

    try:
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        raw = response.content.strip()
    except Exception as e:
        print(f"[STEP {state['step']}] ⚠️ LLM 호출 실패: {e}")
        state["done"] = True
        state["final_message"] = f"LLM 오류: {e}"
        return state

    # JSON 파싱
    action = _parse_json(raw)
    if action is None:
        print(f"[STEP {state['step']}] ⚠️ JSON 파싱 실패: {raw[:300]}")
        state["done"] = True
        state["final_message"] = f"파싱 실패: {raw[:300]}"
        return state

    name = action.get("action")
    thought = action.get("thought", "")[:120]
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
        code = action.get("code", "").strip()
        if not code:
            print(f"[STEP {state['step']}] ⚠️ code가 비어있음")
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
        # 코드 미리보기
        preview = code if len(code) < 200 else code[:200] + "..."
        print(f"[STEP {state['step']}] 📝 코드:\n{preview}")
        return state

    # 알 수 없는 액션
    print(f"[STEP {state['step']}] ⚠️ 알 수 없는 action: {name}")
    state["done"] = True
    state["final_message"] = f"알 수 없는 action: {name}"
    return state


def _parse_json(raw: str) -> dict | None:
    """LLM 응답에서 JSON 추출. 잘린 JSON도 복구 시도."""
    # 1) 그대로 파싱
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # 2) 첫 번째 { ... } 블록 추출 후 파싱
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # 3) JSON이 잘린 경우: action 필드만 추출해서 복구
    action_match = re.search(r'"action"\s*:\s*"(\w+)"', raw)
    code_match = re.search(r'"code"\s*:\s*"(.*?)(?:"\s*[,}]|$)', raw, re.DOTALL)
    message_match = re.search(r'"message"\s*:\s*"(.*?)(?:"\s*[,}]|$)', raw, re.DOTALL)
    if action_match:
        action = action_match.group(1)
        result = {"action": action, "thought": "(복구됨)"}
        if action == "code" and code_match:
            result["code"] = code_match.group(1).replace('\\"', '"').replace("\\n", "\n")
        elif action == "done":
            result["message"] = message_match.group(1) if message_match else "작업 완료"
        return result

    return None


# ── 노드 2: 코드 실행 ────────────────────────────────────────────────────────

def execute_code(state: AgentState) -> AgentState:
    """LLM이 작성한 코드를 안전하게 실행하고 stdout/stderr 캡처"""
    if state["done"]:
        return state

    code = state.get("last_code", "")
    if not code:
        return state

    # 표준출력 캡처
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            # locals_dict를 통해 변수가 스텝 간 유지됨
            exec(code, state["locals_dict"], state["locals_dict"])
    except Exception:
        stderr_buf.write(traceback.format_exc())

    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()

    # 너무 긴 출력 잘라내기
    if len(stdout) > 2000:
        stdout = stdout[:2000] + "\n...(잘림)"
    if len(stderr) > 1000:
        stderr = stderr[:1000] + "\n...(잘림)"

    state["last_stdout"] = stdout
    state["last_stderr"] = stderr

    # history 업데이트 (가장 최근 항목)
    if state["history"]:
        state["history"][-1]["stdout"] = stdout
        state["history"][-1]["stderr"] = stderr

    if stdout:
        print(f"[STEP {state['step']}] 📤 stdout:\n{stdout[:500]}")
    if stderr:
        print(f"[STEP {state['step']}] ❌ stderr:\n{stderr[:500]}")

    state["step"] += 1
    return state


# ── 조건부 엣지 ──────────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> Literal["continue", "end"]:
    if state["done"]:
        return "end"
    if state["step"] > MAX_STEPS:
        state["final_message"] = f"⚠️ 최대 스텝({MAX_STEPS}) 도달"
        return "end"
    return "continue"


# ── 그래프 빌드 ──────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("execute", execute_code)

    g.set_entry_point("plan")
    g.add_edge("plan", "execute")
    g.add_conditional_edges("execute", should_continue, {"continue": "plan", "end": END})
    return g.compile()


graph = build_graph()


# ── 진입점 ──────────────────────────────────────────────────────────────────

async def run_task(task: str) -> str:
    state: AgentState = {
        "task": task,
        "history": [],
        "locals_dict": {"__name__": "__interpreter__"},
        "step": 1,
        "last_code": "",
        "last_stdout": "",
        "last_stderr": "",
        "done": False,
        "final_message": "",
    }
    result = await graph.ainvoke(state, config={"recursion_limit": MAX_STEPS * 4 + 10})
    return result["final_message"] or "작업 완료 (메시지 없음)"


def run_task_sync(task: str) -> str:
    return asyncio.run(run_task(task))


# ── CLI ──────────────────────────────────────────────────────────────────────

async def main():
    import argparse

    parser = argparse.ArgumentParser(description="LangGraph Code Interpreter")
    parser.add_argument("--task", "-t", type=str, default=None,
                        help="실행할 작업 (지정 시 비대화형 단일 실행)")
    args = parser.parse_args()

    if args.task:
        # 비대화형 모드: --task로 바로 실행하고 결과 출력
        print(f"[task] {args.task}")
        try:
            result = await run_task(args.task)
            print(f"\n✅ [최종 결과]\n{result}")
        except Exception as e:
            print(f"\n❌ [오류] {e}")
        return

    # 대화형 모드 (기존)
    print(f"=== LangGraph Code Interpreter ({MODEL_NAME}) ===")
    print(f"서버: {LLM_BASE_URL}")
    print(f"최대 스텝: {MAX_STEPS}")
    print("⚠️  LLM이 작성한 코드를 직접 실행합니다. 위험한 작업 주의.")
    print("종료: Ctrl+C 또는 'q'\n")

    while True:
        try:
            task = input("작업 입력: ").strip()
        except (EOFError, KeyboardInterrupt):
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
    asyncio.run(main())
