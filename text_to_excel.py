"""
텍스트 파일 → 엑셀 변환 LangGraph 파이프라인
4노드: load → parse → build → save

사용법:
  python text_to_excel.py                          # 기본 (langGraph_function_readme.txt)
  python text_to_excel.py --input my_file.txt
  python text_to_excel.py --input my_file.txt --output result.xlsx
"""
import argparse
import json
import os
import re
import sys
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from typing_extensions import TypedDict

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://192.168.0.201:4000/v1")
LLM_MODEL    = os.getenv("MODEL_NAME", "agent")

llm = ChatOpenAI(
    base_url=LLM_BASE_URL,
    api_key="dummy",
    model=LLM_MODEL,
    temperature=0.0,
)


# ── State ──────────────────────────────────────────────────────────────────
class State(TypedDict):
    input_path:  str
    output_path: str
    raw_text:    str
    sections:    list[dict]
    saved_path:  str
    error:       str


# ── Node 1: load ────────────────────────────────────────────────────────────
def load_text(state: State) -> dict:
    path = state["input_path"]
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        print(f"[load] {path} ({len(text):,}자)")
        return {"raw_text": text}
    except Exception as e:
        return {"error": str(e)}


# ── Node 2: parse ───────────────────────────────────────────────────────────
def _parse_table_lines(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    """| 구분자 표 파싱 → (headers, rows)"""
    table_lines = [l for l in lines if "|" in l and not re.match(r"^[-|]+$", l.strip())]
    if not table_lines:
        return [], []
    headers, rows = [], []
    for i, line in enumerate(table_lines):
        cells = [c.strip() for c in line.split("|") if c.strip()]
        if not cells:
            continue
        if i == 0:
            headers = cells
        else:
            # 헤더 길이 맞춤
            while len(cells) < len(headers):
                cells.append("")
            rows.append(cells[:len(headers)])
    return headers, rows


def _parse_deterministic(text: str) -> list[dict]:
    """LLM 없이 구조 직접 파싱"""
    sections = []
    # 섹션 구분: ━━━ 블록으로 분리
    blocks = re.split(r"━{10,}", text)

    current_title = ""
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # 섹션 제목 추출 ([N] 패턴 또는 [숫자] 없는 제목)
        title_match = re.search(r"\[(\d+)\]\s+(.+)", block)
        if title_match:
            current_title = f"[{title_match.group(1)}] {title_match.group(2).strip()}"

        lines = block.splitlines()
        headers, rows = _parse_table_lines(lines)
        if headers and rows:
            sections.append({
                "title": current_title or "기타",
                "headers": headers,
                "rows": rows,
            })

    # ━━━ 분리 안 된 경우 전체 표 한 번에 파싱
    if not sections:
        lines = text.splitlines()
        headers, rows = _parse_table_lines(lines)
        if headers and rows:
            sections.append({"title": "내용", "headers": headers, "rows": rows})

    return sections


PARSE_PROMPT = """아래 텍스트 파일을 분석해서 JSON으로 변환해줘.

규칙:
- 섹션 제목(예: [1] 메인 에이전트, [2] 브라우저 / 웹 자동화 등)을 찾아 각 섹션을 분리해.
- 각 섹션 안의 표(| 구분자)를 파싱해서 행 데이터로 변환해.
- 구분선(----, ━━━)은 무시해.
- 반드시 아래 JSON 형식만 출력해. 다른 설명 없이.

JSON 형식:
{
  "sections": [
    {
      "title": "섹션 제목",
      "headers": ["컬럼1", "컬럼2", ...],
      "rows": [["값1", "값2"], ...]
    }
  ]
}

텍스트:
"""


def parse_structure(state: State) -> dict:
    if state.get("error"):
        return {}

    raw = state["raw_text"]

    # 1차: LLM 파싱 시도
    print("[parse] LLM으로 구조 분석 중...")
    try:
        response = llm.invoke([HumanMessage(content=PARSE_PROMPT + raw[:8000])])
        content = response.content.strip()
        content = re.sub(r"^```(?:json)?\n?", "", content)
        content = re.sub(r"\n?```$", "", content)
        data = json.loads(content)
        sections = [s for s in data.get("sections", []) if s.get("rows")]
        if sections:
            print(f"[parse] LLM: {len(sections)}개 섹션 완료")
            return {"sections": sections}
    except Exception as e:
        print(f"[parse] LLM 실패 ({e}) → 직접 파싱으로 전환")

    # 2차: 직접 파싱 (LLM 없이)
    sections = _parse_deterministic(raw)
    print(f"[parse] 직접 파싱: {len(sections)}개 섹션 완료")
    return {"sections": sections}


# ── Node 3: build ───────────────────────────────────────────────────────────
HEADER_FILL   = PatternFill("solid", fgColor="1F3864")
SECTION_FILL  = PatternFill("solid", fgColor="2E75B6")
ROW_FILL_ODD  = PatternFill("solid", fgColor="DEEAF1")
ROW_FILL_EVEN = PatternFill("solid", fgColor="FFFFFF")
HEADER_FONT   = Font(name="맑은 고딕", bold=True, color="FFFFFF", size=11)
SECTION_FONT  = Font(name="맑은 고딕", bold=True, color="FFFFFF", size=12)
BODY_FONT     = Font(name="맑은 고딕", size=10)
THIN_BORDER   = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"), bottom=Side(style="thin"),
)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT   = Alignment(horizontal="left",   vertical="center", wrap_text=True)


def _apply_cell(cell, value, font, fill, alignment, border=THIN_BORDER):
    cell.value = value
    cell.font = font
    cell.fill = fill
    cell.alignment = alignment
    cell.border = border


def build_excel(state: State) -> dict:
    if state.get("error") or not state.get("sections"):
        return {"error": state.get("error", "파싱된 섹션 없음")}

    sections = state["sections"]
    wb = Workbook()
    wb.remove(wb.active)  # 기본 Sheet 제거

    # ── 전체 요약 시트 ──────────────────────────────────────────────────────
    ws_all = wb.create_sheet("전체 요약")
    ws_all.sheet_view.showGridLines = False
    all_row = 1

    for sec in sections:
        title   = sec.get("title", "")
        headers = sec.get("headers", [])
        rows    = sec.get("rows", [])
        if not headers or not rows:
            continue

        # 섹션 제목 행
        ws_all.merge_cells(start_row=all_row, start_column=1,
                           end_row=all_row, end_column=len(headers))
        title_cell = ws_all.cell(row=all_row, column=1, value=title)
        title_cell.font = SECTION_FONT
        title_cell.fill = SECTION_FILL
        title_cell.alignment = CENTER
        title_cell.border = THIN_BORDER
        ws_all.row_dimensions[all_row].height = 22
        all_row += 1

        # 헤더 행
        for col, h in enumerate(headers, 1):
            _apply_cell(ws_all.cell(all_row, col), h, HEADER_FONT, HEADER_FILL, CENTER)
        ws_all.row_dimensions[all_row].height = 20
        all_row += 1

        # 데이터 행
        for ridx, row in enumerate(rows):
            fill = ROW_FILL_ODD if ridx % 2 == 0 else ROW_FILL_EVEN
            for col, val in enumerate(row, 1):
                align = CENTER if col == 1 else LEFT
                _apply_cell(ws_all.cell(all_row, col), val, BODY_FONT, fill, align)
            ws_all.row_dimensions[all_row].height = 18
            all_row += 1

        all_row += 1  # 섹션 간 빈 행

    # 전체 요약 열 너비 자동 조정
    _auto_width(ws_all)

    # ── 섹션별 개별 시트 ────────────────────────────────────────────────────
    for sec in sections:
        title   = sec.get("title", "시트")[:31]  # 시트명 31자 제한
        headers = sec.get("headers", [])
        rows    = sec.get("rows", [])
        if not headers or not rows:
            continue

        ws = wb.create_sheet(re.sub(r'[\\/*?:\[\]]', '_', title))
        ws.sheet_view.showGridLines = False

        # 시트 제목
        ws.merge_cells(start_row=1, start_column=1,
                       end_row=1, end_column=len(headers))
        _apply_cell(ws.cell(1, 1), title, SECTION_FONT, SECTION_FILL, CENTER)
        ws.row_dimensions[1].height = 26

        # 헤더
        for col, h in enumerate(headers, 1):
            _apply_cell(ws.cell(2, col), h, HEADER_FONT, HEADER_FILL, CENTER)
        ws.row_dimensions[2].height = 20

        # 데이터
        for ridx, row in enumerate(rows):
            fill = ROW_FILL_ODD if ridx % 2 == 0 else ROW_FILL_EVEN
            for col, val in enumerate(row, 1):
                align = CENTER if col == 1 else LEFT
                _apply_cell(ws.cell(ridx + 3, col), val, BODY_FONT, fill, align)
            ws.row_dimensions[ridx + 3].height = 18

        _auto_width(ws)

    out = state["output_path"]
    wb.save(out)
    print(f"[build] {len(wb.sheetnames)}개 시트 생성 완료")
    print(f"[build] 저장 완료 → {out}")
    return {"saved_path": out}


def _auto_width(ws, min_w=12, max_w=50):
    for col in ws.columns:
        best = min_w
        for cell in col:
            if cell.value:
                best = max(best, min(len(str(cell.value)) + 2, max_w))
        ws.column_dimensions[get_column_letter(col[0].column)].width = best


# ── Node 4: save ────────────────────────────────────────────────────────────
def save_excel(state: State) -> dict:
    if state.get("error"):
        print(f"[오류] {state['error']}")
        return {}
    return {}


# ── Graph ───────────────────────────────────────────────────────────────────
def build_graph() -> StateGraph:
    g = StateGraph(State)
    g.add_node("load",  load_text)
    g.add_node("parse", parse_structure)
    g.add_node("build", build_excel)
    g.add_node("save",  save_excel)
    g.set_entry_point("load")
    g.add_edge("load",  "parse")
    g.add_edge("parse", "build")
    g.add_edge("build", "save")
    g.add_edge("save",  END)
    return g.compile()


graph = build_graph()


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="텍스트 파일 → 엑셀 변환")
    parser.add_argument("--input",  default="langGraph_function_readme.txt")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        print(f"파일 없음: {input_path}")
        sys.exit(1)

    output_path = args.output or os.path.splitext(input_path)[0] + ".xlsx"
    output_path = os.path.abspath(output_path)

    print(f"입력: {input_path}")
    print(f"출력: {output_path}\n")

    result = graph.invoke({
        "input_path":  input_path,
        "output_path": output_path,
        "raw_text":    "",
        "sections":    [],
        "saved_path":  "",
        "error":       "",
    })

    if result.get("error"):
        print(f"\n[오류] {result['error']}")
        sys.exit(1)
    else:
        print(f"\n완료: {result.get('saved_path', output_path)}")


if __name__ == "__main__":
    main()
