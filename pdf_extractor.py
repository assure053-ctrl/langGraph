"""
PDF → 텍스트 + 엑셀 추출기 (LangGraph 파이프라인)

흐름:
  Node 0 · analyze      — 페이지당 평균 글자수로 PDF 유형 판별
  Node 1a· extract_text — pdfplumber 텍스트 + 표 추출  (텍스트/디지털 PDF)
  Node 1b· extract_ocr  — Gemini 2.5 Flash OCR        (스캔/이미지 PDF)
  Node 2 · save         — .txt + .xlsx 저장

출력 파일:
  입력파일.txt   — 전체 텍스트 (페이지 구분 포함)
  입력파일.xlsx  — 표 시트별 분리 (표 없으면 텍스트 그대로)

사용법:
  python pdf_extractor.py 공문.pdf
  python pdf_extractor.py 결산보고서.pdf
"""

# ── 필요 패키지 ───────────────────────────────────────────────
# 아래 패키지가 없으면 venv 활성화 후 설치:
#
#   C:\langgraph-agent\venv\Scripts\activate
#
#   pip install pdfplumber      # PDF 텍스트·표 추출 (텍스트 PDF용)
#   pip install openpyxl        # 엑셀(.xlsx) 생성
#   pip install google-genai    # Gemini OCR API (스캔 PDF용)
#
# 아래는 이미 설치돼 있어야 함 (langgraph-agent 기본 환경):
#   pip install langgraph
#   pip install python-dotenv
# ─────────────────────────────────────────────────────────────
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

import pdfplumber
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from langgraph.graph import END, StateGraph
from google import genai
from google.genai import types


# ── 설정 ─────────────────────────────────────────────────────
MODEL = "gemini-2.5-flash"
# 페이지당 평균 글자 수가 이 값 미만이면 스캔 PDF로 판별
SCAN_THRESHOLD = 50


# ── State ─────────────────────────────────────────────────────
class PdfState(TypedDict):
    pdf_path: str
    is_scanned: bool
    pages_text: List[str]           # 페이지별 텍스트
    tables: List[Dict[str, Any]]    # [{sheet_name, headers, rows}]
    error: Optional[str]


# ── Node 0: PDF 유형 판별 ─────────────────────────────────────
def analyze_node(state: PdfState) -> dict:
    print("\n🔍 [Node 0] PDF 유형 분석 중...", flush=True)
    try:
        with pdfplumber.open(state["pdf_path"]) as pdf:
            n = len(pdf.pages)
            total_chars = sum(len(p.extract_text() or "") for p in pdf.pages)
            avg = total_chars / max(n, 1)

        is_scanned = avg < SCAN_THRESHOLD
        label = "스캔/이미지 PDF → Gemini OCR" if is_scanned else "텍스트 PDF → pdfplumber"
        print(f"   총 {n}페이지 | 페이지 평균 {avg:.0f}자 → {label}", flush=True)
        return {"is_scanned": is_scanned}
    except Exception as e:
        return {"error": f"PDF 열기 실패: {e}"}


# ── Node 1a: 텍스트 PDF 추출 (pdfplumber) ────────────────────
def extract_text_node(state: PdfState) -> dict:
    print("\n📄 [Node 1] pdfplumber 텍스트 + 표 추출 중...", flush=True)
    try:
        pages_text: list[str] = []
        tables: list[dict] = []
        tbl_idx = 0

        with pdfplumber.open(state["pdf_path"]) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                # 텍스트
                text = page.extract_text() or ""
                pages_text.append(f"[페이지 {page_num}]\n{text}")

                # 표: 표 영역 겹침 보정 후 추출
                raw_tables = page.extract_tables(
                    table_settings={
                        "vertical_strategy": "lines",
                        "horizontal_strategy": "lines",
                        "snap_tolerance": 5,
                        "join_tolerance": 3,
                    }
                )
                for tbl in raw_tables:
                    if not tbl or len(tbl) < 2:
                        continue
                    tbl_idx += 1
                    headers = [str(h or "").strip() for h in tbl[0]]
                    rows = [[str(c or "").strip() for c in row] for row in tbl[1:]]
                    # 빈 행 제거
                    rows = [r for r in rows if any(c for c in r)]
                    if not rows:
                        continue
                    tables.append({
                        "sheet_name": f"표{tbl_idx}_P{page_num}",
                        "headers": headers,
                        "rows": rows,
                    })
                    print(f"   표 {tbl_idx}: 페이지 {page_num}, {len(rows)}행 × {len(headers)}열", flush=True)

        print(f"   → {len(pages_text)}페이지 텍스트, {len(tables)}개 표", flush=True)
        return {"pages_text": pages_text, "tables": tables}
    except Exception as e:
        return {"error": f"텍스트 추출 실패: {e}"}


# ── Node 1b: 스캔 PDF → Gemini OCR ───────────────────────────
_OCR_PROMPT = """\
이 PDF에서 모든 내용을 빠짐없이 추출해주세요.

[출력 규칙]
1. 일반 텍스트는 원문 그대로. 페이지가 바뀌면 '[페이지 N]' 표시.
2. 표(테이블)는 반드시 아래 형식으로 출력:

<TABLE>
{
  "sheet_name": "표를 한 줄로 설명 (예: 2024년 예산현황)",
  "headers": ["컬럼1", "컬럼2", "컬럼3"],
  "rows": [
    ["값1", "값2", "값3"],
    ["값4", "값5", "값6"]
  ]
}
</TABLE>

표가 여러 개면 <TABLE>...</TABLE> 블록을 반복.

[주의사항]
- 숫자의 콤마(,)와 단위(원, %, 개) 그대로 유지
- 병합 셀은 해당 값을 각 셀에 반복 기재
- 판독 불가능한 부분은 '판독불가'로 표시
- 내용을 추측하거나 만들어내지 말 것
"""


def extract_ocr_node(state: PdfState) -> dict:
    print(f"\n🤖 [Node 1] Gemini OCR 중... (모델: {MODEL})", flush=True)
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return {"error": "GOOGLE_API_KEY 없음 — .env 파일에 추가해주세요"}

    try:
        client = genai.Client(api_key=api_key)

        print("   PDF 업로드 중...", flush=True)
        uploaded = client.files.upload(
            path=state["pdf_path"],
            config={"mime_type": "application/pdf"},
        )

        print("   Gemini 분석 중... (파일 크기에 따라 수십 초 소요)", flush=True)
        response = client.models.generate_content(
            model=MODEL,
            contents=[uploaded, types.Part(text=_OCR_PROMPT)],
            config=types.GenerateContentConfig(temperature=0),
        )

        # 업로드된 파일 정리
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass

        raw = response.text or ""

        # <TABLE>...</TABLE> 블록 파싱
        tables: list[dict] = []
        for m in re.finditer(r"<TABLE>(.*?)</TABLE>", raw, re.DOTALL):
            try:
                tbl = json.loads(m.group(1).strip())
                tables.append(tbl)
                print(f"   표 발견: {tbl.get('sheet_name')} — {len(tbl.get('rows', []))}행", flush=True)
            except Exception as pe:
                print(f"   ⚠️ 표 파싱 실패: {pe}", flush=True)

        # TABLE 블록 제거 후 순수 텍스트
        text_only = re.sub(r"<TABLE>.*?</TABLE>", "", raw, flags=re.DOTALL).strip()
        print(f"   → 텍스트 {len(text_only)}자, {len(tables)}개 표", flush=True)
        return {"pages_text": [text_only], "tables": tables}

    except Exception as e:
        return {"error": f"Gemini OCR 실패: {e}"}


# ── Node 2: 파일 저장 ─────────────────────────────────────────
def save_node(state: PdfState) -> dict:
    if state.get("error"):
        return state

    print("\n💾 [Node 2] 파일 저장 중...", flush=True)
    src = Path(state["pdf_path"])

    # ── .txt 저장 ──────────────────────────────────────────
    txt_path = src.with_suffix(".txt")
    full_text = "\n\n".join(state.get("pages_text") or [])
    txt_path.write_text(full_text, encoding="utf-8")
    print(f"   텍스트 → {txt_path}", flush=True)

    # ── .xlsx 저장 ─────────────────────────────────────────
    xlsx_path = src.with_suffix(".xlsx")
    wb = Workbook()
    wb.remove(wb.active)   # 기본 Sheet 제거

    tables = state.get("tables") or []

    if tables:
        for tbl in tables:
            ws = wb.create_sheet(title=tbl.get("sheet_name", "표")[:31])
            headers = tbl.get("headers", [])
            rows = tbl.get("rows", [])

            # 헤더 행
            for col, h in enumerate(headers, 1):
                cell = ws.cell(row=1, column=col, value=h)
                cell.fill = PatternFill("solid", fgColor="4472C4")
                cell.font = Font(bold=True, color="FFFFFF", size=11)
                cell.alignment = Alignment(horizontal="center", vertical="center")

            # 데이터 행
            for ri, row in enumerate(rows, 2):
                for ci, val in enumerate(row, 1):
                    cell = ws.cell(row=ri, column=ci, value=val)
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
                    if ri % 2 == 0:
                        cell.fill = PatternFill("solid", fgColor="DCE6F1")

            # 열 너비 자동 조정 (최대 50)
            for col in range(1, len(headers) + 1):
                col_letter = get_column_letter(col)
                max_len = max(
                    (len(str(c.value or "")) for c in ws[col_letter]),
                    default=10,
                )
                ws.column_dimensions[col_letter].width = min(max_len + 4, 50)
            ws.row_dimensions[1].height = 22

            print(f"   시트 '{tbl.get('sheet_name')}': {len(rows)}행 × {len(headers)}열", flush=True)

    else:
        # 표가 없으면 텍스트를 그대로 엑셀에 기록
        ws = wb.create_sheet(title="텍스트")
        for i, line in enumerate(full_text.splitlines(), 1):
            ws.cell(row=i, column=1, value=line)
        ws.column_dimensions["A"].width = 80
        print("   표 없음 — 텍스트를 엑셀 A열에 저장", flush=True)

    wb.save(str(xlsx_path))
    print(f"   엑셀   → {xlsx_path}", flush=True)
    return state


# ── 라우터 ────────────────────────────────────────────────────
def _route(state: PdfState) -> str:
    if state.get("error"):
        return "save"
    return "extract_ocr" if state.get("is_scanned") else "extract_text"


# ── 그래프 조립 ───────────────────────────────────────────────
_wf = StateGraph(PdfState)
_wf.add_node("analyze",      analyze_node)
_wf.add_node("extract_text", extract_text_node)
_wf.add_node("extract_ocr",  extract_ocr_node)
_wf.add_node("save",         save_node)

_wf.set_entry_point("analyze")
_wf.add_conditional_edges(
    "analyze", _route,
    {"extract_text": "extract_text", "extract_ocr": "extract_ocr", "save": "save"},
)
_wf.add_edge("extract_text", "save")
_wf.add_edge("extract_ocr",  "save")
_wf.add_edge("save", END)
app = _wf.compile()


# ── 실행부 ────────────────────────────────────────────────────
def run(pdf_path: str) -> None:
    p = Path(pdf_path)
    if not p.exists():
        print(f"❌ 파일 없음: {pdf_path}")
        sys.exit(1)
    if p.suffix.lower() != ".pdf":
        print(f"❌ PDF 파일이 아닙니다: {p.suffix}")
        sys.exit(1)

    t0 = datetime.now()
    print(f"🚀 PDF 추출 시작: {t0:%Y-%m-%d %H:%M:%S}", flush=True)
    print(f"   파일: {p.resolve()}", flush=True)

    state = app.invoke({"pdf_path": str(p.resolve())})

    if state.get("error"):
        print(f"\n❌ 오류: {state['error']}", flush=True)
        sys.exit(1)

    t1 = datetime.now()
    print(f"\n✅ 완료 ({t1 - t0})", flush=True)
    print(f"   텍스트: {p.with_suffix('.txt')}", flush=True)
    print(f"   엑셀:   {p.with_suffix('.xlsx')}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PDF → 텍스트(.txt) + 엑셀(.xlsx) 추출기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="예시:\n  python pdf_extractor.py 공문.pdf\n  python pdf_extractor.py 결산보고서.pdf",
    )
    parser.add_argument("pdf", help="변환할 PDF 파일 경로")
    args = parser.parse_args()
    run(args.pdf)
