"""
신용카드 이용내역(엑셀) → 더존 SmartA 카드매입 업로드 양식 변환기 (LangGraph)

흐름:
  Node 0 · load_node      — 카드사 이용내역 엑셀 로드 + 컬럼 자동 매핑
  Node 1 · transform_node — 필드 매핑 + 취소건 필터링 + 더존 형식 변환
  Node 2 · save_node      — 더존 SmartA 16개 컬럼 양식으로 엑셀 저장

매핑 규칙:
  카드사 컬럼      → 더존 컬럼
  -----------------------------------
  이용일시(날짜만) → 일자
  가맹점명         → 거래처명
  카드번호         → 카드번호
  승인번호         → 승인번호
  이용금액         → 공급가액
  부가세           → 부가세
  합계금액         → 합계금액
  (고정값)         → 전표구분="매입", 과세구분="카드과세"
  (파일명 추정)    → 카드사명
  (빈칸)           → 사업자번호, 봉사료, 계정과목코드/명, 적요, 현장에 관한 사항

  ※ 승인상태='취소' 또는 매입상태='취소매입'인 행은 제외

사용법:
  python creditcard_to_douzone.py <카드내역.xlsx>
  python creditcard_to_douzone.py <카드내역.xlsx> --card "신한카드"
"""

# ── 필요 패키지 ───────────────────────────────────────────────
#   pip install openpyxl  # 엑셀(.xlsx) 읽기/쓰기
# LangGraph: 이미 설치돼 있음 (pip install langgraph)
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import io
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from langgraph.graph import END, StateGraph


# ══════════════════════════════════════════════════════════════
# 카드사 컬럼명 변형 매핑 (한글 정규화) — 다양한 카드사 양식 흡수
# ══════════════════════════════════════════════════════════════
COL_PATTERNS: Dict[str, List[str]] = {
    "date":     ["이용일시", "이용일자", "거래일시", "거래일자", "승인일자", "사용일자", "매출일자"],
    "approval": ["승인번호", "거래번호", "승인NO", "승인 NO"],
    "card_no":  ["카드번호"],
    "merchant": ["가맹점명", "이용가맹점", "가맹점", "사용처", "이용처"],
    "supply":   ["이용금액", "공급가액", "거래금액", "사용금액", "매출금액"],
    "vat":      ["부가세", "세액", "부가가치세", "VAT"],
    "total":    ["합계금액", "총금액", "결제금액", "이용합계", "청구금액"],
    "status":   ["승인상태", "거래상태"],
    "purchase": ["매입상태"],
}

# 카드사명 추론 (파일명/시트명에 키워드 있으면 매핑)
CARD_NAME_HINTS: Dict[str, str] = {
    "신한":   "신한카드",   "shinhan":  "신한카드",
    "삼성":   "삼성카드",   "samsung":  "삼성카드",
    "kb":     "KB국민카드", "국민":     "KB국민카드", "kookmin": "KB국민카드",
    "현대":   "현대카드",   "hyundai":  "현대카드",
    "롯데":   "롯데카드",   "lotte":    "롯데카드",
    "비씨":   "비씨카드",   "bc":       "비씨카드",
    "농협":   "NH농협카드", "nh":       "NH농협카드",
    "우리":   "우리카드",   "woori":    "우리카드",
    "하나":   "하나카드",   "hana":     "하나카드",
}


def _detect_card_name(path: Path, sheet_name: str) -> str:
    haystack = (path.stem + " " + sheet_name).lower()
    for key, name in CARD_NAME_HINTS.items():
        if key.lower() in haystack:
            return name
    return ""


def _detect_columns(ws) -> Dict[str, int]:
    """헤더 행을 스캔해 'date/approval/...' → 컬럼 인덱스 매핑."""
    headers: Dict[str, int] = {}
    for c in range(1, ws.max_column + 1):
        v = ws.cell(1, c).value
        if v is not None:
            headers[str(v).strip()] = c

    result: Dict[str, int] = {}
    for key, patterns in COL_PATTERNS.items():
        for p in patterns:
            # 1차: 완전 일치
            if p in headers:
                result[key] = headers[p]
                break
            # 2차: 부분 일치
            for h, col in headers.items():
                if p in h:
                    result[key] = col
                    break
            if key in result:
                break
    return result


def _date_only(raw: Any) -> str:
    """'2025-01-05 12:30:15' / datetime / '2025.01.05' → 'YYYY-MM-DD'."""
    if isinstance(raw, datetime):
        return raw.strftime("%Y-%m-%d")
    s = str(raw or "").strip()
    m = re.match(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", s)
    if m:
        y, mo, d = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"
    return s


# ══════════════════════════════════════════════════════════════
# LangGraph State
# ══════════════════════════════════════════════════════════════
class CardState(TypedDict, total=False):
    input_path: str
    card_name: str
    rows: List[Dict[str, Any]]
    skipped: int
    output_path: str
    error: str


# ══════════════════════════════════════════════════════════════
# Node 0 — 로드 + 컬럼 매핑
# ══════════════════════════════════════════════════════════════
def load_node(state: CardState) -> dict:
    print("\n📂 [Node 0] 카드내역 엑셀 로드 중...", flush=True)
    src = Path(state["input_path"])
    if not src.exists():
        return {"error": f"파일 없음: {src}"}

    try:
        wb = load_workbook(src, data_only=True)
    except Exception as e:
        return {"error": f"엑셀 로드 실패: {e}"}

    ws = wb.active
    cols = _detect_columns(ws)
    print(f"   시트: '{ws.title}'  (전체 {ws.max_row - 1}행)")
    print(f"   감지된 컬럼: {sorted(cols.keys())}")

    required = ["date", "approval", "merchant", "supply", "total"]
    missing = [k for k in required if k not in cols]
    if missing:
        avail = [str(ws.cell(1, c).value) for c in range(1, ws.max_column + 1)]
        return {"error": f"필수 컬럼 누락: {missing}\n   엑셀 헤더: {avail}"}

    card_name = state.get("card_name") or _detect_card_name(src, ws.title) or "신용카드"
    print(f"   카드사명: {card_name}")

    # 데이터 행 추출 (날짜 셀이 비어있으면 종료)
    rows: List[Dict[str, Any]] = []
    for r in range(2, ws.max_row + 1):
        date_cell = ws.cell(r, cols["date"]).value
        if date_cell is None or str(date_cell).strip() == "":
            continue
        rows.append({key: ws.cell(r, col).value for key, col in cols.items()})

    print(f"   → 추출 {len(rows)}건")
    return {"rows": rows, "card_name": card_name}


# ══════════════════════════════════════════════════════════════
# Node 1 — 더존 양식 변환 (취소건 제외)
# ══════════════════════════════════════════════════════════════
def transform_node(state: CardState) -> dict:
    if state.get("error"):
        return state
    print("\n🔄 [Node 1] 더존 양식 변환 중...", flush=True)

    out_rows: List[Dict[str, Any]] = []
    skipped = 0

    for r in state["rows"]:
        status   = str(r.get("status")   or "").strip()
        purchase = str(r.get("purchase") or "").strip()
        if "취소" in status or "취소" in purchase:
            skipped += 1
            continue

        out_rows.append({
            "일자":            _date_only(r.get("date")),
            "전표구분":        "매입",
            "과세구분":        "카드과세",
            "거래처명":        r.get("merchant") or "",
            "사업자번호":      "",
            "카드번호":        r.get("card_no") or "",
            "승인번호":        r.get("approval") or "",
            "공급가액":        r.get("supply") or 0,
            "부가세":          r.get("vat") or 0,
            "봉사료":          "",
            "합계금액":        r.get("total") or 0,
            "계정과목코드":    "",
            "계정과목명":      "",
            "적요":            "",
            "현장에 관한 사항": "",
            "카드사명":        state["card_name"],
        })

    print(f"   → 변환 {len(out_rows)}건  (취소 제외 {skipped}건)")
    return {"rows": out_rows, "skipped": skipped}


# ══════════════════════════════════════════════════════════════
# Node 2 — 엑셀 저장 (더존 SmartA 16컬럼)
# ══════════════════════════════════════════════════════════════
_BORDER = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"),  bottom=Side(style="thin"),
)

# 더존 SmartA 카드매입 업로드 양식 — 컬럼 순서 고정
DOUZONE_COLS: List[tuple] = [
    ("일자",             12),
    ("전표구분",          8),
    ("과세구분",         10),
    ("거래처명",         24),
    ("사업자번호",       14),
    ("카드번호",         22),
    ("승인번호",         12),
    ("공급가액",         13),
    ("부가세",           11),
    ("봉사료",            9),
    ("합계금액",         13),
    ("계정과목코드",     12),
    ("계정과목명",       14),
    ("적요",             18),
    ("현장에 관한 사항", 16),
    ("카드사명",         11),
]
NUM_COLS = {"공급가액", "부가세", "봉사료", "합계금액"}


def save_node(state: CardState) -> dict:
    if state.get("error"):
        return state
    print("\n💾 [Node 2] 엑셀 저장 중...", flush=True)

    src = Path(state["input_path"])
    out = src.with_name(f"{src.stem}_더존업로드.xlsx")

    wb = Workbook()
    ws = wb.active
    ws.title = "카드매입_업로드"

    # 헤더
    for c, (name, width) in enumerate(DOUZONE_COLS, 1):
        cell = ws.cell(1, c, name)
        cell.fill = PatternFill("solid", fgColor="305496")
        cell.font = Font(bold=True, color="FFFFFF", size=10)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _BORDER
        ws.column_dimensions[get_column_letter(c)].width = width
    ws.row_dimensions[1].height = 26
    ws.freeze_panes = "A2"

    # 데이터
    for ri, row in enumerate(state["rows"], 2):
        alt = (ri % 2 == 0)
        for c, (name, _) in enumerate(DOUZONE_COLS, 1):
            val = row.get(name, "")
            cell = ws.cell(ri, c, val)
            cell.border = _BORDER
            if alt:
                cell.fill = PatternFill("solid", fgColor="EEF4FB")
            if name in NUM_COLS:
                cell.alignment = Alignment(horizontal="right", vertical="center")
                cell.number_format = "#,##0"
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # 합계 행
    if state["rows"]:
        tr = len(state["rows"]) + 2
        GOLD = "FFC000"
        supply = sum(int(r.get("공급가액") or 0) for r in state["rows"])
        vat    = sum(int(r.get("부가세")   or 0) for r in state["rows"])
        total  = sum(int(r.get("합계금액") or 0) for r in state["rows"])

        for col in range(1, len(DOUZONE_COLS) + 1):
            c = ws.cell(tr, col)
            c.fill = PatternFill("solid", fgColor=GOLD)
            c.border = _BORDER
        ws.cell(tr, 1, "합계").font = Font(bold=True, size=11)
        ws.cell(tr, 1).alignment = Alignment(horizontal="center", vertical="center")
        for col, val in [(8, supply), (9, vat), (11, total)]:
            c = ws.cell(tr, col, val)
            c.font = Font(bold=True, size=11)
            c.alignment = Alignment(horizontal="right", vertical="center")
            c.number_format = "#,##0"

    wb.save(str(out))
    print(f"   저장: {out}")
    print(f"   ※ 사업자번호 / 계정과목 / 적요 컬럼은 비어있음 — 더존에서 수동 입력 필요")
    return {"output_path": str(out)}


# ══════════════════════════════════════════════════════════════
# LangGraph 조립
# ══════════════════════════════════════════════════════════════
_wf = StateGraph(CardState)
_wf.add_node("load",      load_node)
_wf.add_node("transform", transform_node)
_wf.add_node("save",      save_node)

_wf.set_entry_point("load")
_wf.add_edge("load",      "transform")
_wf.add_edge("transform", "save")
_wf.add_edge("save",      END)
app = _wf.compile()


# ══════════════════════════════════════════════════════════════
# 실행부
# ══════════════════════════════════════════════════════════════
def run(input_path: str, card_name: str = "") -> None:
    t0 = datetime.now()
    print(f"🚀 카드내역 → 더존 SmartA 변환 시작: {t0:%Y-%m-%d %H:%M:%S}")
    print(f"   입력: {Path(input_path).resolve()}")

    state = app.invoke({"input_path": input_path, "card_name": card_name})

    if state.get("error"):
        print(f"\n❌ 오류: {state['error']}")
        sys.exit(1)

    elapsed = datetime.now() - t0
    print(f"\n✅ 완료 ({elapsed.total_seconds():.2f}초)")
    print(f"   → {state.get('output_path')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="신용카드 이용내역(엑셀) → 더존 SmartA 카드매입 업로드 양식 변환",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "예시:\n"
            "  python creditcard_to_douzone.py ShinhanCard_Usage_History_2025Q1.xlsx\n"
            "  python creditcard_to_douzone.py 카드내역.xlsx --card \"KB국민카드\"\n"
        ),
    )
    parser.add_argument("input", help="카드 이용내역 엑셀 파일 경로")
    parser.add_argument("--card", default="",
                        help="카드사명 (생략 시 파일명/시트명에서 자동 감지)")
    args = parser.parse_args()
    run(args.input, args.card)
