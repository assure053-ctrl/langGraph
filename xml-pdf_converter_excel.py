"""
전자세금계산서(XML/PDF) → 엑셀 합계 변환기 (LangGraph)

지원 포맷:
  - XML: 국세청 표준 전자세금계산서 (네임스페이스 자동 처리)
  - PDF: Gemini 2.5 Flash OCR (스캔·디지털 PDF 모두 지원)

입력:
  단일 파일:  python tax_invoice.py 세금계산서.xml
              python tax_invoice.py 세금계산서.pdf
  폴더:       python tax_invoice.py invoices/   (XML·PDF 혼합 가능)

출력 (입력명_합계.xlsx):
  [합계목록] 시트 — 계산서별 1행 + 마지막 합계행
  [품목_N]   시트 — 각 계산서 품목 상세 (품목 데이터 있는 경우)
"""

# ── 필요 패키지 ───────────────────────────────────────────────
#   pip install openpyxl       # 엑셀(.xlsx) 생성
#   pip install google-genai   # PDF OCR (Gemini 2.5 Flash)
#   pip install python-dotenv  # .env 로드
# XML 파싱: 표준 라이브러리(xml.etree.ElementTree) — 별도 설치 불필요
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from langgraph.graph import END, StateGraph
from google import genai
from google.genai import types


# ══════════════════════════════════════════════════════════════
# 데이터 모델
# ══════════════════════════════════════════════════════════════
@dataclass
class LineItem:
    seq: int        = 0
    date: str       = ""   # 월.일
    name: str       = ""   # 품목명
    spec: str       = ""   # 규격
    qty: str        = ""   # 수량
    unit_price: str = ""   # 단가
    supply_amt: str = ""   # 공급가액
    tax_amt: str    = ""   # 세액
    remark: str     = ""   # 비고


@dataclass
class TaxInvoice:
    source_file:    str = ""
    issue_date:     str = ""   # 작성일자 YYYYMMDD
    approval_no:    str = ""   # 승인번호
    seller_biz_no:  str = ""   # 공급자 사업자번호
    seller_name:    str = ""   # 공급자 상호
    seller_ceo:     str = ""   # 공급자 대표자
    buyer_biz_no:   str = ""   # 공급받는자 사업자번호
    buyer_name:     str = ""   # 공급받는자 상호
    buyer_ceo:      str = ""   # 공급받는자 대표자
    supply_total:   str = ""   # 공급가액 합계
    tax_total:      str = ""   # 세액 합계
    grand_total:    str = ""   # 합계금액
    parse_method:   str = ""   # "xml" | "pdf_ocr"
    items: List[LineItem] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "items"}
        d["items"] = [i.__dict__.copy() for i in self.items]
        return d


# ══════════════════════════════════════════════════════════════
# XML 파서 — 국세청 표준 & 한국어 태그 모두 지원
# ══════════════════════════════════════════════════════════════
def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _child_text(parent: ET.Element, *candidates: str) -> str:
    """부모 하위 전체에서 candidates 태그명 중 하나를 찾아 텍스트 반환."""
    low_cands = [c.lower() for c in candidates]
    for elem in parent.iter():
        if _strip_ns(elem.tag).lower() in low_cands:
            return (elem.text or "").strip()
    return ""


def _get_tax_reg_id(party_elem: ET.Element) -> str:
    """TaxRegistration 하위의 ID를 우선 반환 (국세청 표준 XML 대응)."""
    for e in party_elem.iter():
        if _strip_ns(e.tag).lower() == "taxregistration":
            return _child_text(e, "ID") or ""
    return _child_text(party_elem, "RegistrationID", "TaxRegistrationID", "사업자번호")


def _get_contact_name(party_elem: ET.Element) -> str:
    """SpecifiedContact/NameText → PersonName → 대표자 순으로 반환."""
    for e in party_elem.iter():
        if _strip_ns(e.tag).lower() == "specifiedcontact":
            return _child_text(e, "NameText", "PersonName", "Name") or ""
    return _child_text(party_elem, "PersonName", "대표자", "CEO")


def _parse_xml(path: str) -> TaxInvoice:
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError as e:
        raise ValueError(f"XML 파싱 오류: {e}")

    inv = TaxInvoice(source_file=Path(path).name, parse_method="xml")

    # 전체 요소 플랫 인덱스 (태그명 소문자 → 첫 번째 매칭 요소)
    flat: Dict[str, ET.Element] = {}
    for elem in root.iter():
        key = _strip_ns(elem.tag).lower()
        if key not in flat:
            flat[key] = elem

    def get(*tags: str) -> str:
        for t in tags:
            e = flat.get(t.lower())
            if e is not None and e.text:
                return e.text.strip()
        return ""

    # ── 작성일자 ──────────────────────────────────────────────
    raw_date = get("issuedatetime", "issuedate", "작성일자", "writedate", "IssueDateTime")
    inv.issue_date = raw_date[:8] if len(raw_date) >= 8 else raw_date

    # ── 승인번호: ExchangedDocumentHeader/ID 우선 ─────────────
    for elem in root.iter():
        tag_low = _strip_ns(elem.tag).lower()
        if "exchangeddocument" in tag_low or tag_low in ("document", "header"):
            inv.approval_no = _child_text(elem, "ID", "승인번호", "ApprovalNo")
            break
    if not inv.approval_no:
        inv.approval_no = get("id", "승인번호")

    # ── 공급자 ────────────────────────────────────────────────
    SELLER = ("SellerTradeParty", "SellerParty", "공급자", "Seller")
    for elem in root.iter():
        if _strip_ns(elem.tag).lower() in [s.lower() for s in SELLER]:
            inv.seller_biz_no = _get_tax_reg_id(elem)
            inv.seller_name   = _child_text(elem, "NameText", "Name", "상호")
            inv.seller_ceo    = _get_contact_name(elem)
            break

    # ── 공급받는자 ────────────────────────────────────────────
    BUYER = ("BuyerTradeParty", "BuyerParty", "공급받는자", "Buyer")
    for elem in root.iter():
        if _strip_ns(elem.tag).lower() in [b.lower() for b in BUYER]:
            inv.buyer_biz_no = _get_tax_reg_id(elem)
            inv.buyer_name   = _child_text(elem, "NameText", "Name", "상호")
            inv.buyer_ceo    = _get_contact_name(elem)
            break

    # ── 금액 ──────────────────────────────────────────────────
    inv.supply_total = get("ChargeTotalAmount", "PaymentAmount", "공급가액합계", "공급가액", "SupplyAmount", "TotalAmount")
    inv.tax_total    = get("TaxTotalAmount", "세액합계", "세액", "TaxAmount")
    inv.grand_total  = get("GrandTotalAmount", "합계금액", "GrandTotal")

    # ── 품목 ──────────────────────────────────────────────────
    ITEM_TAGS = {
        "taxinvoicelineitem",
        "includedsupplychaintradelineitem", "lineitem", "품목", "item",
        "tradelineitem", "invoiceline",
    }
    for elem in root.iter():
        if _strip_ns(elem.tag).lower() in ITEM_TAGS:
            it = LineItem(seq=len(inv.items) + 1)
            it.date       = _child_text(elem, "PurchaseExpiryDateTime", "OccurrenceDateTime", "일자", "Date")
            it.name       = _child_text(elem, "ItemNameText", "Name", "품목명", "품목", "ProductName", "ItemName")
            it.spec       = _child_text(elem, "InformationText", "Description", "규격", "Spec")
            it.qty        = _child_text(elem, "ChargeQuantity", "BilledQuantity", "수량", "Quantity")
            it.unit_price = _child_text(elem, "UnitPriceBasisAmount", "단가", "UnitPrice", "Price")
            it.supply_amt = _child_text(elem, "ChargeAmount", "LineTotalAmount", "공급가액", "SupplyAmount", "Amount")
            it.tax_amt    = _child_text(elem, "TaxAmount", "세액", "Tax")
            it.remark     = _child_text(elem, "Remark", "비고", "Note", "Comment")
            inv.items.append(it)

    return inv


# ══════════════════════════════════════════════════════════════
# PDF 파서 — Gemini OCR
# ══════════════════════════════════════════════════════════════
_PDF_PROMPT = """\
이 문서는 한국 전자세금계산서(또는 세금계산서)입니다.
아래 JSON 스키마 형식으로만 응답해주세요. 다른 설명은 불필요합니다.

```json
{
  "issue_date": "YYYYMMDD",
  "approval_no": "승인번호 (없으면 빈 문자열)",
  "seller_biz_no": "000-00-00000",
  "seller_name": "공급자 상호",
  "seller_ceo": "공급자 대표자",
  "buyer_biz_no": "000-00-00000",
  "buyer_name": "공급받는자 상호",
  "buyer_ceo": "공급받는자 대표자",
  "supply_total": 0,
  "tax_total": 0,
  "grand_total": 0,
  "items": [
    {
      "seq": 1,
      "date": "월.일 (예: 01.15)",
      "name": "품목명",
      "spec": "규격",
      "qty": "수량",
      "unit_price": 0,
      "supply_amt": 0,
      "tax_amt": 0,
      "remark": "비고"
    }
  ]
}
```

규칙:
- 숫자 필드(supply_total, tax_total, grand_total, unit_price, supply_amt, tax_amt)는 콤마 없는 정수로
- 판독 불가 항목은 빈 문자열 또는 0
- JSON 코드블록만 출력
"""


def _parse_pdf(path: str) -> TaxInvoice:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY 없음 — .env 파일을 확인하세요")

    client = genai.Client(api_key=api_key)
    print("   Gemini 분석 중...", flush=True)

    pdf_bytes = Path(path).read_bytes()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Content(parts=[
                types.Part(text=_PDF_PROMPT),
                types.Part(inline_data=types.Blob(mime_type="application/pdf", data=pdf_bytes)),
            ])
        ],
        config=types.GenerateContentConfig(temperature=0),
    )

    raw = response.text or ""
    m = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
    data = json.loads(m.group(1) if m else raw.strip())

    inv = TaxInvoice(
        source_file   = Path(path).name,
        parse_method  = "pdf_ocr",
        issue_date    = str(data.get("issue_date", "")),
        approval_no   = str(data.get("approval_no", "")),
        seller_biz_no = str(data.get("seller_biz_no", "")),
        seller_name   = str(data.get("seller_name", "")),
        seller_ceo    = str(data.get("seller_ceo", "")),
        buyer_biz_no  = str(data.get("buyer_biz_no", "")),
        buyer_name    = str(data.get("buyer_name", "")),
        buyer_ceo     = str(data.get("buyer_ceo", "")),
        supply_total  = str(data.get("supply_total", 0)),
        tax_total     = str(data.get("tax_total", 0)),
        grand_total   = str(data.get("grand_total", 0)),
    )
    for d in data.get("items", []):
        inv.items.append(LineItem(
            seq        = d.get("seq", len(inv.items) + 1),
            date       = str(d.get("date", "")),
            name       = str(d.get("name", "")),
            spec       = str(d.get("spec", "")),
            qty        = str(d.get("qty", "")),
            unit_price = str(d.get("unit_price", "")),
            supply_amt = str(d.get("supply_amt", "")),
            tax_amt    = str(d.get("tax_amt", "")),
            remark     = str(d.get("remark", "")),
        ))
    return inv


# ══════════════════════════════════════════════════════════════
# LangGraph State
# ══════════════════════════════════════════════════════════════
class InvoiceState(TypedDict):
    input_path: str
    files: List[str]
    invoices: List[Dict[str, Any]]
    error: Optional[str]


# ══════════════════════════════════════════════════════════════
# Node 0: 파일 스캔
# ══════════════════════════════════════════════════════════════
def scan_node(state: InvoiceState) -> dict:
    print("\n📂 [Node 0] 파일 스캔 중...", flush=True)
    p = Path(state["input_path"])

    if p.is_file():
        files = [str(p)]
    elif p.is_dir():
        files = sorted(
            str(f) for f in p.rglob("*")
            if f.suffix.lower() in (".xml", ".pdf") and not f.name.startswith(".")
        )
    else:
        return {"error": f"경로를 찾을 수 없음: {p}"}

    if not files:
        return {"error": "처리할 XML/PDF 파일이 없습니다"}

    for f in files:
        ext = Path(f).suffix.upper()
        print(f"   [{ext}] {Path(f).name}")
    print(f"   → 총 {len(files)}개")
    return {"files": files}


# ══════════════════════════════════════════════════════════════
# Node 1: 파싱
# ══════════════════════════════════════════════════════════════
def parse_node(state: InvoiceState) -> dict:
    invoices: list[dict] = []
    failed: list[str] = []

    for path in state.get("files", []):
        ext = Path(path).suffix.lower()
        print(f"\n📄 [Node 1] {Path(path).name}", flush=True)
        try:
            if ext == ".xml":
                inv = _parse_xml(path)
            elif ext == ".pdf":
                inv = _parse_pdf(path)
            else:
                continue

            print(f"   공급자: {inv.seller_name or '(미확인)'}")
            print(f"   공급받는자: {inv.buyer_name or '(미확인)'}")
            print(f"   합계금액: {int(inv.grand_total or 0):,}원  "
                  f"(공급가액 {int(inv.supply_total or 0):,} + 세액 {int(inv.tax_total or 0):,})")
            invoices.append(inv.to_dict())

        except Exception as e:
            msg = f"{Path(path).name}: {e}"
            print(f"   ⚠️ 파싱 실패 — {msg}")
            failed.append(msg)

    if not invoices:
        return {"error": "파싱된 계산서 없음\n" + "\n".join(failed)}

    if failed:
        print(f"\n⚠️ 실패 {len(failed)}건: {'; '.join(failed)}")

    return {"invoices": invoices}


# ══════════════════════════════════════════════════════════════
# Node 2: 엑셀 저장
# ══════════════════════════════════════════════════════════════
def _to_num(v: Any) -> int:
    try:
        return int(re.sub(r"[^\d]", "", str(v)))
    except Exception:
        return 0


def _style_header(cell, fill_color: str = "1F5C9B") -> None:
    cell.fill = PatternFill("solid", fgColor=fill_color)
    cell.font = Font(bold=True, color="FFFFFF", size=10)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = _BORDER


def _style_cell(cell, is_num: bool = False, alt: bool = False) -> None:
    if alt:
        cell.fill = PatternFill("solid", fgColor="EEF4FB")
    cell.border = _BORDER
    if is_num:
        cell.alignment = Alignment(horizontal="right", vertical="center")
        cell.number_format = "#,##0"
    else:
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)


_BORDER = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"), bottom=Side(style="thin"),
)


def save_node(state: InvoiceState) -> dict:
    if state.get("error"):
        return state

    invoices = state["invoices"]
    inp = Path(state["input_path"])
    out = (inp / "tax_invoices_합계.xlsx") if inp.is_dir() else inp.with_name(inp.stem + "_합계.xlsx")

    wb = Workbook()
    wb.remove(wb.active)

    print("\n💾 [Node 2] 엑셀 생성 중...", flush=True)

    # ────────────────────────────────────────────────────────
    # [합계목록] 시트
    # ────────────────────────────────────────────────────────
    ws = wb.create_sheet("합계목록")
    COLS = [
        ("순번",             5),
        ("작성일자",         12),
        ("승인번호",         20),
        ("공급자\n사업자번호", 15),
        ("공급자\n상호",     16),
        ("공급자\n대표자",   10),
        ("공급받는자\n사업자번호", 15),
        ("공급받는자\n상호", 16),
        ("공급받는자\n대표자", 10),
        ("공급가액",         14),
        ("세액",             12),
        ("합계금액",         14),
        ("출처파일",         22),
        ("파싱",              7),
    ]
    for col, (name, width) in enumerate(COLS, 1):
        c = ws.cell(row=1, column=col, value=name)
        _style_header(c)
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "A2"

    supply_sum = tax_sum = grand_sum = 0

    for ri, inv in enumerate(invoices, 2):
        alt = (ri % 2 == 0)
        s = _to_num(inv.get("supply_total"))
        t = _to_num(inv.get("tax_total"))
        g = _to_num(inv.get("grand_total"))
        supply_sum += s; tax_sum += t; grand_sum += g

        row_data = [
            (ri - 1,                          False),
            (inv.get("issue_date", ""),        False),
            (inv.get("approval_no", ""),       False),
            (inv.get("seller_biz_no", ""),     False),
            (inv.get("seller_name", ""),       False),
            (inv.get("seller_ceo", ""),        False),
            (inv.get("buyer_biz_no", ""),      False),
            (inv.get("buyer_name", ""),        False),
            (inv.get("buyer_ceo", ""),         False),
            (s,                                True),
            (t,                                True),
            (g,                                True),
            (inv.get("source_file", ""),       False),
            (inv.get("parse_method", ""),      False),
        ]
        for col, (val, is_num) in enumerate(row_data, 1):
            c = ws.cell(row=ri, column=col, value=val)
            _style_cell(c, is_num=is_num, alt=alt)

    # 합계 행
    tr = len(invoices) + 2
    GOLD = "FFC000"
    for col in range(1, len(COLS) + 1):
        c = ws.cell(row=tr, column=col)
        c.fill = PatternFill("solid", fgColor=GOLD)
        c.border = _BORDER
    ws.cell(row=tr, column=1, value="합계").font = Font(bold=True, size=11)
    ws.cell(row=tr, column=1).alignment = Alignment(horizontal="center", vertical="center")

    for col, val in [(10, supply_sum), (11, tax_sum), (12, grand_sum)]:
        c = ws.cell(row=tr, column=col, value=val)
        c.fill = PatternFill("solid", fgColor=GOLD)
        c.font = Font(bold=True, size=11)
        c.border = _BORDER
        c.alignment = Alignment(horizontal="right", vertical="center")
        c.number_format = "#,##0"

    print(f"   합계 — 공급가액: {supply_sum:,}  세액: {tax_sum:,}  합계금액: {grand_sum:,}")

    # ────────────────────────────────────────────────────────
    # [품목_N] 시트 (품목 있는 계산서만)
    # ────────────────────────────────────────────────────────
    ITEM_COLS = [
        ("순번",   4), ("월.일",  7), ("품목명", 18), ("규격",  10),
        ("수량",   6), ("단가",  13), ("공급가액", 13), ("세액", 11), ("비고", 14),
    ]
    for idx, inv in enumerate(invoices, 1):
        items = inv.get("items", [])
        if not items:
            continue

        ws2 = wb.create_sheet(f"품목_{idx}"[:31])

        # 상단 정보 바
        ws2.merge_cells(start_row=1, start_column=1, end_row=1, end_column=9)
        info = ws2.cell(row=1, column=1,
            value=(f"[{idx}] {inv.get('seller_name','')} → {inv.get('buyer_name','')} "
                   f"  작성일: {inv.get('issue_date','')}  "
                   f"합계금액: {_to_num(inv.get('grand_total')):,}원"))
        info.fill = PatternFill("solid", fgColor="1F5C9B")
        info.font = Font(bold=True, color="FFFFFF", size=11)
        info.alignment = Alignment(horizontal="left", vertical="center")
        ws2.row_dimensions[1].height = 20

        for col, (name, width) in enumerate(ITEM_COLS, 1):
            c = ws2.cell(row=2, column=col, value=name)
            _style_header(c)
            ws2.column_dimensions[get_column_letter(col)].width = width
        ws2.row_dimensions[2].height = 22
        ws2.freeze_panes = "A3"

        for ri, it in enumerate(items, 3):
            alt = (ri % 2 != 0)
            row_data = [
                (it.get("seq", ri - 2),          False),
                (it.get("date", ""),              False),
                (it.get("name", ""),              False),
                (it.get("spec", ""),              False),
                (_to_num(it.get("qty")) or it.get("qty", ""),          False),
                (_to_num(it.get("unit_price")) or it.get("unit_price",""), True),
                (_to_num(it.get("supply_amt")) or it.get("supply_amt",""), True),
                (_to_num(it.get("tax_amt"))    or it.get("tax_amt",""),    True),
                (it.get("remark", ""),            False),
            ]
            for col, (val, is_num) in enumerate(row_data, 1):
                c = ws2.cell(row=ri, column=col, value=val)
                _style_cell(c, is_num=is_num, alt=alt)

        print(f"   시트 '품목_{idx}': {len(items)}개 품목")

    wb.save(str(out))
    print(f"\n✅ 저장 완료: {out}")
    return state


# ══════════════════════════════════════════════════════════════
# LangGraph 조립
# ══════════════════════════════════════════════════════════════
_wf = StateGraph(InvoiceState)
_wf.add_node("scan",  scan_node)
_wf.add_node("parse", parse_node)
_wf.add_node("save",  save_node)

_wf.set_entry_point("scan")
_wf.add_edge("scan",  "parse")
_wf.add_edge("parse", "save")
_wf.add_edge("save",  END)
app = _wf.compile()


# ══════════════════════════════════════════════════════════════
# 실행부
# ══════════════════════════════════════════════════════════════
def run(input_path: str) -> None:
    p = Path(input_path)
    if not p.exists():
        print(f"❌ 경로 없음: {input_path}")
        sys.exit(1)

    t0 = datetime.now()
    print(f"🚀 전자세금계산서 변환 시작: {t0:%Y-%m-%d %H:%M:%S}")
    print(f"   입력: {p.resolve()}")

    state = app.invoke({"input_path": str(p.resolve())})

    if state.get("error"):
        print(f"\n❌ 오류: {state['error']}")
        sys.exit(1)

    print(f"   소요시간: {datetime.now() - t0}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="전자세금계산서(XML/PDF) → 엑셀 합계 변환기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "예시:\n"
            "  python tax_invoice.py 세금계산서.xml\n"
            "  python tax_invoice.py 세금계산서.pdf\n"
            "  python tax_invoice.py invoices/          # 폴더 일괄 변환\n"
        ),
    )
    parser.add_argument("input", help="XML/PDF 파일 또는 폴더 경로")
    args = parser.parse_args()
    run(args.input)
