"""
구조화된 JSON → PPTX / XLSX / TXT 파일 렌더러

LLM(에이전트)이 JSON 구조를 만들고, 이 스크립트는 파일만 생성한다.

사용법:
  python convert.py --format pptx --structure structure.json --output output.pptx
  python convert.py --format xlsx --structure structure.json --output output.xlsx
  python convert.py --format txt  --input input.txt          --output output.txt

PPTX JSON 형식:
  [
    {"type": "title", "title": "메인 제목", "subtitle": "부제목"},
    {"type": "slide", "title": "슬라이드 제목", "bullets": ["내용1", "내용2"]},
    ...
  ]

XLSX JSON 형식:
  {
    "title": "시트 제목",
    "headers": ["컬럼1", "컬럼2", "컬럼3"],
    "rows": [["값1", "값2", "값3"], ...]
  }
"""
import argparse
import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


# ── PPTX 생성 ─────────────────────────────────────────────
def _make_pptx(slides_data: list, output_path: str) -> None:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    for item in slides_data:
        if item.get("type") == "title":
            slide = prs.slides.add_slide(prs.slide_layouts[0])  # Title Slide
            slide.shapes.title.text = item.get("title", "")
            slide.placeholders[1].text = item.get("subtitle", "")
            for para in slide.shapes.title.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(40)
                    run.font.bold = True
        else:
            slide = prs.slides.add_slide(prs.slide_layouts[1])  # Title and Content
            slide.shapes.title.text = item.get("title", "")
            tf = slide.placeholders[1].text_frame
            tf.clear()
            for i, bullet in enumerate(item.get("bullets", [])):
                if i == 0:
                    tf.text = bullet
                    p = tf.paragraphs[0]
                else:
                    p = tf.add_paragraph()
                    p.text = bullet
                p.level = 0
                for run in p.runs:
                    run.font.size = Pt(20)

    prs.save(output_path)
    print(f"   → {len(slides_data)}개 슬라이드 생성")


# ── XLSX 생성 ─────────────────────────────────────────────
def _make_xlsx(data: dict, output_path: str) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = data.get("title", "Sheet1")[:31]

    headers = data.get("headers", [])
    rows    = data.get("rows", [])

    # 헤더 행 (파란 배경, 흰 글씨)
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.fill = PatternFill("solid", fgColor="4472C4")
        cell.font = Font(bold=True, color="FFFFFF", size=12)
        cell.alignment = Alignment(horizontal="center", vertical="center")

    # 데이터 행
    for row_idx, row in enumerate(rows, 2):
        for col_idx, val in enumerate(row, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.alignment = Alignment(vertical="center")
            if row_idx % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="DCE6F1")

    # 열 너비 자동 조정 (최대 50)
    for col in range(1, len(headers) + 1):
        max_len = max(
            (len(str(c.value or "")) for row in ws.iter_rows(min_col=col, max_col=col) for c in row),
            default=10,
        )
        ws.column_dimensions[get_column_letter(col)].width = min(max_len + 4, 50)

    ws.row_dimensions[1].height = 22
    wb.save(output_path)
    print(f"   → {len(rows)}행 × {len(headers)}열 생성")


# ── TXT 생성 ──────────────────────────────────────────────
def _make_txt(input_path: str, output_path: str) -> None:
    text = Path(input_path).read_text(encoding="utf-8")
    Path(output_path).write_text(text, encoding="utf-8")
    print(f"   → {len(text)}자 저장")


# ── 메인 ──────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="JSON → 파일 렌더러")
    parser.add_argument("--format",    required=True, choices=["pptx", "xlsx", "txt"])
    parser.add_argument("--structure", help="JSON 구조 파일 경로 (pptx/xlsx)")
    parser.add_argument("--input",     help="원본 텍스트 파일 경로 (txt)")
    parser.add_argument("--output",    required=True, help="출력 파일 경로")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fmt = args.format

    print(f"🎯 형식: {fmt.upper()}  →  {args.output}")

    if fmt == "txt":
        if not args.input:
            print("❌ --input 필요 (txt 형식)")
            sys.exit(1)
        _make_txt(args.input, args.output)

    else:
        if not args.structure:
            print("❌ --structure 필요 (pptx/xlsx 형식)")
            sys.exit(1)
        structure_path = Path(args.structure)
        if not structure_path.exists():
            print(f"❌ 구조 파일 없음: {args.structure}")
            sys.exit(1)
        data = json.loads(structure_path.read_text(encoding="utf-8"))
        if fmt == "pptx":
            _make_pptx(data, args.output)
        elif fmt == "xlsx":
            _make_xlsx(data, args.output)

    size_kb = Path(args.output).stat().st_size // 1024
    print(f"✅ 완료: {args.output}  ({size_kb}KB)")


if __name__ == "__main__":
    main()
