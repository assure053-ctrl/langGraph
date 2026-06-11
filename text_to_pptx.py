"""
텍스트 파일 → 디자인 입혀진 PowerPoint(.pptx) 생성기 (LangGraph + Gemini)

PPTAgent (https://github.com/icip-cas/PPTAgent) 핵심 아이디어 차용:
  - 참조 템플릿 PPTX 분석 → 슬라이드 레이아웃·색상·폰트 추출
  - LLM이 텍스트 → 슬라이드 outline JSON 생성 (레이아웃 선택 포함)
  - 분석된 템플릿 위에 슬라이드 빌드

흐름:
  Node 0 · load_node     — 입력 텍스트 + 템플릿 PPTX 로드
  Node 1 · analyze_node  — 템플릿 슬라이드 레이아웃·테마 분석
  Node 2 · outline_node  — Gemini로 outline JSON 생성 (제목/부제/레이아웃/불릿)
  Node 3 · build_node    — python-pptx로 슬라이드 빌드 (선택 레이아웃 적용)
  Node 4 · save_node     — 검증·저장

사용법:
  python text_to_pptx.py 발표내용.txt
  python text_to_pptx.py 발표내용.txt --template 회사양식.pptx
  python text_to_pptx.py 발표내용.txt --output 결과.pptx --slides 8
"""

# ── 필요 패키지 ───────────────────────────────────────────────
#   pip install python-pptx     # PPTX 읽기·빌드
#   pip install google-genai    # Gemini API (텍스트 → outline JSON)
#   pip install python-dotenv   # .env 로드
#   pip install langgraph       # 워크플로우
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

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn as _oxml_qn
from pptx.util import Inches, Pt
from langgraph.graph import END, StateGraph
from google import genai
from google.genai import types


# ══════════════════════════════════════════════════════════════
# 설정
# ══════════════════════════════════════════════════════════════
GEMINI_MODEL          = "gemini-2.5-flash"
TARGET_SLIDES_DEFAULT = 8        # CLI --slides 미지정 시
MAX_INPUT_CHARS       = 12_000   # Gemini 컨텍스트 보호용 텍스트 절단


# ══════════════════════════════════════════════════════════════
# 디자인 테마 — 템플릿이 없을 때 자동 적용 (Modern Corporate Blue)
# ══════════════════════════════════════════════════════════════
THEME = {
    "primary":      RGBColor(0x1F, 0x5C, 0x9B),  # 제목 — 진한 파랑
    "accent":       RGBColor(0xFF, 0xC0, 0x00),  # 액센트 바 — 골드
    "text":         RGBColor(0x33, 0x33, 0x33),  # 본문 — 진한 회색
    "subtitle":     RGBColor(0x55, 0x6B, 0x82),  # 부제 — 차분한 회청
    "bg":           RGBColor(0xFA, 0xFB, 0xFC),  # 슬라이드 배경
    "footer_band":  RGBColor(0xE6, 0xEC, 0xF3),  # 하단 가로 바
    "title_font":   "맑은 고딕",
    "body_font":    "맑은 고딕",
    "title_size":          Pt(30),
    "title_slide_size":    Pt(40),
    "subtitle_size":       Pt(20),
    "body_size":           Pt(18),
    "footer_size":         Pt(10),
}


# ══════════════════════════════════════════════════════════════
# LangGraph State
# ══════════════════════════════════════════════════════════════
class State(TypedDict, total=False):
    text_input_path: str
    template_path:   str
    output_path:     str
    target_slides:   int
    raw_text:        str
    template_info:   Dict[str, Any]
    outline:         Dict[str, Any]
    pptx_path:       str
    error:           str


# ══════════════════════════════════════════════════════════════
# Node 0 — 입력 로드
# ══════════════════════════════════════════════════════════════
def load_node(state: State) -> dict:
    print("\n📂 [Node 0] 입력 파일 로드…", flush=True)
    tp = Path(state["text_input_path"])
    if not tp.exists():
        return {"error": f"텍스트 파일 없음: {tp}"}

    try:
        raw_text = tp.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw_text = tp.read_text(encoding="cp949")

    print(f"   텍스트: {tp.name}  ({len(raw_text):,}자)", flush=True)

    template = state.get("template_path") or ""
    if template:
        if not Path(template).exists():
            return {"error": f"템플릿 PPTX 없음: {template}"}
        print(f"   템플릿: {Path(template).name}", flush=True)
    else:
        print(f"   템플릿: (기본 — python-pptx 내장)", flush=True)

    return {"raw_text": raw_text}


# ══════════════════════════════════════════════════════════════
# Node 1 — 템플릿 분석
# ══════════════════════════════════════════════════════════════
def _ph_type_name(ph) -> str:
    t = ph.placeholder_format.type
    if t is None:
        return f"idx{ph.placeholder_format.idx}"
    return str(t).split(".")[-1].split(" ")[0]


def analyze_node(state: State) -> dict:
    if state.get("error"):
        return state
    print("\n🎨 [Node 1] 템플릿 분석 (레이아웃·테마)…", flush=True)

    template = state.get("template_path") or ""
    prs = Presentation(template) if template else Presentation()

    layouts: List[Dict[str, Any]] = []
    for idx, layout in enumerate(prs.slide_layouts):
        ph_types = [_ph_type_name(ph) for ph in layout.placeholders]
        layouts.append({
            "index":        idx,
            "name":         layout.name,
            "placeholders": ph_types,
        })

    # 마스터에서 기본 폰트 정보 (있으면)
    theme_fonts: Dict[str, str] = {}
    try:
        for shape in prs.slide_master.shapes:
            if not shape.has_text_frame:
                continue
            for para in shape.text_frame.paragraphs:
                for run in para.runs:
                    if run.font.name and "master" not in theme_fonts:
                        theme_fonts["master"] = run.font.name
                        break
    except Exception:
        pass

    width_in  = prs.slide_width  / 914400
    height_in = prs.slide_height / 914400

    info = {
        "layouts":         layouts,
        "theme_fonts":     theme_fonts,
        "slide_width_in":  round(width_in, 2),
        "slide_height_in": round(height_in, 2),
        "existing_slides": len(prs.slides),
    }

    print(f"   레이아웃 {len(layouts)}개:", flush=True)
    for L in layouts:
        ph_str = ", ".join(L["placeholders"]) if L["placeholders"] else "(없음)"
        print(f"      [{L['index']}] {L['name'][:24]:24}  ph: {ph_str}", flush=True)
    if theme_fonts:
        print(f"   기본 폰트: {theme_fonts}", flush=True)
    print(f"   슬라이드 크기: {width_in:.1f}\" × {height_in:.1f}\"", flush=True)
    print(f"   기존 슬라이드: {info['existing_slides']}장 (빌드 시 제거됨)", flush=True)

    return {"template_info": info}


# ══════════════════════════════════════════════════════════════
# Node 2 — Gemini로 outline JSON 생성
# ══════════════════════════════════════════════════════════════
_OUTLINE_PROMPT = """\
다음 텍스트를 분석해 PowerPoint 슬라이드 outline을 JSON으로 만들어 주세요.

[목표]
- 총 {target_slides}장 슬라이드 (±1 허용)
- 첫 슬라이드는 표지(제목 슬라이드), 마지막은 마무리/감사
- 중간 슬라이드는 핵심 메시지 위주로 구성

[사용 가능한 레이아웃 — 각 슬라이드마다 layout_index 정수로 선택]
{layouts}

[레이아웃 선택 가이드]
- 표지(첫 장): placeholders에 'CENTER_TITLE' 또는 'TITLE'+'SUBTITLE' 있는 것
- 본문(불릿 있는 장): 'TITLE' + 'BODY' 또는 'OBJECT' 있는 것
- 구역 머리글/강조: TITLE만 있는 큰 레이아웃
- 두 컬럼 비교: TITLE + 두 개의 BODY/OBJECT 있는 것

[출력 형식 — 반드시 ```json 코드블록만, 다른 설명·문구 금지]
```json
{{
  "title":    "전체 발표 제목 (30자 이내)",
  "subtitle": "부제목 (선택, 50자 이내)",
  "slides": [
    {{
      "layout_index": 0,
      "title":    "슬라이드 제목 (30자 이내)",
      "subtitle": "부제 (선택, 표지 슬라이드 등에서 사용)",
      "content":  ["불릿1 (25자 이내)", "불릿2", "불릿3"]
    }}
  ]
}}
```

[제약]
- 불릿은 슬라이드당 3~5개
- 빈 슬라이드 금지
- 한국어 원문이면 한국어로, 영어 원문이면 영어로 작성

[변환할 원본 텍스트]
{text}
"""


def _extract_json(raw: str) -> Optional[dict]:
    m = re.search(r"```json\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # 백업: 첫 { … 마지막 }
    m2 = re.search(r"(\{.*\})", raw, re.DOTALL)
    if m2:
        try:
            return json.loads(m2.group(1))
        except json.JSONDecodeError:
            pass
    return None


def outline_node(state: State) -> dict:
    if state.get("error"):
        return state
    print("\n🧠 [Node 2] Gemini로 슬라이드 outline 생성…", flush=True)

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return {"error": "GOOGLE_API_KEY 없음 — .env 파일 확인"}

    info = state["template_info"]
    layouts_str = "\n".join(
        f"  [{L['index']}] {L['name']}  (placeholders: {', '.join(L['placeholders']) or '없음'})"
        for L in info["layouts"]
    )
    target_slides = state.get("target_slides") or TARGET_SLIDES_DEFAULT

    text = state["raw_text"]
    if len(text) > MAX_INPUT_CHARS:
        print(f"   ⚠️ 텍스트가 {len(text):,}자 → {MAX_INPUT_CHARS:,}자로 절단", flush=True)
        text = text[:MAX_INPUT_CHARS] + "\n[…절단됨…]"

    prompt = _OUTLINE_PROMPT.format(
        target_slides=target_slides,
        layouts=layouts_str,
        text=text,
    )

    client = genai.Client(api_key=api_key)
    print(f"   Gemini 호출 중… (model={GEMINI_MODEL}, 목표 슬라이드 {target_slides}장)", flush=True)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )

    data = _extract_json(response.text or "")
    if not data:
        return {"error": f"outline JSON 파싱 실패\n응답: {(response.text or '')[:500]}"}

    slides = data.get("slides", [])
    if not slides:
        return {"error": "outline.slides 가 비어있음"}

    print(f"   outline 완성: 슬라이드 {len(slides)}장", flush=True)
    print(f"   📌 전체 제목: {data.get('title', '')}", flush=True)
    for i, s in enumerate(slides, 1):
        title = (s.get("title") or "")[:40]
        n_bul = len(s.get("content") or [])
        print(f"      [{i:>2}] layout={s.get('layout_index')}  {title:40}  (불릿 {n_bul}개)", flush=True)

    return {"outline": data}


# ══════════════════════════════════════════════════════════════
# Node 3 — python-pptx로 슬라이드 빌드
# ══════════════════════════════════════════════════════════════
import copy as _copy
from lxml import etree as _etree

_TITLE_PH    = (PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE)
_SUBTITLE_PH = (PP_PLACEHOLDER.SUBTITLE,)
_BODY_PH     = (PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT)
# 텍스트 입력 대상에서 제외할 placeholder 타입
_SKIP_PH     = {
    PP_PLACEHOLDER.PICTURE, PP_PLACEHOLDER.CHART, PP_PLACEHOLDER.TABLE,
    PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER,
}


def _ph_clear_set(ph, text: str) -> None:
    """placeholder 기존 텍스트 완전 초기화 후 새 텍스트 설정."""
    if not ph.has_text_frame or text is None:
        return
    ph.text_frame.text = str(text)


def _ph_clear_set_bullets(ph, bullets: List[str]) -> None:
    """placeholder 기존 텍스트 완전 초기화 후 불릿 목록 설정."""
    if not ph.has_text_frame or not bullets:
        return
    tf = ph.text_frame
    tf.text = str(bullets[0])
    for b in bullets[1:]:
        if b:
            p = tf.add_paragraph()
            p.text = str(b)


def _fill_slide_data(slide, sl_data: dict, w_in: float, h_in: float) -> None:
    """슬라이드 placeholders에 outline 데이터 채우기."""
    title    = sl_data.get("title", "")
    subtitle = sl_data.get("subtitle", "")
    bullets  = sl_data.get("content", []) or []
    title_done = subtitle_done = body_done = False

    for ph in sorted(slide.placeholders, key=lambda p: p.placeholder_format.idx):
        t   = ph.placeholder_format.type
        idx = ph.placeholder_format.idx
        if not ph.has_text_frame or t in _SKIP_PH:
            continue
        if not title_done and (idx == 0 or t in _TITLE_PH):
            _ph_clear_set(ph, title)
            title_done = True
        elif not subtitle_done and t in _SUBTITLE_PH:
            _ph_clear_set(ph, subtitle or "")
            subtitle_done = True
        elif not body_done and t in _BODY_PH:
            _ph_clear_set_bullets(ph, bullets)
            body_done = True

    # BODY 타입 못 찾은 경우: idx > 0이고 skip 아닌 첫 번째 placeholder에 시도
    if not body_done and bullets:
        for ph in sorted(slide.placeholders, key=lambda p: p.placeholder_format.idx):
            t   = ph.placeholder_format.type
            idx = ph.placeholder_format.idx
            if idx > 0 and ph.has_text_frame and t not in _SKIP_PH and t not in _TITLE_PH:
                _ph_clear_set_bullets(ph, bullets)
                body_done = True
                break

    # 최종 fallback: textbox 추가
    if not body_done and bullets:
        try:
            txb = slide.shapes.add_textbox(
                Inches(0.6), Inches(1.9),
                Inches(w_in - 1.2), Inches(h_in - 2.8),
            )
            tf = txb.text_frame
            tf.word_wrap = True
            tf.text = str(bullets[0])
            for b in bullets[1:]:
                if b:
                    p = tf.add_paragraph()
                    p.text = "• " + str(b)
        except Exception:
            pass


def _clone_slide(prs, src_idx: int):
    """기존 슬라이드를 복제해 맨 뒤에 추가 (디자인·배경 포함)."""
    src = prs.slides[src_idx]
    layout = src.slide_layout
    new_slide = prs.slides.add_slide(layout)

    # spTree 교체: src의 shape tree를 통째로 복사
    src_sp = src.shapes._spTree
    dst_sp = new_slide.shapes._spTree
    for child in list(dst_sp)[2:]:       # 기본 placeholder 제거
        dst_sp.remove(child)
    for child in list(src_sp)[2:]:       # src shapes 복사
        dst_sp.append(_copy.deepcopy(child))

    # 슬라이드 배경 복사
    try:
        src_bg = src.background.fill
        if src_bg.type is not None:
            new_slide.background.fill._fill = _copy.deepcopy(src_bg._fill)
    except Exception:
        pass

    return new_slide


def build_node(state: State) -> dict:
    if state.get("error"):
        return state
    print("\n🛠️  [Node 3] 슬라이드 빌드 중…", flush=True)

    template = state.get("template_path") or ""
    prs      = Presentation(template) if template else Presentation()
    outline_slides = state["outline"]["slides"]
    w_in = prs.slide_width  / 914400
    h_in = prs.slide_height / 914400

    if template:
        # ── 템플릿 모드: 기존 슬라이드 디자인 유지, 텍스트만 교체 ──
        existing = list(prs.slides)
        n_ex     = len(existing)
        n_need   = len(outline_slides)

        # 기존 슬라이드에 텍스트 채우기
        for i, sl_data in enumerate(outline_slides[:n_ex]):
            _fill_slide_data(existing[i], sl_data, w_in, h_in)
            print(f"   [{i+1:>2}] '{sl_data.get('title','')[:30]}'  (템플릿 슬라이드 재사용)", flush=True)

        # 슬라이드 부족 → 마지막 content 슬라이드 복제
        if n_need > n_ex:
            clone_src = min(1, n_ex - 1)
            for j in range(n_ex, n_need):
                new_slide = _clone_slide(prs, clone_src)
                _fill_slide_data(new_slide, outline_slides[j], w_in, h_in)
                print(f"   [{j+1:>2}] '{outline_slides[j].get('title','')[:30]}'  (슬라이드 복제)", flush=True)

        # 슬라이드 초과 → 뒤에서부터 제거
        elif n_need < n_ex:
            sld_id_lst = prs.slides._sldIdLst
            for sld_id in list(sld_id_lst)[n_need:]:
                rId = sld_id.get(_oxml_qn("r:id"))
                try:
                    prs.part.drop_rel(rId)
                except Exception:
                    pass
                sld_id_lst.remove(sld_id)
            print(f"   초과 슬라이드 {n_ex - n_need}장 제거", flush=True)

    else:
        # ── 기본 모드: 빈 프레젠테이션에 슬라이드 빌드 ──
        layouts   = prs.slide_layouts
        n_layouts = len(layouts)
        for i, sl in enumerate(outline_slides, 1):
            layout_idx = sl.get("layout_index", 1)
            try:
                layout_idx = int(layout_idx)
            except (TypeError, ValueError):
                layout_idx = 1
            layout_idx = max(0, min(layout_idx, n_layouts - 1))
            slide = prs.slides.add_slide(layouts[layout_idx])
            _fill_slide_data(slide, sl, w_in, h_in)
            print(f"   [{i:>2}] '{sl.get('title','')[:30]}'  → layout {layout_idx}", flush=True)

    out = state.get("output_path") or ""
    if not out:
        out = str(Path(state["text_input_path"]).with_suffix(".pptx"))

    prs.save(out)
    print(f"   ✅ {len(outline_slides)}장 빌드 완료 → {out}", flush=True)
    return {"pptx_path": out}


# ══════════════════════════════════════════════════════════════
# 디자인 헬퍼
# ══════════════════════════════════════════════════════════════
def _style_text_frame(tf, *, font_name=None, size=None, color=None, bold=None) -> None:
    """text_frame 내 모든 run에 폰트/크기/색/굵게 적용."""
    if tf is None:
        return
    for para in tf.paragraphs:
        for run in para.runs:
            if font_name:
                run.font.name = font_name
            if size is not None:
                run.font.size = size
            if color is not None:
                run.font.color.rgb = color
            if bold is not None:
                run.font.bold = bold


def _set_slide_background(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, x_in, y_in, w_in, h_in, color: RGBColor):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(x_in), Inches(y_in), Inches(w_in), Inches(h_in),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def _add_slide_number(slide, idx, total, slide_w_in, slide_h_in) -> None:
    tx = slide.shapes.add_textbox(
        Inches(slide_w_in - 1.3), Inches(slide_h_in - 0.42),
        Inches(1.1), Inches(0.3),
    )
    tf = tx.text_frame
    tf.text = f"{idx} / {total}"
    tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
    _style_text_frame(
        tf,
        font_name=THEME["body_font"],
        size=THEME["footer_size"],
        color=THEME["subtitle"],
    )


# ══════════════════════════════════════════════════════════════
# Node 4 — 디자인 적용 (템플릿 없을 때 자동 스타일링)
# ══════════════════════════════════════════════════════════════
def style_node(state: State) -> dict:
    if state.get("error"):
        return state

    has_template = bool(state.get("template_path"))
    if has_template:
        # 템플릿 디자인은 레이아웃이 담당 — 페이지 번호만 추가
        print("\n✨ [Node 4] 사용자 템플릿 사용 — 페이지 번호만 추가", flush=True)
        prs = Presentation(state["pptx_path"])
        w_in = prs.slide_width  / 914400
        h_in = prs.slide_height / 914400
        total = len(prs.slides)
        for i, slide in enumerate(prs.slides, 1):
            if i > 1:
                try:
                    _add_slide_number(slide, i, total, w_in, h_in)
                except Exception:
                    pass
        prs.save(state["pptx_path"])
        print(f"   페이지 번호 추가 완료 ({total}장)", flush=True)
        return state

    print("\n✨ [Node 4] 디자인 적용 (배경·제목색·액센트·페이지번호)…", flush=True)

    prs = Presentation(state["pptx_path"])
    slide_w_in = prs.slide_width  / 914400
    slide_h_in = prs.slide_height / 914400
    total = len(prs.slides)

    for i, slide in enumerate(prs.slides, 1):
        is_title_slide = (i == 1)

        # 1) 배경
        _set_slide_background(slide, THEME["bg"])

        # 2) placeholder 분류
        title_ph = None
        subtitle_ph = None
        body_phs = []
        for ph in slide.placeholders:
            t = ph.placeholder_format.type
            if t in _TITLE_PH and title_ph is None:
                title_ph = ph
            elif t in _SUBTITLE_PH:
                subtitle_ph = ph
            elif t in _BODY_PH:
                body_phs.append(ph)

        # 3) 제목 스타일
        if title_ph and title_ph.has_text_frame:
            _style_text_frame(
                title_ph.text_frame,
                font_name=THEME["title_font"],
                size=(THEME["title_slide_size"] if is_title_slide else THEME["title_size"]),
                color=THEME["primary"],
                bold=True,
            )

        # 4) 부제 스타일
        if subtitle_ph and subtitle_ph.has_text_frame:
            _style_text_frame(
                subtitle_ph.text_frame,
                font_name=THEME["body_font"],
                size=THEME["subtitle_size"],
                color=THEME["subtitle"],
            )

        # 5) 본문 스타일 + 액센트 바
        for body_ph in body_phs:
            if body_ph.has_text_frame:
                _style_text_frame(
                    body_ph.text_frame,
                    font_name=THEME["body_font"],
                    size=THEME["body_size"],
                    color=THEME["text"],
                )

        # 6) 본문 슬라이드: 표지 제외하고 제목 아래 골드 액센트 바
        if not is_title_slide and title_ph is not None:
            try:
                x_in = title_ph.left / 914400
                y_in = (title_ph.top + title_ph.height) / 914400 - 0.02
                _add_rect(slide, x_in, y_in, 2.2, 0.06, THEME["accent"])
            except Exception:
                pass

        # 7) 표지 슬라이드: 왼쪽 컬러 블록 (큰 액센트)
        if is_title_slide:
            try:
                _add_rect(slide, 0, 0, 0.35, slide_h_in, THEME["primary"])
                _add_rect(slide, 0.35, 0, 0.08, slide_h_in, THEME["accent"])
            except Exception:
                pass

        # 8) 하단 푸터 바 + 페이지 번호 (표지 제외)
        if not is_title_slide:
            try:
                _add_rect(slide, 0, slide_h_in - 0.35, slide_w_in, 0.35, THEME["footer_band"])
                _add_slide_number(slide, i, total, slide_w_in, slide_h_in)
            except Exception:
                pass

    prs.save(state["pptx_path"])
    print(f"   {total}장에 디자인 적용 완료", flush=True)
    return state


# ══════════════════════════════════════════════════════════════
# Node 5 — 저장 확인
# ══════════════════════════════════════════════════════════════
def save_node(state: State) -> dict:
    if state.get("error"):
        return state
    p = Path(state["pptx_path"])
    if not p.exists():
        return {"error": f"저장된 파일이 없음: {p}"}
    size_kb = p.stat().st_size / 1024
    print(f"\n💾 [Node 5] 저장 확인  ({size_kb:.1f} KB)", flush=True)
    return state


# ══════════════════════════════════════════════════════════════
# LangGraph 조립
# ══════════════════════════════════════════════════════════════
_wf = StateGraph(State)
_wf.add_node("load",    load_node)
_wf.add_node("analyze", analyze_node)
_wf.add_node("outline", outline_node)
_wf.add_node("build",   build_node)
_wf.add_node("style",   style_node)
_wf.add_node("save",    save_node)

_wf.set_entry_point("load")
_wf.add_edge("load",    "analyze")
_wf.add_edge("analyze", "outline")
_wf.add_edge("outline", "build")
_wf.add_edge("build",   "style")
_wf.add_edge("style",   "save")
_wf.add_edge("save",    END)
app = _wf.compile()


# ══════════════════════════════════════════════════════════════
# 실행부
# ══════════════════════════════════════════════════════════════
def run(text_path: str, template_path: str = "", output_path: str = "",
        target_slides: int = TARGET_SLIDES_DEFAULT) -> None:
    t0 = datetime.now()
    print(f"🚀 텍스트 → PPT 변환 시작: {t0:%Y-%m-%d %H:%M:%S}")
    print(f"   입력      : {Path(text_path).resolve()}")
    if template_path:
        print(f"   템플릿    : {Path(template_path).resolve()}")
    print(f"   목표 슬라이드: {target_slides}장")

    state = app.invoke({
        "text_input_path": text_path,
        "template_path":   template_path,
        "output_path":     output_path,
        "target_slides":   target_slides,
    })

    if state.get("error"):
        print(f"\n❌ 오류: {state['error']}")
        sys.exit(1)

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n✅ 완료 ({elapsed:.1f}초)")
    print(f"   → {state.get('pptx_path')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="텍스트 파일 → 디자인 PPT 변환 (LangGraph + Gemini, PPTAgent 아이디어 차용)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "예시:\n"
            "  python text_to_pptx.py 발표내용.txt\n"
            "  python text_to_pptx.py 발표내용.txt --template 회사양식.pptx\n"
            "  python text_to_pptx.py 발표내용.txt --output 결과.pptx --slides 10\n"
        ),
    )
    parser.add_argument("input", help="텍스트 파일 (.txt / .md)")
    parser.add_argument("--template", default="", help="참조 PPT 템플릿 파일 (선택)")
    parser.add_argument("--output", default="", help="출력 PPTX 경로 (기본: 입력파일.pptx)")
    parser.add_argument("--slides", type=int, default=TARGET_SLIDES_DEFAULT,
                        help=f"목표 슬라이드 수 (기본: {TARGET_SLIDES_DEFAULT})")
    args = parser.parse_args()
    run(args.input, args.template, args.output, args.slides)
