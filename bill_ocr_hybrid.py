"""
영수증 OCR 하이브리드 파이프라인 (LangGraph)

흐름:
  Node 0 · preprocess      — 이미지 업스케일 + 대비 + 샤프닝 (PIL)
  Node 1 · paddleocr       — 한국어 글자 단위 추출 (PaddleOCR)
  Node 2 · vision_structure — 이미지 + OCR 결과 → 구조화 마크다운 (qwen2.5vl:72b)

사용법:
  python bill_ocr_hybrid.py [이미지경로]
  이미지경로 생략 시 img/영수증_샘플3.png 사용
"""

# ── 필요 패키지 ───────────────────────────────────────────────
# 아래 패키지가 없으면 venv 활성화 후 설치:
#
#   C:\langgraph-agent\venv\Scripts\activate
#
#   pip install paddlepaddle      # PaddleOCR 백엔드 (CPU)
#   pip install paddleocr         # 한국어 OCR 엔진
#   pip install Pillow            # 이미지 전처리 (업스케일·샤프닝)
#   pip install langchain-ollama  # Ollama VLM 연동
#
# ⚠️  Vision 모델(qwen2.5vl:72b)이 Ollama 서버(192.168.0.201:11435)에 실행 중이어야 함
#     현재 vLLM 환경으로 전환했다면 SERVER_URL / VISION_MODEL 수정 필요
# ─────────────────────────────────────────────────────────────
import base64
import io
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import TypedDict, Optional

# UTF-8 + 줄 단위 즉시 플러시 (Windows 콘솔 한글 + 진행 로그)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from paddleocr import PaddleOCR
from PIL import Image, ImageEnhance, ImageFilter

# ── 서버 설정 ─────────────────────────────────────────────
UBUNTU_IP   = "192.168.0.201"
SERVER_URL  = f"http://{UBUNTU_IP}:11435"
VISION_MODEL = "qwen2.5vl:72b"

# PaddleOCR 싱글톤 (프로세스 내 1회 초기화)
_paddle_ocr: Optional[PaddleOCR] = None

def _get_ocr() -> PaddleOCR:
    global _paddle_ocr
    if _paddle_ocr is None:
        print("[Init] PaddleOCR 한국어 모델 로드 중...", flush=True)
        _paddle_ocr = PaddleOCR(
            use_textline_orientation=True,
            lang="korean",
            enable_mkldnn=False,   # PaddlePaddle 3.3.1 oneDNN 버그 회피
        )
    return _paddle_ocr


# ── State ─────────────────────────────────────────────────
class AgentState(TypedDict):
    image_path: str
    processed_image_path: Optional[str]
    ocr_lines: Optional[list]
    ocr_text_dump: Optional[str]
    final_result: Optional[str]
    error: Optional[str]


# ── Node 0: 이미지 전처리 ────────────────────────────────
def preprocess_image_node(state: AgentState) -> dict:
    print("\n🛠️  [Node 0] 이미지 전처리 중...", flush=True)
    try:
        img = Image.open(state["image_path"])
        orig_w, orig_h = img.size
        if img.mode != "RGB":
            img = img.convert("RGB")

        # 업스케일 — 짧은 변 기준으로 목표 해상도 결정
        max_side = max(orig_w, orig_h)
        scale = 2.0 if max_side < 1500 else (1.5 if max_side < 2400 else 1.0)
        if scale != 1.0:
            img = img.resize((int(orig_w * scale), int(orig_h * scale)), Image.LANCZOS)

        img = ImageEnhance.Contrast(img).enhance(1.25)                          # 대비 +25%
        img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=2))  # 샤프닝

        src = Path(state["image_path"])
        out = src.with_name(f"{src.stem}.preprocessed{src.suffix}")
        img.save(str(out), quality=95)

        print(f"   원본 {orig_w}×{orig_h} → 처리 {img.width}×{img.height}  (×{scale})", flush=True)
        return {"processed_image_path": str(out)}
    except Exception as e:
        print(f"❌ 전처리 에러: {e}", flush=True)
        return {"error": f"Preprocess Failed: {e}"}


# ── Node 1: PaddleOCR 한국어 추출 ───────────────────────
def paddleocr_extraction_node(state: AgentState) -> dict:
    if state.get("error"):
        return state
    print("\n🔍 [Node 1] PaddleOCR 한국어 추출 중...", flush=True)
    try:
        target = state.get("processed_image_path") or state["image_path"]
        result = _get_ocr().predict(target)

        lines = []
        for page in result:
            for text, conf, poly in zip(
                page.get("rec_texts", []),
                page.get("rec_scores", []),
                page.get("rec_polys", []),
            ):
                try:
                    x, y = float(poly[0][0]), float(poly[0][1])
                except Exception:
                    x, y = 0.0, 0.0
                lines.append({"text": text, "conf": float(conf), "x": x, "y": y})

        # 위→아래, 왼→오 정렬
        lines.sort(key=lambda r: (round(r["y"] / 15), r["x"]))

        def _mark(c: float) -> str:
            return "✓" if c >= 0.85 else ("?" if c >= 0.6 else "✗")

        dump = "\n".join(f"{_mark(r['conf'])} [{r['conf']:.2f}] {r['text']}" for r in lines)
        print(f"   → {len(lines)}개 라인 추출", flush=True)
        return {"ocr_lines": lines, "ocr_text_dump": dump}
    except Exception as e:
        print(f"❌ PaddleOCR 에러: {e}", flush=True)
        return {"error": f"PaddleOCR Failed: {e}"}


# ── Node 2: VLM 구조화 ──────────────────────────────────
_VLM_PROMPT = """\
너는 영수증 분석 전문가야. PaddleOCR(한국어 OCR)이 추출한 텍스트와 원본 이미지를 상호 보완적으로 사용해 영수증을 마크다운으로 완성해.

[작업 원칙]
1. PaddleOCR ✓(0.85+) 텍스트는 그대로 신뢰.
2. ✗(0.6 미만)이거나 깨진 글자(€·BIYH·YHO 등 무의미한 조합)면 이미지를 직접 판독해. "없으니 판독불가" 처리 금지.
3. 레이아웃(카드번호/품목/금액 구분)은 이미지 위치/맥락으로 판단.

[신뢰도 마크] ✓ 확실  ? 의심(이미지 재확인)  ✗ 불확실(이미지 직접 판독)

[레이아웃] 영수증이 좌/우 두 장이면 '영수증 1(좌)', '영수증 2(우)'로 분리.

[필수 항목 — 누락 금지]
▸ 가맹점: 상호명, 사업자번호, 주소, 전화번호
▸ 품목표: 메뉴명 | 단가 | 수량 | 금액
▸ 세금: 부가세 과세 물품가액 / 부가세 / 부가세 면세 물품가액
▸ 금액: 청구금액 / 받은금액 / 거스름돈
▸ 카드: 카드번호(****마스킹 포함), 카드명, 가맹점번호, 매입사명, 승인번호(8자리), 할부개월

[금지] 카드번호 자리에 금액 입력 ✗ · 가짜 데이터 생성 ✗ · 숫자 콤마(,) 제거 ✗

--- PaddleOCR 추출 결과 ---
{ocr_dump}
--- 끝 ---

위 OCR 결과와 이미지를 종합해 최종 마크다운을 작성해.\
"""

def vision_structuring_node(state: AgentState) -> dict:
    if state.get("error"):
        return state
    print(f"\n🎨 [Node 2] VLM 구조화 중... ({VISION_MODEL})", flush=True)
    try:
        img_path = state.get("processed_image_path") or state["image_path"]
        img_b64 = base64.b64encode(Path(img_path).read_bytes()).decode()

        llm = ChatOllama(model=VISION_MODEL, base_url=SERVER_URL, temperature=0)
        prompt = _VLM_PROMPT.format(ocr_dump=state["ocr_text_dump"])

        response = llm.invoke([HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{img_b64}"},
        ])])
        return {"final_result": response.content}
    except Exception as e:
        print(f"❌ VLM 에러: {e}", flush=True)
        return {"error": f"Vision Structuring Failed: {e}"}


# ── 그래프 ────────────────────────────────────────────────
_workflow = StateGraph(AgentState)
_workflow.add_node("preprocess",       preprocess_image_node)
_workflow.add_node("paddleocr",        paddleocr_extraction_node)
_workflow.add_node("vision_structuring", vision_structuring_node)
_workflow.set_entry_point("preprocess")
_workflow.add_edge("preprocess",         "paddleocr")
_workflow.add_edge("paddleocr",          "vision_structuring")
_workflow.add_edge("vision_structuring", END)
app = _workflow.compile()


# ── 실행부 ───────────────────────────────────────────────
def run_analysis(img_path: str) -> None:
    if not Path(img_path).exists():
        print(f"❌ 파일 없음: {img_path}", flush=True)
        return

    t0 = datetime.now()
    print(f"🚀 하이브리드 파이프라인 시작: {t0:%Y-%m-%d %H:%M:%S}", flush=True)
    print(f"   입력: {img_path}", flush=True)
    print(f"   모델: {VISION_MODEL} @ {SERVER_URL}", flush=True)

    state = app.invoke({"image_path": img_path})
    t1 = datetime.now()

    if state.get("error"):
        print(f"\n⚠️ 에러: {state['error']}", flush=True)
        return

    result = state["final_result"]
    out_path = Path(f"{img_path}.hybrid.txt")
    out_path.write_text(
        "\n".join([
            f"작업 시작: {t0:%Y-%m-%d %H:%M:%S}",
            "=" * 60,
            f"입력 이미지  : {Path(img_path).resolve()}",
            f"전처리 이미지: {state.get('processed_image_path') or '(없음)'}",
            f"Vision 모델  : {VISION_MODEL}",
            f"OCR 라인 수  : {len(state.get('ocr_lines') or [])}",
            "=" * 60,
            "[PaddleOCR 추출]",
            state.get("ocr_text_dump") or "(없음)",
            "=" * 60,
            "[최종 결과]",
            result,
            "=" * 60,
            f"작업 종료: {t1:%Y-%m-%d %H:%M:%S}",
            f"소요시간 : {t1 - t0}",
        ]),
        encoding="utf-8",
    )

    print(f"\n✅ 완료: {out_path}  ({t1 - t0})", flush=True)
    print("\n" + "─" * 60, flush=True)
    print(result, flush=True)


if __name__ == "__main__":
    img = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "img" / "영수증_샘플3.png")
    run_analysis(img)
