"""
Gemini 1.5 Pro 이미지 마크다운 변환기

사용법:
  python gemini_ocr.py <이미지경로>

환경변수:
  GOOGLE_API_KEY  — Google AI Studio 키 (https://aistudio.google.com/app/apikey)
  .env 파일 또는 시스템 환경변수로 설정 가능
"""

# ── 필요 패키지 ───────────────────────────────────────────────
# 아래 패키지가 없으면 venv 활성화 후 설치:
#
#   C:\langgraph-agent\venv\Scripts\activate
#
#   pip install google-genai    # Gemini API (google.genai 신버전)
#   pip install python-dotenv   # .env 파일 로드
#
# ⚠️  .env 에 GOOGLE_API_KEY=AIza... 가 설정돼 있어야 함
# ─────────────────────────────────────────────────────────────
import base64
import io
import sys
from datetime import datetime
from pathlib import Path

# UTF-8 + 즉시 플러시
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

# .env 로드
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")  # 스크립트 위치 기준 .env 로드
except ImportError:
    pass

import os
from google import genai
from google.genai import types

# ── 설정 ──────────────────────────────────────────────────
MODEL = "gemini-2.5-flash"

PROMPT = """\
이 이미지에서 모든 텍스트를 정확하게 추출해 마크다운으로 변환해줘.

[지시사항]
- 보이는 텍스트를 그대로 추출하고 다른 코멘트는 추가하지않기. 한국어는 정확하게.
- 영수증이 좌/우 두 장이면 '영수증 1(좌)', '영수증 2(우)'로 분리.
- 표(품목/단가/수량/금액)는 마크다운 테이블로.
- 카드번호 마스킹(****) 그대로 유지.
- 숫자 콤마(,) 그대로 유지.
- 판독 불가능한 부분만 '판독불가'로 표시.

[필수 항목]
가맹점 정보 · 품목 표 · 세금(부가세) · 청구/받은/거스름돈 금액 · 카드 결제 정보(카드번호·승인번호·할부)
"""

# ── 실행부 ────────────────────────────────────────────────
def run(img_path: str) -> None:
    p = Path(img_path)
    if not p.exists():
        print(f"❌ 파일 없음: {img_path}")
        sys.exit(1)

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ GOOGLE_API_KEY 환경변수가 없습니다.")
        print("   설정 방법:")
        print("   1) .env 파일에  GOOGLE_API_KEY=AIza... 추가")
        print("   2) 또는 PowerShell:  $env:GOOGLE_API_KEY='AIza...'")
        print("   키 발급: https://aistudio.google.com/app/apikey")
        sys.exit(1)

    t0 = datetime.now()
    print(f"🚀 Gemini OCR 시작: {t0:%Y-%m-%d %H:%M:%S}")
    print(f"   모델: {MODEL}")
    print(f"   입력: {p.resolve()}")

    # 이미지 로드
    raw = p.read_bytes()
    suffix = p.suffix.lower()
    mime = "image/png" if suffix == ".png" else ("image/jpeg" if suffix in (".jpg", ".jpeg") else "image/jpeg")

    # Gemini API 호출
    client = genai.Client(api_key=api_key)
    print("   API 호출 중...", flush=True)

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(parts=[
                types.Part(text=PROMPT),
                types.Part(inline_data=types.Blob(mime_type=mime, data=raw)),
            ])
        ],
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=65536,   # 긴 OCR 결과 잘림 방지
        ),
    )

    # ── 응답 텍스트 추출 (safety block / thinking 파트 대응) ──────────────
    result = ""
    candidate = response.candidates[0] if response.candidates else None
    if candidate:
        for part in candidate.content.parts:
            txt = getattr(part, "text", "") or ""
            # thought=True 인 내부 추론 파트는 제외, 실제 출력만 수집
            if txt and not getattr(part, "thought", False):
                result += txt

    # 파트 추출 실패 시 편의 속성 fallback
    if not result:
        try:
            result = response.text or ""
        except Exception:
            pass

    if not result:
        print("❌ Gemini가 응답을 생성하지 못했습니다.")
        sys.exit(1)

    # MAX_TOKENS 도달 경고 (결과가 잘렸을 수 있음)
    if candidate:
        fr = candidate.finish_reason
        fr_name = fr.name if hasattr(fr, "name") else str(fr)
        if fr_name == "MAX_TOKENS":
            print(f"⚠️  출력 토큰 한도에 도달했습니다 — 결과가 잘렸을 수 있습니다.", flush=True)
    t1 = datetime.now()

    # 결과 저장
    out = p.with_name(f"{p.stem}.gemini.txt")
    out.write_text(
        "\n".join([
            #f"작업 시작: {t0:%Y-%m-%d %H:%M:%S}",
            #"=" * 60,
            #f"입력 이미지: {p.resolve()}",
            #f"모델: {MODEL}",
            #"=" * 60,
            #"[Gemini 마크다운 결과]",
            result,
            #"=" * 60,
            #f"작업 종료: {t1:%Y-%m-%d %H:%M:%S}",
            #f"소요시간 : {t1 - t0}",
        ]),
        encoding="utf-8",
    )

    #print(f"\n✅ 완료: {out}  ({t1 - t0})")
    print("\n" + "─" * 60)
    print(result)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python gemini_ocr.py <이미지경로>")
        sys.exit(1)
    run(sys.argv[1])
