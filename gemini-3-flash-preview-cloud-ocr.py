"""
Ollama gemini-3-flash-preview:cloud 이미지 마크다운 변환기

사용법:
  python gemini-3-flash-preview-cloud-ocr.py <이미지경로>

환경변수:
  OLLAMA_HOST  — Ollama 서버 주소 (기본값: http://localhost:11434)
"""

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
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

import os
import json
import urllib.request
import urllib.error

# ── 설정 ──────────────────────────────────────────────────
MODEL = "gemini-3-flash-preview:cloud"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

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

    t0 = datetime.now()
    print(f"🚀 Ollama OCR 시작: {t0:%Y-%m-%d %H:%M:%S}")
    print(f"   모델: {MODEL}")
    print(f"   서버: {OLLAMA_HOST}")
    print(f"   입력: {p.resolve()}")

    # 이미지 로드 및 base64 인코딩
    raw = p.read_bytes()
    img_b64 = base64.b64encode(raw).decode("utf-8")

    # Ollama API 호출 (generate 엔드포인트)
    payload = json.dumps({
        "model": MODEL,
        "prompt": PROMPT,
        "images": [img_b64],
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 65536,
        },
    }).encode("utf-8")

    url = f"{OLLAMA_HOST}/api/generate"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    print("   API 호출 중...", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.URLError as e:
        print(f"❌ Ollama 서버 연결 실패: {e}")
        print(f"   서버가 실행 중인지 확인하세요: {OLLAMA_HOST}")
        sys.exit(1)

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        print("❌ 응답 파싱 실패")
        print(body[:500])
        sys.exit(1)

    result = data.get("response", "").strip()

    if not result:
        print("❌ 모델이 응답을 생성하지 못했습니다.")
        sys.exit(1)

    t1 = datetime.now()

    # 결과 저장
    out = p.with_name(f"{p.stem}.gemini.txt")
    out.write_text(result, encoding="utf-8")

    print("\n" + "─" * 60)
    print(result)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python gemini-3-flash-preview-cloud-ocr.py <이미지경로>")
        sys.exit(1)
    run(sys.argv[1])
