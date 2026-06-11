"""
PaddleOCR 한국어 OCR 동작 검증 (단독 실행).
하이브리드 파이프라인 적용 전 PaddleOCR이 한글 영수증에서 어떤 결과를 내는지 먼저 확인한다.
"""
import io
import sys
from pathlib import Path

# Windows 콘솔 한글 깨짐 방지
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from paddleocr import PaddleOCR

TARGET = Path(__file__).parent / "img" / "영수증_샘플3.png"

def main():
    if not TARGET.exists():
        print(f"이미지 없음: {TARGET}")
        sys.exit(1)

    print("[PaddleOCR] 한국어 모델 로드 중... (첫 실행은 모델 다운로드 ~100MB)")
    ocr = PaddleOCR(
        use_textline_orientation=True,
        lang="korean",
        enable_mkldnn=False,  # PaddlePaddle 3.3.1 oneDNN 버그 회피
    )

    print(f"[PaddleOCR] 이미지 분석: {TARGET}")
    result = ocr.predict(str(TARGET))

    print("\n=== 추출 결과 ===")
    if not result:
        print("(추출된 텍스트 없음)")
        return

    for page in result:
        texts = page.get("rec_texts", [])
        scores = page.get("rec_scores", [])
        for idx, (text, conf) in enumerate(zip(texts, scores), 1):
            print(f"{idx:3d}. [{conf:.2f}] {text}")

if __name__ == "__main__":
    main()
