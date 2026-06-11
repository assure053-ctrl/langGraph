---
name: pdf_extractor
description: PDF에서 텍스트와 표를 추출. 텍스트 PDF는 직접 파싱, 스캔 PDF는 Gemini OCR로 처리. 텍스트 또는 엑셀 출력.
trigger: [pdf_extractor]
---

# pdf_extractor 실행 절차

## 특징
- 텍스트 PDF → PyMuPDF 직접 파싱 (빠름, API 비용 없음)
- 스캔 PDF → Gemini Vision OCR (GEMINI_API_KEY 필요)
- 자동 분기: PDF 유형 감지 후 알맞은 방식 선택

## 입력 파일 확인
- PDF 파일 경로 확인

## 실행

```
# 텍스트 추출 (기본)
run_command(
  'venv\\Scripts\\python.exe pdf_extractor.py --input <PDF_경로>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=120
)

# 엑셀로 추출
run_command(
  'venv\\Scripts\\python.exe pdf_extractor.py --input <PDF_경로> --output output/<파일명>.xlsx --format excel',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=120
)
```

## 결과 처리
- 텍스트: 텔레그램으로 직접 전달 (짧으면) 또는 파일 전송
- 엑셀: `send_document('<경로>', '✅ PDF 추출 완료!')`
