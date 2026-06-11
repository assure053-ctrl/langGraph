---
name: gemini_ocr
description: Gemini Vision으로 이미지를 마크다운 텍스트로 변환. 단순·빠름·한국어 정확. LangGraph 미사용.
trigger: [gemini_ocr]
---

# gemini_ocr 실행 절차

## 특징
- 모델: Gemini Vision (cloud API)
- 단순 코드, 빠름, 한국어 정확
- 단점: API 비용, LangGraph 미사용

## 입력 파일 확인
- 사용자가 전송한 이미지/PDF 파일 경로 확인

## 실행

```
run_command(
  'venv\\Scripts\\python.exe gemini_ocr.py <이미지_경로>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=120
)
```

## 결과 처리
- 마크다운 텍스트를 텔레그램으로 직접 전달
- 파일로 저장이 필요하면 write_file 후 send_document
