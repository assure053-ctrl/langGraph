---
name: bill_ocr_hybrid
description: PaddleOCR + VLM 하이브리드 영수증 OCR. 신뢰도 마킹(✓/?/✗) 포함. 72b 서버 필요.
trigger: [bill_ocr_hybrid]
---

# bill_ocr_hybrid 실행 절차

## 특징
- PaddleOCR 정확도 + VLM 구조화
- 신뢰도 마킹: ✓(확인됨) / ?(불확실) / ✗(오류)
- 단점: 설치 복잡, 72b 서버 필요, 느림

## 입력 파일 확인
- 사용자가 전송한 이미지 파일 경로 확인
- `recall("last_file")` 또는 최근 수신 파일 경로 사용

## 실행

```
run_command(
  'venv\\Scripts\\python.exe bill_ocr_hybrid.py <이미지_경로>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 결과 처리
- 인식된 텍스트와 신뢰도를 텔레그램으로 전달
- 구조화 데이터 필요 시 엑셀 변환 후 send_document
