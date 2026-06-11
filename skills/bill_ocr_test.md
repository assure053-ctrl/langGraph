---
name: bill_ocr_test
description: Vision+Refine 2단계 검증 영수증 OCR 파이프라인. 두 모델이 교차 검증.
trigger: [bill_ocr_test]
---

# bill_ocr_test 실행 절차

## 특징
- Vision 모델 1차 인식 → Refine 모델 2차 검증
- 2단계 교차 검증으로 오류 감소
- 단점: 두 모델 동시 서버 필요

## 입력 파일 확인
- 사용자가 전송한 이미지 파일 경로 확인

## 실행

```
run_command(
  'venv\\Scripts\\python.exe bill_ocr_test.py <이미지_경로>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 결과 처리
- 인식된 영수증 정보를 텔레그램으로 전달
- 구조화 데이터 필요 시 엑셀 변환 후 send_document
