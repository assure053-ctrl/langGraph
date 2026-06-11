---
name: creditcard_to_douzone
description: 신용카드사 엑셀 명세서를 더존 SmartA 형식 16컬럼 엑셀로 자동 변환. 취소건 자동 제외, 다양한 카드사 자동 감지.
trigger: [creditcard_to_douzone]
---

# creditcard_to_douzone 실행 절차

## 특징
- 지원 카드사: 삼성, 현대, 신한, KB국민, 롯데, 하나, 우리 (자동 감지)
- 취소 거래 자동 제외, 16컬럼 고정 출력
- LLM 미사용 (순수 규칙 변환)

## 입력 파일 확인
- 카드사에서 다운로드한 엑셀(.xlsx/.csv) 파일 경로 확인

## 실행

```
run_command(
  'venv\\Scripts\\python.exe creditcard_to_douzone.py <입력파일_경로>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=60
)
```

출력 파일: 입력 파일명 + `_더존.xlsx` (같은 폴더에 저장)

## 결과 전송

```
send_document('<출력파일_경로>', '✅ 더존 SmartA 형식 변환 완료!')
```

## 주의
- 카드사 헤더 패턴 누락 시 오류 → 카드사명 명시 요청
