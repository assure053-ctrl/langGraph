---
name: sam_converter
description: 더존 회계 엑셀을 국세청 SAM(전자신고) 파일로 변환. EUC-KR 인코딩, BRN 체크섬 검증. YAML 스펙 파일 필요.
trigger: [sam_converter]
---

# sam_converter 실행 절차

## 특징
- 100% 결정론, BRN 체크섬 검증
- EUC-KR 인코딩 출력 (국세청 요구)
- YAML 스펙 파일 별도 작성 필요

## 필요 파일
1. 더존 엑셀 파일 (.xlsx)
2. YAML 스펙 파일 (sam_spec.yaml) — 없으면 먼저 작성

## 실행

```
run_command(
  'venv\\Scripts\\python.exe sam_converter.py --input <엑셀_경로> --spec sam_spec.yaml --output output/<파일명>.sam',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=60
)
```

## 결과 전송

```
send_document('C:/Users/lkh/langgraph-agent/output/<파일명>.sam', '✅ SAM 파일 변환 완료!')
```

## 주의
- YAML 스펙 파일 없으면 먼저 스펙 내용 확인 요청
