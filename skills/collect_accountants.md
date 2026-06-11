---
name: collect_accountants
description: 네이버 플레이스에서 회계사·세무사 정보 수집. 3단계 이메일 탐색, iframe 처리, 카카오채널 추출 포함.
trigger: [collect_accountants]
---

# collect_accountants 실행 절차

## 특징
- 3단계 이메일 탐색, iframe 처리
- 카카오채널 URL 자동 추출
- LLM 미사용, 순수 Playwright 기반
- 단점: 네이버 UI 변경에 취약, 느림

## 실행

```
run_command(
  'venv\\Scripts\\python.exe collect_accountants.py',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=600
)
```

인수가 지원되면:
```
run_command(
  'venv\\Scripts\\python.exe collect_accountants.py --region <지역> --limit <개수>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=600
)
```

## 출력
- `output/accountants_<지역>_<날짜>.xlsx`
- 컬럼: 업체명, 주소, 전화번호, 이메일, 카카오채널, 네이버 링크

## 결과 전송

```
send_document('<출력_엑셀_경로>', '✅ 회계사 정보 수집 완료!')
```

## 주의
- 과도한 수집은 IP 차단 가능 → 적절한 한도 설정
