---
name: naver_booking_agent
description: 네이버 예약 자동화 8노드 LangGraph. 로그인 세션 저장, 12→24시간제 변환, 예약 내역 확인. --confirm 없이는 드라이런.
trigger: [naver_booking_agent]
---

# naver_booking_agent 실행 절차

## 특징
- 8노드 LangGraph 파이프라인
- 로그인 세션 저장 (naver_session.json)
- --confirm 없이는 드라이런 (실제 예약 안 함)

## 1. 예약 정보 확인
- 업체명 또는 네이버 플레이스 URL
- 날짜 (YYYY-MM-DD)
- 시간 (HH:MM, 24시간제)
- 예약 인원

## 2. 드라이런 (기본 — 실제 예약 안 함)

```
run_command(
  'venv\\Scripts\\python.exe naver_booking_agent.py --url <URL> --date <날짜> --time <시간> --people <인원>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 3. 실제 예약 (사용자가 명확히 요청한 경우만)

```
run_command(
  'venv\\Scripts\\python.exe naver_booking_agent.py --url <URL> --date <날짜> --time <시간> --people <인원> --confirm',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 주의
- **반드시 드라이런 결과를 사용자에게 먼저 확인** 후 --confirm 실행
- 네이버 DOM 변경 시 오류 가능
