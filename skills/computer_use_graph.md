---
name: computer_use_graph
description: 화면 스크린샷을 찍고 마우스/키보드로 PC를 직접 제어. 브라우저 외 모든 앱(메모장, 탐색기, 오피스 등) 조작 가능.
trigger: [computer_use_graph]
---

# computer_use_graph 실행 절차

## 특징
- 화면 픽셀 기반 → 모든 앱 제어 가능
- 단점: 느림, 좌표 오차, API 비용

## 실행

```
run_command(
  'venv\\Scripts\\python.exe computer_use_graph.py',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=600
)
```

## 한글 입력 방법 (클립보드 경유)
```
run_powershell('Set-Clipboard "입력할 한글 텍스트"')
# 이후 에이전트가 Ctrl+V 키 이벤트 전송
```

## 주의
- 느린 편 (스크린샷 분석 1회당 2~5초)
- 좌표 오차 → 필요 시 재시도
- 한글 입력은 반드시 클립보드 경유
