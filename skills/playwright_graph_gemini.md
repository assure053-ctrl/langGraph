---
name: playwright_graph_gemini
description: Gemini 기반 DOM 방식 웹 자동화. DOM 텍스트 기반으로 정확하고 빠름. 최대 80 요소 제한.
trigger: [playwright_graph_gemini]
---

# playwright_graph_gemini 실행 절차

## 특징
- 모델: Gemini (cloud API)
- DOM 텍스트 기반 → 정확, 빠름
- 단점: API 비용, 최대 80 요소 제한

## 실행

```
run_command(
  'venv\\Scripts\\python.exe playwright_graph_gemini.py',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 결과 처리
- 수집한 텍스트/데이터를 텔레그램으로 전달
- 파일 생성 시 send_document로 전송
