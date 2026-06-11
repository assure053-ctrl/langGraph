---
name: playwright_graph_ollama
description: Ollama 기반 DOM 방식 웹 자동화. 무료, 로컬 실행. JSON 지원 모델 필요, 느림.
trigger: [playwright_graph_ollama]
---

# playwright_graph_ollama 실행 절차

## 특징
- 모델: Ollama 로컬 (gemma4:31b 등)
- 무료, DOM 기반 효율적
- 단점: 느림, JSON 지원 모델 한정

## 실행

```
run_command(
  'venv\\Scripts\\python.exe playwright_graph_ollama.py',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=600
)
```

## 결과 처리
- 수집한 텍스트/데이터를 텔레그램으로 전달
- 파일 생성 시 send_document로 전송
