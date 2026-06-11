---
name: browser_use_cloud
description: Gemini API 기반 browser-use 브라우저 자동화. 코드 최소, 고수준 추상화. API 비용 발생.
trigger: [browser_use_cloud]
---

# browser_use_cloud 실행 절차

## 특징
- 모델: Gemini (cloud API)
- 장점: 코드 최소, 빠름, 안정적
- 단점: API 비용, 인터넷 필요

## 실행

```
run_command(
  'venv\\Scripts\\python.exe -c "import asyncio; from browser_use_cloud import run_browser_task; result=asyncio.run(run_browser_task(\"\"\"<태스크>\"\"\")); print(result)"',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 결과 처리
- 출력 텍스트를 텔레그램으로 전달
- 파일 생성 시 send_document로 전송
