---
name: browser_use_local
description: GLM-4.6V-Flash(로컬 vLLM) 모델로 브라우저를 제어하는 고수준 자동화. 비전+tool calling 지원.
trigger: [browser_use_local]
---

# browser_use_local 실행 절차

## 특징
- 모델: GLM-4.6V-Flash (192.168.0.201:8004)
- 무료(로컬), 비전+tool calling 지원
- 단점: 느림, tool calling 모델 필수

## 실행

사용자 요청을 태스크로 정리한 뒤 browser_use_local.py의 run_browser_task를 실행한다.

```
run_command(
  'venv\\Scripts\\python.exe -c "import asyncio; from browser_use_local import run_browser_task; result=asyncio.run(run_browser_task(\"\"\"<태스크>\"\"\", headless=False)); print(result)"',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 결과 처리
- 출력 텍스트를 텔레그램으로 전달
- 파일 생성 시 send_document로 전송
