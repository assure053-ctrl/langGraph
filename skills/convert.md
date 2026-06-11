---
name: convert
description: JSON 구조를 PPTX / XLSX / TXT 파일로 렌더링. LLM과 렌더링 역할 분리. CLI 전용, LangGraph 미사용.
trigger: [convert]
---

# convert 실행 절차

## 특징
- JSON 구조 입력 → PPTX / XLSX / TXT 출력
- LLM(에이전트)이 JSON 생성, convert.py가 파일 렌더링
- LangGraph 미사용, CLI 전용

## 1. JSON 구조 생성 (에이전트가 직접)

### PPTX 형식
```json
[
  {"type": "title", "title": "메인 제목", "subtitle": "부제목"},
  {"type": "slide", "title": "슬라이드 제목", "bullets": ["내용1", "내용2"]}
]
```

### XLSX 형식
```json
{
  "title": "시트 제목",
  "headers": ["컬럼1", "컬럼2"],
  "rows": [["값1", "값2"]]
}
```

## 2. JSON 저장 후 실행

```
write_file('C:/Users/lkh/langgraph-agent/output/temp_structure.json', '<JSON 문자열>')

# PPTX
run_command(
  'venv\\Scripts\\python.exe convert.py --format pptx --structure output/temp_structure.json --output output/<파일명>.pptx',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=60
)

# XLSX
run_command(
  'venv\\Scripts\\python.exe convert.py --format xlsx --structure output/temp_structure.json --output output/<파일명>.xlsx',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=60
)
```

## 3. 결과 전송

```
send_document('C:/Users/lkh/langgraph-agent/output/<파일명>', '✅ 파일 생성 완료!')
```
