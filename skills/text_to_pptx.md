---
name: text_to_pptx
description: 텍스트를 분석해 레이아웃과 디자인 테마가 적용된 PPTX로 자동 변환. Gemini API로 구조 분석 후 python-pptx로 생성.
trigger: [text_to_pptx]
---

# text_to_pptx 실행 절차

## 특징
- Gemini API가 텍스트 구조 분석 → 슬라이드 레이아웃 자동 선택
- 디자인 테마(컬러, 폰트) 자동 적용
- 단점: GEMINI_API_KEY 필요

## 1. 입력 내용 파일로 저장

```
write_file('C:/Users/lkh/langgraph-agent/output/input_content.txt', '<텍스트 내용>')
```

## 2. text_to_pptx.py 실행

```
run_command(
  'venv\\Scripts\\python.exe text_to_pptx.py --input output/input_content.txt --output output/<파일명>.pptx',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=180
)
```

## 3. 결과 전송

```
send_document('C:/Users/lkh/langgraph-agent/output/<파일명>.pptx', '✅ PPTX 완성!')
```
