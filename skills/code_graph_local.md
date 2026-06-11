---
name: code_graph_local
description: LLM이 Python 코드를 자동 생성하고 exec()으로 즉시 실행. locals_dict로 변수 상태 유지. Excel·PDF·HTTP 복잡 자동화 가능.
trigger: [code_graph_local]
---

# code_graph_local 실행 절차

## 특징
- 로컬 LLM이 Python 코드 생성 → exec() 실행
- locals_dict 변수 상태 유지 (세션 내 연속 실행 가능)
- 단점: exec() 보안 위험, 토큰 소모 큼, 느림

## 실행 방법 (비대화형, --task 인자로 작업 전달)

```
run_command(
  'venv\\Scripts\\python.exe code_graph_local.py --task "여기에 작업 설명"',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

### 예시: 텍스트 파일을 엑셀로 변환
```
run_command(
  'venv\\Scripts\\python.exe code_graph_local.py --task "C:\\\\Users\\\\lkh\\\\Desktop\\\\제안이메일.txt 파일을 읽어서 C:\\\\Users\\\\lkh\\\\Desktop\\\\제안이메일.xlsx 로 변환. 내용을 행별로 파싱해 openpyxl로 저장."',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 사용 가능한 라이브러리
```
openpyxl, pandas, python-pptx, PyMuPDF, requests,
PIL/Pillow, beautifulsoup4, lxml, json, csv, os, re, pathlib
```

## 결과 처리
- 생성된 파일: send_document('<경로>', '✅ 완료!')
- 텍스트 출력: 텔레그램으로 직접 전달

## 언제 사용하나
- .xlsx / .csv 파일 생성·변환 (텍스트→엑셀, 데이터 가공)
- PDF 생성·변환
- 복잡한 데이터 처리 (파싱, 계산, 포맷 변환)
- write_file 로 해결 안 되는 바이너리 파일 생성
