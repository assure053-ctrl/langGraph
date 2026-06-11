---
name: xml_pdf_converter_excel
description: 국세청 전자세금계산서 XML 또는 PDF를 엑셀로 변환하여 합계 계산. XML/PDF 혼합 처리 지원.
trigger: [xml_pdf_converter_excel, xml-pdf_converter_excel]
---

# xml_pdf_converter_excel 실행 절차

## 특징
- XML: 국세청 표준 네임스페이스 파싱
- PDF: Gemini API로 파싱 (GEMINI_API_KEY 필요)
- XML/PDF 혼합 폴더 일괄 처리 가능

## 입력 파일 확인
- XML 또는 PDF 파일 경로 (단일 파일 또는 폴더)

## 실행

```
# 단일 파일
run_command(
  'venv\\Scripts\\python.exe xml-pdf_converter_excel.py <파일_경로>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=120
)

# 폴더 일괄 처리
run_command(
  'venv\\Scripts\\python.exe xml-pdf_converter_excel.py <폴더_경로>',
  working_dir='C:\\Users\\lkh\\langgraph-agent',
  timeout_sec=300
)
```

## 결과 전송

```
send_document('<출력_엑셀_경로>', '✅ 세금계산서 엑셀 변환 완료!')
```
