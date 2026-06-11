---
name: 한국법률검색
description: 국가법령정보센터 API로 법령·판례·행정규칙을 검색하는 스킬
trigger: [법령, 판례, 법률, 조항, 민법, 형법, 상법, 근로기준법, 헌법, 행정규칙, 고시, 훈령, 예규, 소송, 재판, 대법원, 헌법재판소, 손해배상, 계약, 해고]
---

# 한국 법률 검색 워크플로우

## 개요
국가법령정보센터 Open API (law.go.kr)를 통해 법령·판례·행정규칙을 검색한다.
MCP 서버가 `http://localhost:8096` 에서 실행 중이어야 한다.

## 사용 가능한 도구 (HTTP 호출)

### 1. 법령 검색
```
POST http://localhost:8096/tools/search_law_tool
{ "query": "검색어", "page": 1, "page_size": 10 }
```
결과: 법령ID, 법령명, 법령구분, 소관부처, 시행일자

### 2. 법령 상세 조회 (조문 포함)
```
POST http://localhost:8096/tools/get_law_detail_tool
{ "law_id": "법령ID" }
```
결과: 법령 전체 조문 목록

### 3. 판례 검색
```
POST http://localhost:8096/tools/search_precedent_tool
{ "query": "검색어", "page": 1, "page_size": 10, "court": "대법원" }
```
결과: 판례일련번호, 사건명, 사건번호, 선고일자, 법원명, 판결요지

### 4. 판례 상세 조회
```
POST http://localhost:8096/tools/get_precedent_detail_tool
{ "precedent_id": "판례일련번호" }
```
결과: 판시사항, 판결요지, 참조조문, 판례내용 전문

### 5. 행정규칙 검색
```
POST http://localhost:8096/tools/search_administrative_rule_tool
{ "query": "검색어", "page": 1, "page_size": 10 }
```
결과: 행정규칙ID, 행정규칙명, 소관부처, 시행일자

## 처리 절차

1. 사용자 질문에서 핵심 키워드 추출
2. 법령/판례/행정규칙 중 적절한 API 선택
3. HTTP 도구(`http_request` 또는 `run_command`)로 API 호출
4. 결과에서 관련 조문·판결요지 추출
5. 사용자 질문에 맞게 정리해서 답변

## 응답 형식
- 법령 조항은 조문번호와 내용을 함께 제시
- 판례는 사건번호, 선고일자, 법원명, 판결요지 포함
- 출처(법령명, 판례번호) 명시
- MCP 서버가 꺼져있으면 사용자에게 `start_server.ps1` 실행 안내
