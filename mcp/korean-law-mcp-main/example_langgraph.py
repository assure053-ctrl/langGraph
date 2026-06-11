"""
LangGraph 에이전트에서 Korean Law MCP 서버 사용 예시

사전 준비:
1. .env 파일에 LAW_API_KEY 설정
2. start_server.ps1 실행 (HTTP 서버 모드)
3. pip install -r requirements.txt
"""

import sys
import json
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from client import KoreanLawClient
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

# MCP 클라이언트 (서버가 localhost:8096에서 실행 중이어야 함)
law_client = KoreanLawClient(base_url="http://localhost:8096")


# ── LangChain Tool 정의 ────────────────────────────────────────

@tool
def search_law(query: str, page: int = 1, page_size: int = 10) -> str:
    """
    한국 법령을 키워드로 검색합니다.
    예: '민법', '근로기준법', '개인정보보호법'
    """
    result = law_client.search_law(query, page, page_size)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def get_law_detail(law_id: str) -> str:
    """
    법령 ID로 법령의 상세 정보와 조문 전체를 조회합니다.
    law_id는 search_law 결과의 '법령ID' 값을 사용하세요.
    """
    result = law_client.get_law_detail(law_id)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def search_precedent(query: str, page: int = 1, page_size: int = 10,
                     court: str = None) -> str:
    """
    한국 판례를 키워드로 검색합니다.
    예: '손해배상', '부당해고', '계약 해지'
    court 파라미터로 법원을 필터링할 수 있습니다: '대법원', '헌법재판소'
    """
    result = law_client.search_precedent(query, page, page_size, court)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def get_precedent_detail(precedent_id: str) -> str:
    """
    판례 일련번호로 판례의 상세 정보를 조회합니다.
    precedent_id는 search_precedent 결과의 '판례일련번호' 값을 사용하세요.
    """
    result = law_client.get_precedent_detail(precedent_id)
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def search_administrative_rule(query: str, page: int = 1, page_size: int = 10) -> str:
    """
    행정규칙(훈령/예규/고시 등)을 키워드로 검색합니다.
    """
    result = law_client.search_administrative_rule(query, page, page_size)
    return json.dumps(result, ensure_ascii=False, indent=2)


# ── LangGraph ReAct 에이전트 생성 ──────────────────────────────

def create_law_agent():
    """한국 법률 검색 에이전트 생성"""
    tools = [
        search_law,
        get_law_detail,
        search_precedent,
        get_precedent_detail,
        search_administrative_rule,
    ]

    llm = ChatOllama(
        model="gemma4:31b-cloud",
        base_url="http://localhost:11434",
        temperature=0,
    )

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=(
            "당신은 한국 법률 전문 AI 어시스턴트입니다. "
            "국가법령정보센터 Open API를 통해 법령, 판례, 행정규칙을 검색하고 "
            "사용자의 법률 질문에 답변합니다. "
            "항상 정확한 법령 조문과 판례를 근거로 답변하세요."
        )
    )
    return agent


if __name__ == "__main__":
    # 서버 연결 확인
    try:
        status = law_client.health()
        print(f"서버 상태: {status['status']}")
        print(f"API 키: {status['environment']['law_api_key']}\n")
    except Exception as e:
        print(f"[오류] 서버 연결 실패: {e}")
        print("start_server.ps1 로 서버를 먼저 실행하세요.")
        raise SystemExit(1)

    # 에이전트 실행 예시
    agent = create_law_agent()
    print("한국 법률 AI 어시스턴트입니다. 질문을 입력하세요. (종료: q)\n")

    while True:
        try:
            question = input("질문: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break

        if not question:
            continue
        if question.lower() in ("q", "exit", "quit", "종료"):
            print("종료합니다.")
            break

        print("-" * 60)
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print(result["messages"][-1].content)
        print()
