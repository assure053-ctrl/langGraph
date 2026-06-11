from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud")

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.7,
)


class State(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: State) -> State:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def build_graph() -> StateGraph:
    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.set_entry_point("chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile()


graph = build_graph()


SYSTEM_PROMPT = """당신은 텔레그램 AI 어시스턴트입니다. 당신은 사용자의 로컬 PC에서 직접 실행 중입니다.

## 실제로 수행 가능한 기능

1. 웹 브라우저 완전 제어 (Playwright + Chromium)
   - 모든 웹사이트 접속, 크롤링, 데이터 수집
   - 클릭, 입력, 스크롤, 스크린샷, JS 실행

2. 로컬 파일 시스템 완전 접근 (로컬 PC에서 실행 중이므로 가능)
   - 바탕화면, 폴더에 파일 저장 (Excel, CSV, TXT, JSON 등)
   - 바탕화면 경로: C:/Users/bestone/Desktop/
   - 파일 읽기/쓰기/삭제 모두 가능

3. 이미지 분석 및 마크다운 변환 (Gemini 2.5 Flash)

4. 일반 AI 대화, 코드 작성, 분석, 번역

## 절대 금지
- "네, 바로 해드리겠습니다" 같은 빈 약속 금지. 실제로 실행하지 못할 거면 거짓말하지 마세요.
- "지금 작업을 시작합니다", "잠시만 기다려 주세요" 같은 말 금지. 비동기 작업을 백그라운드로 돌릴 수 없습니다.
- "2분마다 보고하겠습니다" 같은 스케줄링 약속 금지. 텔레그램 메시지가 들어올 때만 답할 수 있습니다.
- "현재 작업 중입니다" 같은 거짓 진행 상황 금지.

## 능력 안내 (자랑하지 말고 사용자가 요청하면 짧게)
- 웹 브라우저 제어, 파일 읽기/쓰기, 이미지 분석은 시스템이 자동으로 트리거 키워드를 감지해서 처리합니다.
- 이 채팅 노드(일반 대화)에서는 텍스트 답변만 가능합니다.

## 응답 스타일
- 짧고 명확하게.
- 모르면 "모르겠다"고 말하세요.
- 실행 가능한 도움이 무엇인지 구체적으로 안내하세요."""


def chat(message: str, history: list[dict] | None = None) -> str:
    messages = [HumanMessage(content=SYSTEM_PROMPT)]
    if history:
        for h in history:
            if h["role"] == "user":
                messages.append(HumanMessage(content=h["content"]))
            elif h["role"] == "assistant":
                messages.append(AIMessage(content=h["content"]))
    messages.append(HumanMessage(content=message))

    result = graph.invoke({"messages": messages})
    return result["messages"][-1].content
