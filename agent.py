from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import requests

from config import OLLAMA_BASE_URL, MODEL_NAME, MAX_DOC_CHARS


# ── 상태 정의 ──────────────────────────────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ── 서버 연결 확인 ──────────────────────────────────────────────────────────────
def check_server() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


# ── 그래프 생성 ────────────────────────────────────────────────────────────────
def create_graph(documents: str):
    llm = ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
        reasoning=False,  # qwen3 thinking 모드 비활성화 (속도 향상)
    )

    # 문서가 너무 길면 자르기
    doc_context = documents[:MAX_DOC_CHARS]
    if len(documents) > MAX_DOC_CHARS:
        doc_context += f"\n\n[... 총 {len(documents):,}자 중 {MAX_DOC_CHARS:,}자까지 로딩됨 ...]"

    system_prompt = (
        "당신은 회사 데이터를 분석하는 전문 AI 어시스턴트입니다.\n"
        "아래 데이터를 참고하여 사용자의 질문에 정확하고 구체적으로 답하세요.\n"
        "모르는 내용은 모른다고 솔직하게 말하세요.\n\n"
        "=== 회사 데이터 ===\n"
        f"{doc_context}\n"
        "==================="
    )

    def call_model(state: State) -> dict:
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(State)
    graph.add_node("model", call_model)
    graph.add_edge(START, "model")
    graph.add_edge("model", END)

    return graph.compile()


# ── 쿼리 실행 ──────────────────────────────────────────────────────────────────
def run_query(app, query: str, history: list) -> tuple[str, list]:
    history.append(HumanMessage(content=query))
    result = app.invoke({"messages": history})
    ai_msg = result["messages"][-1]
    history.append(ai_msg)
    return ai_msg.content, history
