"""
Chainlit UI — LangGraph + Gemma 에이전트
  파일 없이 바로 채팅 가능, 파일 첨부 시 파일 기반 분석 모드로 전환
"""

import chainlit as cl
from data_loader import load_path
from agent import create_graph, run_query, check_server
from config import OLLAMA_BASE_URL, MODEL_NAME


@cl.on_chat_start
async def on_start():
    app = create_graph("")  # 파일 없는 기본 에이전트
    cl.user_session.set("app", app)
    cl.user_session.set("history", [])
    cl.user_session.set("mode", "일반 채팅")

    ok = check_server()
    status = "✅ 연결됨" if ok else "❌ 연결 실패"
    await cl.Message(
        content=(
            f"## LangGraph 에이전트\n"
            f"- 모델: `{MODEL_NAME}` | 서버: `{OLLAMA_BASE_URL}` — {status}\n\n"
            "바로 질문하거나, 파일을 첨부하면 파일 기반 분석 모드로 전환됩니다."
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    text = message.content.strip()

    # 파일 첨부된 경우 → 분석 모드 전환
    if message.elements:
        path = message.elements[0].path
        loading = cl.Message(content=f"파일 로딩 중: `{path}` ...")
        await loading.send()
        try:
            documents, files = load_path(path, "utf-8")
        except Exception:
            try:
                documents, files = load_path(path, "cp949")
            except Exception as e:
                await cl.Message(f"❌ 파일 로드 오류: {e}").send()
                return

        app = create_graph(documents)
        cl.user_session.set("app", app)
        cl.user_session.set("history", [])
        cl.user_session.set("mode", f"파일 분석: {', '.join(files)}")

        await cl.Message(
            content=f"✅ 파일 로드 완료: {', '.join(files)} ({len(documents):,}자)\n파일 기반 분석 모드로 전환됐습니다."
        ).send()

        if not text:
            return  # 파일만 올린 경우 여기서 종료

    # 일반 질문 처리
    if not text:
        return

    app = cl.user_session.get("app")
    history = cl.user_session.get("history")

    thinking = cl.Message(content="")
    await thinking.send()

    try:
        response, history = run_query(app, text, history)
        cl.user_session.set("history", history)
        thinking.content = response
        await thinking.update()
    except Exception as e:
        thinking.content = f"❌ 오류: {e}"
        await thinking.update()
