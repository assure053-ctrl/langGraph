"""
Gradio UI — LangGraph + Gemma 에이전트
  파일 없이 바로 채팅 가능, 파일 업로드 시 파일 기반 분석 모드로 전환
"""

import gradio as gr
from data_loader import load_path
from agent import create_graph, run_query, check_server
from config import OLLAMA_BASE_URL, MODEL_NAME

_app_no_file = None   # 파일 없는 기본 에이전트
_app = None           # 파일 로드된 에이전트
_history = []


def get_active_app():
    return _app if _app is not None else _app_no_file


def upload_file(file_obj, encoding):
    global _app, _history
    if file_obj is None:
        _app = None
        _history = []
        return "파일 없음 — 일반 채팅 모드"

    try:
        documents, files = load_path(file_obj.name, encoding)
    except Exception as e:
        return f"[오류] {e}"

    _app = create_graph(documents)
    _history = []
    return f"✅ 파일 로드 완료: {', '.join(files)}  ({len(documents):,}자) — 파일 분석 모드"


def chat(user_msg, chatbot):
    global _history
    if not user_msg.strip():
        return "", chatbot

    app = get_active_app()
    if app is None:
        chatbot.append(("", "⚠️ 에이전트 초기화 중입니다. 잠시 후 다시 시도하세요."))
        return "", chatbot

    try:
        response, _history = run_query(app, user_msg, _history)
    except Exception as e:
        chatbot.append((user_msg, f"❌ 오류: {e}"))
        return "", chatbot

    chatbot.append((user_msg, response))
    return "", chatbot


def reset():
    global _app, _history
    _app = None
    _history = []
    return "초기화 완료 — 일반 채팅 모드", []


with gr.Blocks(title="LangGraph 에이전트") as demo:
    gr.Markdown(
        f"## LangGraph 에이전트\n"
        f"모델: `{MODEL_NAME}` | 서버: `{OLLAMA_BASE_URL}`\n\n"
        "파일 없이 바로 채팅하거나, 파일을 업로드하면 해당 파일 기반으로 답변합니다."
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="파일 업로드 (선택, .xlsx .csv .txt 등)")
            encoding_input = gr.Dropdown(
                choices=["utf-8", "cp949", "euc-kr"],
                value="utf-8",
                label="파일 인코딩",
            )
            upload_btn = gr.Button("파일 로드", variant="secondary")
            status_box = gr.Textbox(label="상태", value="일반 채팅 모드", interactive=False)
            reset_btn = gr.Button("초기화 (파일 제거)")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="대화", height=500)
            with gr.Row():
                msg_input = gr.Textbox(
                    label="질문",
                    placeholder="바로 질문하세요...",
                    scale=5,
                )
                send_btn = gr.Button("전송", variant="primary", scale=1)

    upload_btn.click(upload_file, [file_input, encoding_input], [status_box])
    send_btn.click(chat, [msg_input, chatbot], [msg_input, chatbot])
    msg_input.submit(chat, [msg_input, chatbot], [msg_input, chatbot])
    reset_btn.click(reset, [], [status_box, chatbot])


if __name__ == "__main__":
    if not check_server():
        print(f"[경고] 서버에 연결할 수 없습니다: {OLLAMA_BASE_URL}")
    # 파일 없는 기본 에이전트 초기화
    _app_no_file = create_graph("")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
