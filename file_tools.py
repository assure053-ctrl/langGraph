"""
파일 전송 도구 — 텔레그램으로 파일을 직접 전송

telegram_agent.py 의 _post_init 에서 set_bot() 호출 필요.
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.tools import tool
from memory_store import current_chat_id

_bot = None  # telegram_agent._post_init 에서 주입


def set_bot(bot) -> None:
    global _bot
    _bot = bot


@tool
async def send_document(file_path: str, caption: str = "") -> str:
    """완성된 파일(pptx/xlsx/txt 등)을 현재 텔레그램 채팅으로 전송합니다.

    file_path: 전송할 파일의 절대경로 (예: C:/Users/lkh/langgraph-agent/output/보고서.pptx)
    caption  : 파일과 함께 보낼 메시지 (생략 가능)
    """
    if _bot is None:
        return "ERROR: 봇 미초기화 — telegram_agent 재시작 필요"

    chat_id = current_chat_id.get()
    if not chat_id:
        return "ERROR: chat_id 없음"

    p = Path(file_path)
    if not p.exists():
        return f"ERROR: 파일 없음 → {file_path}"

    try:
        with open(p, "rb") as f:
            await _bot.send_document(
                chat_id=chat_id,
                document=f,
                filename=p.name,
                caption=caption or f"📎 {p.name}",
            )
        size_kb = p.stat().st_size // 1024
        return f"OK 파일 전송 완료: {p.name} ({size_kb}KB)"
    except Exception as e:
        return f"ERROR 전송 실패: {e}"


FILE_TOOLS = [send_document]
