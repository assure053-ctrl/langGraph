"""
LLM 대화 봇 — 추론 특화 모델 전용 채널 (도구 없음)

특징:
- 도구 없이 순수 대화·분석·추론 전담
- 추론 특화 모델 사용 (qwen3:32b 기본, ANTHROPIC 사용 시 Claude Opus)
- 대화 히스토리 SQLite 영구 저장 (thread_id: llm-{chat_id}-{suffix})
- /start, /help, /reset, /model
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Windows cp949 출력 깨짐 방지
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import aiosqlite
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from langchain_core.messages import SystemMessage, HumanMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ContextTypes, filters,
)

# ── 설정 ──────────────────────────────────────────────────────────────────────
TOKEN        = os.environ.get("TELEGRAM_LLM_TOKEN", "").strip()
# LLM_REASONING_BASE_URL 우선, 없으면 공통 LLM_BASE_URL 사용
LLM_BASE_URL = "http://192.168.0.201:11435/v1"
LLM_MODEL    = "gemma4:31b"
LLM_TIMEOUT  = int(600)   # 추론 모델은 더 느림
MAX_TOKENS   = int(8000)
MEMORY_DB    = Path(
    os.environ.get("MEMORY_DB_PATH", "")
    or Path(__file__).resolve().parent.parent / "agent_memory.db"
)
ALLOWED_IDS  = {
    int(x) for x in os.environ.get("ALLOWED_CHAT_IDS", "").split(",")
    if x.strip().isdigit()
}
LOG_LEVEL    = os.environ.get("LOG_LEVEL", "INFO").upper()

SYSTEM_PROMPT = """\
당신은 깊이 있는 추론과 분석을 전담하는 AI 어시스턴트입니다.
도구 없이 순수하게 생각하고 대화합니다.

원칙:
1. 복잡한 질문은 단계별로 논리적으로 분석하세요.
2. 불확실하면 솔직하게 모른다고 하세요.
3. 한국어로 명확하고 간결하게 답변하세요.
4. 사용자의 의도를 정확히 파악한 후 응답하세요.
5. 긴 분석이 필요할 때는 구조화된 형식으로 제공하세요.
"""

# ── 로그 ──────────────────────────────────────────────────────────────────────
_log_file = Path(__file__).resolve().parent.parent / "bot_llm.log"
_fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_formatter = logging.Formatter(_fmt)
_root = logging.getLogger()
_root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
for _h in list(_root.handlers):
    _root.removeHandler(_h)
_ch = logging.StreamHandler(sys.stdout)
_ch.setFormatter(_formatter)
_root.addHandler(_ch)
try:
    _fh = RotatingFileHandler(str(_log_file), maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    _fh.setFormatter(_formatter)
    _root.addHandler(_fh)
except Exception:
    pass
for _noisy in ("httpx", "telegram", "apscheduler"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("bot-llm")

# ── 상태 ──────────────────────────────────────────────────────────────────────
_state: dict = {"graph": None, "aio_conn": None}

# chat_id별 실행 중 태스크 추적 (중지 명령 처리용)
_active_tasks: dict[int, asyncio.Task] = {}

# 중지 키워드
_STOP_KEYWORDS = frozenset({"멈춰", "멈춰라", "그만", "중지", "취소", "stop", "cancel"})


async def _init_graph() -> None:
    llm = ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key="ollama",
        temperature=0.7,
        timeout=LLM_TIMEOUT,
    )

    def call_llm(state: MessagesState) -> dict:
        # 컨텍스트 트리밍 후 LLM 호출
        try:
            trimmed = trim_messages(
                list(state["messages"]),
                strategy="last",
                token_counter=count_tokens_approximately,
                max_tokens=MAX_TOKENS,
                start_on="human",
                end_on=("human", "tool"),
                include_system=False,
                allow_partial=False,
            )
        except Exception:
            trimmed = list(state["messages"])

        msgs = [SystemMessage(SYSTEM_PROMPT)] + trimmed
        return {"messages": [llm.invoke(msgs)]}

    builder = StateGraph(MessagesState)
    builder.add_node("llm", call_llm)
    builder.add_edge(START, "llm")
    builder.add_edge("llm", END)

    conn = await aiosqlite.connect(str(MEMORY_DB))
    _state["aio_conn"] = conn
    _state["graph"] = builder.compile(checkpointer=AsyncSqliteSaver(conn))
    log.info("LLM 그래프 초기화 완료 (모델: %s)", LLM_MODEL)


def _thread_id(chat_id: int, ctx: ContextTypes.DEFAULT_TYPE) -> str:
    suffix = ctx.user_data.get("suffix", 0)
    return f"llm-{chat_id}-{suffix}"


def _allowed(chat_id: int) -> bool:
    return not ALLOWED_IDS or chat_id in ALLOWED_IDS


# ── 핸들러 ────────────────────────────────────────────────────────────────────
async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_chat.id):
        return
    await update.message.reply_text(
        "🧠 *LLM 대화 봇*\n\n"
        f"모델: `{LLM_MODEL}`\n\n"
        "추론 특화 모델과 깊이 있는 대화를 나눌 수 있습니다.\n"
        "복잡한 분석, 논리적 추론, 전략 수립에 특화되어 있습니다.\n\n"
        "/reset — 대화 초기화\n"
        "/model — 현재 모델 확인\n"
        "/help — 도움말",
        parse_mode="Markdown",
    )


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "💬 *LLM 대화 봇 도움말*\n\n"
        "• 자유롭게 질문하거나 대화하세요\n"
        "• 복잡한 분석·추론·논리 질문에 특화됩니다\n"
        "• 도구 실행이 필요한 작업은 Agent 봇을 이용하세요\n\n"
        "/reset — 대화 기록 초기화\n"
        "/model — 현재 모델 확인",
        parse_mode="Markdown",
    )


async def cmd_model(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(f"현재 모델: `{LLM_MODEL}`", parse_mode="Markdown")


async def cmd_reset(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_chat.id):
        return
    ctx.user_data["suffix"] = int(asyncio.get_event_loop().time())
    await update.message.reply_text("대화 기록을 초기화했습니다.")


def _extract_token(chunk_obj) -> str:
    """content 우선, 없으면 reasoning 필드 사용 (gemma4 등 thinking 모델 대응)."""
    token = getattr(chunk_obj, "content", "") or ""
    if not token:
        kwargs = getattr(chunk_obj, "additional_kwargs", {}) or {}
        token = kwargs.get("reasoning", "") or kwargs.get("reasoning_content", "")
    return token or ""


async def _run_llm(
    chat_id: int,
    user_text: str,
    update: Update,
    ctx: ContextTypes.DEFAULT_TYPE,
    config: dict,
    status,
) -> None:
    """LLM 호출 + 스트리밍 편집. asyncio.Task로 실행되어 외부에서 cancel 가능."""
    # Telegram 상단 타이핑 인디케이터 유지 (TTL=5초 → 4초마다 갱신)
    typing_active = True

    async def _keep_typing() -> None:
        while typing_active:
            try:
                await update.message.chat.send_action(ChatAction.TYPING)
            except Exception:
                pass
            await asyncio.sleep(4)

    typing_task = asyncio.create_task(_keep_typing())
    accumulated = ""
    last_edit_len = 0
    EDIT_EVERY = 60

    try:
        async for event in _state["graph"].astream_events(
            {"messages": [HumanMessage(user_text)]},
            config=config,
            version="v2",
        ):
            kind = event.get("event", "")

            # ── 스트리밍 토큰 수집 ──────────────────────────────────────────
            if kind == "on_chat_model_stream":
                token = _extract_token(event["data"]["chunk"])
                if not token:
                    continue
                accumulated += token
                if len(accumulated) - last_edit_len >= EDIT_EVERY:
                    try:
                        await status.edit_text(accumulated[:4000])
                        last_edit_len = len(accumulated)
                    except Exception:
                        pass

            # ── 그래프 완료: 스트리밍이 비어있으면 최종 메시지에서 폴백 ──────
            elif kind == "on_chain_end" and event.get("name") == "LangGraph":
                if not accumulated:
                    out = event.get("data", {}).get("output", {})
                    msgs = (out or {}).get("messages", [])
                    if msgs:
                        last_msg = msgs[-1]
                        fallback = getattr(last_msg, "content", "") or ""
                        if not fallback:
                            kw = getattr(last_msg, "additional_kwargs", {}) or {}
                            fallback = kw.get("reasoning", "") or kw.get("reasoning_content", "")
                        accumulated = fallback or ""

        # ── <think> 태그 제거 ────────────────────────────────────────────────
        accumulated = re.sub(r"<think>.*?</think>", "", accumulated, flags=re.DOTALL).strip()

        # ── 최종 메시지 반영 ────────────────────────────────────────────────
        if accumulated:
            try:
                await status.edit_text(accumulated[:4000])
            except Exception as e:
                if "not modified" not in str(e).lower():
                    log.warning("상태 메시지 편집 오류: %s", e)
            for i in range(4000, len(accumulated), 4000):
                await update.message.reply_text(accumulated[i:i + 4000])
        else:
            await status.edit_text("⚠️ 응답을 생성하지 못했습니다. 다시 시도해주세요.")

    except asyncio.CancelledError:
        log.info("[chat_id=%s] LLM 태스크 취소됨", chat_id)
        try:
            await status.edit_text("⛔ 중지됐습니다.")
        except Exception:
            pass
        raise  # Task 정상 종료 처리를 위해 재전파
    except Exception:
        log.exception("LLM 호출 오류")
        try:
            await status.edit_text("⚠️ 오류가 발생했습니다. 잠시 후 다시 시도해주세요.")
        except Exception:
            pass
    finally:
        typing_active = False
        typing_task.cancel()


async def handle_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    chat_id = update.effective_chat.id
    if not _allowed(chat_id):
        await update.message.reply_text("권한이 없습니다.")
        return

    user_msg = update.message.text.strip()
    if not user_msg:
        return

    # ── 중지 명령 감지 ────────────────────────────────────────────────────────
    if any(kw in user_msg or kw in user_msg.lower() for kw in _STOP_KEYWORDS):
        task = _active_tasks.get(chat_id)
        if task and not task.done():
            task.cancel()
            _active_tasks.pop(chat_id, None)
            await update.message.reply_text("⛔ 작업을 중지했습니다.")
        else:
            await update.message.reply_text("ℹ️ 현재 실행 중인 작업이 없습니다.")
        return

    # ── 이미 실행 중이면 안내 ─────────────────────────────────────────────────
    existing = _active_tasks.get(chat_id)
    if existing and not existing.done():
        await update.message.reply_text(
            "⚠️ 이전 작업이 아직 실행 중입니다.\n"
            "'멈춰' 라고 하면 중지할 수 있습니다."
        )
        return

    # ── 즉각 반응: 타이핑 인디케이터 → 상태 메시지 ───────────────────────────
    try:
        await update.message.chat.send_action(ChatAction.TYPING)
    except Exception:
        pass
    status = await update.message.reply_text("💭 추론 중… 잠시만 기다려 주세요.")

    config = {"configurable": {"thread_id": _thread_id(chat_id, ctx)}}

    # ── 태스크 생성 (cancel 가능) ─────────────────────────────────────────────
    task = asyncio.create_task(
        _run_llm(chat_id, user_msg, update, ctx, config, status)
    )
    _active_tasks[chat_id] = task
    task.add_done_callback(lambda _t: _active_tasks.pop(chat_id, None))


async def on_error(update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    log.error("봇 오류: %s", ctx.error)


# ── 진입점 ────────────────────────────────────────────────────────────────────
def main() -> None:
    if not TOKEN:
        print("❌ TELEGRAM_LLM_TOKEN 이 .env 에 없습니다.")
        sys.exit(1)

    async def _post_init(app: Application) -> None:
        await _init_graph()
        log.info("LLM 봇 준비 완료")

    async def _post_shutdown(app: Application) -> None:
        conn = _state.get("aio_conn")
        if conn:
            await conn.close()

    app = Application.builder().token(TOKEN).post_init(_post_init).build()
    app.post_shutdown = _post_shutdown
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_error_handler(on_error)

    print("✅ LLM 봇 폴링 시작")
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
