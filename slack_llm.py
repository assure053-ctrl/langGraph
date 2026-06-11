"""
Slack LLM 대화 봇 — 추론 특화 모델 전용 채널 (도구 없음)

기능:
- 도구 없이 순수 대화·분석·추론 전담
- 추론 특화 모델 사용 (qwen3:32b 기본)
- 대화 히스토리 SQLite 영구 저장 (thread_id: llm-{channel_id}-{suffix})
- Socket Mode 동작

환경변수 (.env):
    SLACK_BOT_TOKEN_LLM=xoxb-...
    SLACK_APP_TOKEN_LLM=xapp-...
    ALLOWED_CHANNEL_IDS_LLM=C01234,D05678
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import aiosqlite
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.messages import SystemMessage, HumanMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler

# ── 설정 ──────────────────────────────────────────────────────────────────────
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN_LLM", "").strip()
SLACK_APP_TOKEN = os.environ.get("SLACK_APP_TOKEN_LLM", "").strip()
LLM_BASE_URL    = (
    os.environ.get("LLM_REASONING_BASE_URL", "").strip()
    or os.environ.get("LLM_BASE_URL", "http://192.168.0.201:11435/v1")
)
#LLM_MODEL       = os.environ.get("LLM_MODEL_REASONING", "qwen3:32b")
#LLM_TIMEOUT     = int(os.environ.get("LLM_TIMEOUT", "600"))
#MAX_TOKENS      = int(os.environ.get("LLM_MAX_INPUT_TOKENS", "8000"))

LLM_MODEL       = "qwen3:32b"
LLM_TIMEOUT     = int(600)
MAX_TOKENS      = int(8000)

MEMORY_DB       = Path(
    os.environ.get("MEMORY_DB_PATH", "")
    or Path(__file__).resolve().parent / "agent_memory.db"
)
ALLOWED_CHANNEL_IDS: set[str] = {
    x.strip()
    for x in os.environ.get("ALLOWED_CHANNEL_IDS_LLM", "").split(",")
    if x.strip()
}
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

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
_log_file = Path(__file__).resolve().parent / "slack_llm.log"
_root = logging.getLogger()
_root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
for _h in list(_root.handlers):
    _root.removeHandler(_h)
_root.addHandler(logging.StreamHandler(sys.stdout))
try:
    _root.addHandler(
        RotatingFileHandler(str(_log_file), maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    )
except Exception:
    pass
for _noisy in ("httpx", "slack_bolt", "slack_sdk", "apscheduler"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("slack-llm")

# ── 토큰 검증 ──────────────────────────────────────────────────────────────────
if not SLACK_BOT_TOKEN:
    print("❌ SLACK_BOT_TOKEN_LLM 이 .env 에 설정되지 않았습니다.")
    sys.exit(1)
if not SLACK_APP_TOKEN:
    print("❌ SLACK_APP_TOKEN_LLM 이 .env 에 설정되지 않았습니다.")
    sys.exit(1)

# ── 상태 ──────────────────────────────────────────────────────────────────────
_state: dict = {"graph": None, "aio_conn": None}

# channel_id별 thread_suffix 메모리 저장 (재시작 시 초기화됨)
_suffix_map: dict[str, int] = {}

# channel_id별 실행 중 태스크 추적
_active_tasks: dict[str, asyncio.Task] = {}


def _allowed(channel_id: str) -> bool:
    return not ALLOWED_CHANNEL_IDS or channel_id in ALLOWED_CHANNEL_IDS


def _thread_id(channel_id: str) -> str:
    suffix = _suffix_map.get(channel_id, 0)
    return f"llm-{channel_id}-{suffix}"


async def _init_graph() -> None:
    llm = ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key="ollama",
        temperature=0.7,
        timeout=LLM_TIMEOUT,
    )

    async def call_llm(state: MessagesState) -> dict:
        """async로 LLM 호출 — 이벤트 루프 블로킹 방지."""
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
        response = await llm.ainvoke(msgs)  # 비동기 호출 — ack 타임아웃 방지
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("llm", call_llm)
    builder.add_edge(START, "llm")
    builder.add_edge("llm", END)

    conn = await aiosqlite.connect(str(MEMORY_DB))
    _state["aio_conn"] = conn
    _state["graph"] = builder.compile(checkpointer=AsyncSqliteSaver(conn))
    log.info("LLM 그래프 초기화 완료 (모델: %s)", LLM_MODEL)


# ── 메시지 처리 ────────────────────────────────────────────────────────────────
async def _run_llm(channel_id: str, text: str, thread_ts: str | None, client) -> None:
    """LLM 호출 후 Slack 결과 전송. 스트리밍으로 실시간 편집."""
    config = {"configurable": {"thread_id": _thread_id(channel_id)}}

    # 상태 메시지 전송
    try:
        result = await client.chat_postMessage(
            channel=channel_id,
            text="⏳",
            **({"thread_ts": thread_ts} if thread_ts else {}),
        )
        status_ts = result.get("ts")
    except Exception:
        status_ts = None

    accumulated = ""
    last_edit_len = 0
    EDIT_EVERY = 80  # N 글자마다 편집 (Slack rate limit 방지)

    try:
        async for event in _state["graph"].astream_events(
            {"messages": [HumanMessage(text)]},
            config=config,
            version="v2",
        ):
            if event["event"] != "on_chat_model_stream":
                continue
            chunk = event["data"]["chunk"].content
            if not chunk:
                continue
            accumulated += chunk
            if status_ts and len(accumulated) - last_edit_len >= EDIT_EVERY:
                try:
                    await client.chat_update(
                        channel=channel_id,
                        ts=status_ts,
                        text=accumulated[:3000],
                    )
                    last_edit_len = len(accumulated)
                except Exception:
                    pass

        # 최종 텍스트 반영
        if accumulated:
            if status_ts:
                try:
                    await client.chat_update(
                        channel=channel_id,
                        ts=status_ts,
                        text=accumulated[:3000],
                    )
                except Exception:
                    pass
            # 3000자 초과 시 추가 메시지로 분할
            for i in range(3000, len(accumulated), 3000):
                await client.chat_postMessage(
                    channel=channel_id,
                    text=accumulated[i:i + 3000],
                    **({"thread_ts": thread_ts} if thread_ts else {}),
                )
        else:
            if status_ts:
                await client.chat_update(channel=channel_id, ts=status_ts, text="(응답 없음)")

    except asyncio.CancelledError:
        if status_ts:
            await client.chat_update(channel=channel_id, ts=status_ts, text="⛔ 중지됨")
    except Exception as e:
        log.exception("LLM 호출 오류")
        if status_ts:
            try:
                await client.chat_update(
                    channel=channel_id, ts=status_ts,
                    text=f"오류가 발생했습니다: {e}"
                )
            except Exception:
                pass


# ── Slack 앱 ──────────────────────────────────────────────────────────────────
app = AsyncApp(token=SLACK_BOT_TOKEN)


def _mask_cid(cid: str) -> str:
    """채널 ID 끝 4자리만 노출 (로그용)."""
    return f"***{cid[-4:]}" if len(cid) >= 4 else "***"


@app.command("/start")
async def cmd_start(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/start] channel=%s", _mask_cid(channel_id))
    if not _allowed(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다. 허용된 채널에서 사용해주세요.")
        return
    await client.chat_postMessage(
        channel=channel_id,
        text=(
            f"🧠 *LLM 대화 봇*\n\n"
            f"모델: `{LLM_MODEL}`\n\n"
            "추론 특화 모델과 깊이 있는 대화를 나눌 수 있습니다.\n"
            "복잡한 분석, 논리적 추론, 전략 수립에 특화되어 있습니다.\n\n"
            "`/reset` — 대화 초기화\n"
            "`/model` — 현재 모델 확인\n"
            "`/help` — 도움말"
        ),
    )


@app.command("/help")
async def cmd_help(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/help] channel=%s", _mask_cid(channel_id))
    if not _allowed(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다. 허용된 채널에서 사용해주세요.")
        return
    await client.chat_postMessage(
        channel=channel_id,
        text=(
            "💬 *LLM 대화 봇 도움말*\n\n"
            "• 자유롭게 질문하거나 대화하세요\n"
            "• 복잡한 분석·추론·논리 질문에 특화됩니다\n"
            "• 도구 실행이 필요한 작업은 Agent 봇을 이용하세요\n\n"
            "`/reset` — 대화 기록 초기화\n"
            "`/model` — 현재 모델 확인"
        ),
    )


@app.command("/model")
async def cmd_model(ack, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/model] channel=%s", _mask_cid(channel_id))
    await client.chat_postMessage(channel=channel_id, text=f"현재 모델: `{LLM_MODEL}`")


@app.command("/reset")
async def cmd_reset(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/reset] channel=%s", _mask_cid(channel_id))
    if not _allowed(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다. 허용된 채널에서 사용해주세요.")
        return
    _suffix_map[channel_id] = _suffix_map.get(channel_id, 0) + 1
    await client.chat_postMessage(channel=channel_id, text="대화 기록을 초기화했습니다.")


@app.command("/skill")
async def cmd_skill(ack, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/skill] channel=%s", _mask_cid(channel_id))
    await client.chat_postMessage(
        channel=channel_id,
        text=(
            "ℹ️ `/skill` 명령어는 *Agent 봇*에서 사용 가능합니다.\n\n"
            "Agent 봇에서 `/skill <이름> <내용>` 형태로 사용해주세요."
        ),
    )


@app.command("/skills")
async def cmd_skills(ack, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/skills] channel=%s", _mask_cid(channel_id))
    await client.chat_postMessage(
        channel=channel_id,
        text=(
            "ℹ️ `/skills` 명령어는 *Agent 봇*에서 사용 가능합니다.\n\n"
            "스킬 목록은 Agent 봇에서 `/skills`를 입력하세요."
        ),
    )


@app.command("/stop")
async def cmd_stop(ack, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/stop] channel=%s", _mask_cid(channel_id))
    task = _active_tasks.get(channel_id)
    if task and not task.done():
        task.cancel()
        _active_tasks.pop(channel_id, None)
        await client.chat_postMessage(channel=channel_id, text="⏹ 진행 중인 응답을 중단했습니다.")
    else:
        await client.chat_postMessage(channel=channel_id, text="현재 실행 중인 작업이 없습니다.")


@app.event("app_mention")
async def handle_mention(event, client):
    import re
    channel_id = event.get("channel", "")
    if not _allowed(channel_id):
        return
    text = re.sub(r"<@[A-Z0-9]+>", "", event.get("text", "")).strip()
    if not text:
        return
    # thread_ts: 이미 스레드 안 메시지면 그 스레드에 답글, 아니면 None(새 메시지)
    thread_ts = event.get("thread_ts")
    t = asyncio.create_task(_run_llm(channel_id, text, thread_ts, client))
    _active_tasks[channel_id] = t
    t.add_done_callback(lambda _: _active_tasks.pop(channel_id, None))


@app.message("")
async def handle_message(message, client):
    """DM 또는 허용된 채널 메시지 처리.

    - DM (채널 ID가 'D'로 시작): 모든 메시지 처리
    - 채널: ALLOWED_CHANNEL_IDS에 명시된 채널만 처리
      (ALLOWED_CHANNEL_IDS가 비어 있으면 채널 메시지 무시 — app_mention 이벤트 사용)
    - @멘션이 포함된 메시지는 app_mention 이벤트 핸들러가 처리하므로 여기서 무시
    """
    channel_id = message.get("channel", "")
    if not _allowed(channel_id):
        return
    if message.get("bot_id"):
        return

    text = (message.get("text") or "").strip()
    if not text:
        return

    # 채널 메시지 처리 여부 결정
    if not channel_id.startswith("D"):
        if not ALLOWED_CHANNEL_IDS:
            # 허용 채널 목록이 없으면 채널 메시지는 무시 (app_mention 이벤트로만 처리)
            return
        # @멘션이 포함된 메시지는 app_mention 이벤트 핸들러가 처리하므로 중복 방지
        if re.search(r"<@[A-Z0-9]+>", text):
            return

    thread_ts = message.get("thread_ts")
    t = asyncio.create_task(_run_llm(channel_id, text, thread_ts, client))
    _active_tasks[channel_id] = t
    t.add_done_callback(lambda _: _active_tasks.pop(channel_id, None))


@app.error
async def on_error(error, body):
    log.exception(f"Slack 오류: {error}")


# ── 진입점 ────────────────────────────────────────────────────────────────────
async def _async_main() -> None:
    await _init_graph()
    log.info("✅ LLM 봇 준비 완료 (모델: %s)", LLM_MODEL)
    handler = AsyncSocketModeHandler(app, SLACK_APP_TOKEN)
    try:
        await handler.start_async()
    finally:
        conn = _state.get("aio_conn")
        if conn:
            await conn.close()
        await handler.close_async()


def main() -> None:
    print(f"🚀 Slack LLM 봇 시작 (모델: {LLM_MODEL})")
    print(f"   LLM: {LLM_BASE_URL}")
    print(f"   DB:  {MEMORY_DB}")
    if ALLOWED_CHANNEL_IDS:
        print(f"   허용 채널: {ALLOWED_CHANNEL_IDS}")
    else:
        print("   ⚠️ ALLOWED_CHANNEL_IDS_LLM 미설정 — 전체 허용")
    print("✅ Socket Mode 시작. Ctrl+C 로 종료.")
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
