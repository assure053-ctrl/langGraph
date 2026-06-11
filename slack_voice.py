"""
Slack Voice 알람 봇 — 음성 메시지 수신·변환·기록·알림 채널

기능:
- 음성/오디오 파일 수신 (Slack 파일 공유)
- OpenAI Whisper API 로 텍스트 변환 (로컬 엔드포인트 지원)
- 빠른 LLM 으로 핵심 요약 생성
- voice_logs/ 에 타임스탬프 파일로 기록 저장
- Socket Mode 동작

환경변수 (.env):
    SLACK_BOT_TOKEN_VOICE=xoxb-...
    SLACK_APP_TOKEN_VOICE=xapp-...
    ALLOWED_CHANNEL_IDS_VOICE=C01234,D05678
    OPENAI_API_KEY=sk-...          # Whisper 호출용
    WHISPER_BASE_URL=              # 로컬 Whisper 서버 (비우면 OpenAI 공식)
    VOICE_LOG_DIR=./voice_logs     # 기록 저장 경로
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler

# ── 설정 ──────────────────────────────────────────────────────────────────────
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN_VOICE", "").strip()
SLACK_APP_TOKEN = os.environ.get("SLACK_APP_TOKEN_VOICE", "").strip()
LLM_BASE_URL    = os.environ.get("LLM_BASE_URL", "http://192.168.0.201:11435/v1")
LLM_MODEL       = os.environ.get("MODEL_NAME", "qwen3:14b")
OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY", "").strip()
WHISPER_BASE    = os.environ.get("WHISPER_BASE_URL", "").strip()
VOICE_LOG_DIR   = Path(
    os.environ.get("VOICE_LOG_DIR", "")
    or Path(__file__).resolve().parent / "voice_logs"
)
ALLOWED_CHANNEL_IDS: set[str] = {
    x.strip()
    for x in os.environ.get("ALLOWED_CHANNEL_IDS_VOICE", "").split(",")
    if x.strip()
}
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# 지원 오디오 MIME 타입
AUDIO_MIMETYPES = {
    "audio/ogg", "audio/mpeg", "audio/mp4", "audio/wav",
    "audio/webm", "audio/x-m4a", "audio/aac", "audio/flac",
    "video/mp4",  # Slack이 일부 음성을 video/mp4로 보내는 경우
}

# ── 로그 ──────────────────────────────────────────────────────────────────────
_log_file = Path(__file__).resolve().parent / "slack_voice.log"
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
log = logging.getLogger("slack-voice")

VOICE_LOG_DIR.mkdir(parents=True, exist_ok=True)

# ── 토큰 검증 ──────────────────────────────────────────────────────────────────
if not SLACK_BOT_TOKEN:
    print("❌ SLACK_BOT_TOKEN_VOICE 이 .env 에 설정되지 않았습니다.")
    sys.exit(1)
if not SLACK_APP_TOKEN:
    print("❌ SLACK_APP_TOKEN_VOICE 이 .env 에 설정되지 않았습니다.")
    sys.exit(1)


# ── Whisper 변환 ──────────────────────────────────────────────────────────────
async def _transcribe(audio_path: Path) -> str:
    """OpenAI Whisper API (또는 로컬 엔드포인트)로 음성 → 텍스트 변환."""
    if not OPENAI_API_KEY:
        return "(OPENAI_API_KEY 미설정 — Whisper 변환 불가)"
    from openai import AsyncOpenAI
    client_kwargs: dict = {"api_key": OPENAI_API_KEY}
    if WHISPER_BASE:
        client_kwargs["base_url"] = WHISPER_BASE
    client = AsyncOpenAI(**client_kwargs)
    with open(audio_path, "rb") as f:
        result = await client.audio.transcriptions.create(
            model="whisper-1",
            file=(audio_path.name, f),
            language="ko",
        )
    return result.text.strip()


# ── LLM 요약 ──────────────────────────────────────────────────────────────────
async def _summarize(text: str) -> str:
    if len(text) < 30:
        return ""
    try:
        llm = ChatOpenAI(
            model=LLM_MODEL, base_url=LLM_BASE_URL,
            api_key="ollama", temperature=0.3, timeout=60,
        )
        prompt = f"다음 음성 녹음 내용을 핵심만 한 문장으로 요약하세요:\n\n{text[:3000]}"
        result = await llm.ainvoke([HumanMessage(prompt)])
        return result.content.strip()
    except Exception as e:
        log.warning("요약 실패: %s", e)
        return ""


# ── 기록 저장 ──────────────────────────────────────────────────────────────────
def _save_log(channel_id: str, text: str, summary: str, filename: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = VOICE_LOG_DIR / f"{ts}_{channel_id[-6:]}.txt"
    lines = [
        f"시간: {datetime.now().isoformat()}",
        f"채널: {channel_id}",
        f"파일: {filename}",
        "",
        "[변환]",
        text,
        "",
        "[요약]",
        summary or "(요약 없음)",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path


# ── 공통 유틸 ──────────────────────────────────────────────────────────────────
def _allowed(channel_id: str) -> bool:
    return not ALLOWED_CHANNEL_IDS or channel_id in ALLOWED_CHANNEL_IDS


async def _download_slack_file(url: str, suffix: str) -> Path | None:
    """Slack private URL 에서 파일 다운로드 → 임시 파일 경로 반환."""
    try:
        import aiohttp
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        async with aiohttp.ClientSession() as session:
            async with session.get(
                url,
                headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"},
            ) as resp:
                if resp.status == 200:
                    tmp_path.write_bytes(await resp.read())
                    return tmp_path
    except Exception as e:
        log.warning("파일 다운로드 실패: %s", e)
    return None


# ── 음성 처리 핵심 로직 ────────────────────────────────────────────────────────
async def _process_audio(
    channel_id: str,
    thread_ts: str | None,
    file_info: dict,
    client,
) -> None:
    """파일 정보를 받아 Whisper 변환 + 요약 + 저장 + Slack 전송."""
    name     = file_info.get("name", "audio")
    mimetype = file_info.get("mimetype", "")
    url      = file_info.get("url_private_download") or file_info.get("url_private", "")

    if not url:
        return

    # 상태 메시지
    try:
        result = await client.chat_postMessage(
            channel=channel_id,
            text="🎙️ 음성 처리 중...",
            **({"thread_ts": thread_ts} if thread_ts else {}),
        )
        status_ts = result.get("ts")
    except Exception:
        status_ts = None

    # 파일 확장자 추정
    ext_map = {
        "audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/mp4": ".m4a",
        "audio/wav": ".wav", "audio/webm": ".webm", "audio/x-m4a": ".m4a",
        "audio/aac": ".aac", "audio/flac": ".flac", "video/mp4": ".mp4",
    }
    suffix = ext_map.get(mimetype, Path(name).suffix or ".ogg")

    tmp_path: Path | None = None
    try:
        # 1. 다운로드
        tmp_path = await _download_slack_file(url, suffix)
        if tmp_path is None:
            raise RuntimeError("파일 다운로드 실패")

        # 2. Whisper 변환
        text = await _transcribe(tmp_path)

        # 3. LLM 요약
        summary = await _summarize(text)

        # 4. 로컬 기록 저장
        log_path = _save_log(channel_id, text, summary, name)

        # 5. 응답 조립
        header = f"📝 *변환 결과*"
        reply_parts = [header, "", text or "(변환 결과 없음)"]
        if summary:
            reply_parts += ["", "💡 *요약*", summary]
        reply_parts += ["", f"🕐 `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"]
        reply = "\n".join(reply_parts)

        if status_ts:
            await client.chat_update(
                channel=channel_id, ts=status_ts,
                text=reply[:3000],
            )
        for i in range(3000, len(reply), 3000):
            await client.chat_postMessage(
                channel=channel_id, text=reply[i:i + 3000],
                **({"thread_ts": thread_ts} if thread_ts else {}),
            )
        log.info("음성 변환 완료 [channel=%s, len=%d, file=%s]", channel_id, len(text), log_path.name)

    except Exception:
        log.exception("음성 처리 오류")
        if status_ts:
            try:
                await client.chat_update(
                    channel=channel_id, ts=status_ts,
                    text="음성 처리 중 오류가 발생했습니다.",
                )
            except Exception:
                pass
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# ── Slack 앱 ──────────────────────────────────────────────────────────────────
app = AsyncApp(token=SLACK_BOT_TOKEN)


@app.command("/start")
async def cmd_start(ack, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    if not _allowed(channel_id):
        return
    whisper_status = "✅ 연결됨" if OPENAI_API_KEY else "⚠️ OPENAI_API_KEY 미설정"
    await client.chat_postMessage(
        channel=channel_id,
        text=(
            "🎙️ *Voice 알람 봇*\n\n"
            "음성/오디오 파일을 공유하면 자동으로:\n"
            "1️⃣ 텍스트로 변환 (Whisper)\n"
            "2️⃣ 핵심 내용 요약\n"
            "3️⃣ `voice_logs/` 에 기록 저장\n\n"
            f"Whisper: {whisper_status}\n"
            f"요약 모델: `{LLM_MODEL}`\n\n"
            "음성 파일을 공유해보세요!"
        ),
    )


@app.command("/help")
async def cmd_help(ack, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    await client.chat_postMessage(
        channel=channel_id,
        text=(
            "🎙️ *Voice 봇 도움말*\n\n"
            "• 음성/오디오 파일 공유 → 자동 변환 + 요약\n"
            "• 지원 형식: ogg, mp3, m4a, wav, webm, aac, flac\n"
            "• 기록은 `voice_logs/` 폴더에 날짜별 저장\n\n"
            "`/logs` — 최근 기록 10개 조회"
        ),
    )


@app.command("/logs")
async def cmd_logs(ack, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    if not _allowed(channel_id):
        return
    files = sorted(VOICE_LOG_DIR.glob("*.txt"), reverse=True)[:10]
    if not files:
        await client.chat_postMessage(channel=channel_id, text="저장된 기록이 없습니다.")
        return
    lines = ["📂 *최근 Voice 기록*\n"]
    for f in files:
        ts_part = f.stem[:15]
        try:
            dt = datetime.strptime(ts_part, "%Y%m%d_%H%M%S").strftime("%m/%d %H:%M:%S")
        except ValueError:
            dt = ts_part
        try:
            content = f.read_text(encoding="utf-8")
            summary_line = ""
            in_summary = False
            for line in content.splitlines():
                if line == "[요약]":
                    in_summary = True
                    continue
                if in_summary and line.strip():
                    summary_line = line.strip()[:60]
                    break
        except Exception:
            summary_line = ""
        lines.append(f"• `{dt}` — {summary_line or '(요약 없음)'}")
    await client.chat_postMessage(channel=channel_id, text="\n".join(lines)[:3000])


async def _dispatch_files(event: dict, client) -> None:
    """이벤트에서 오디오 파일을 찾아 처리. 공통 로직."""
    channel_id = event.get("channel", "")
    if not _allowed(channel_id):
        return
    if event.get("bot_id"):
        return

    thread_ts = event.get("thread_ts")   # None = 스레드 없이 직접 응답

    # 이벤트에 files 배열이 있으면 바로 사용, 없으면 빈 리스트
    raw_files = event.get("files", [])
    log.info(f"[voice] 이벤트 수신 channel={channel_id} files={len(raw_files)}개")

    for f in raw_files:
        file_id  = f.get("id", "")
        mimetype = f.get("mimetype", "")
        filetype = f.get("filetype", "")

        # URL 이 없으면 files.info API 로 보완
        url = f.get("url_private_download") or f.get("url_private", "")
        if not url and file_id:
            try:
                info = await client.files_info(file=file_id)
                f = info.get("file", f)
                url = f.get("url_private_download") or f.get("url_private", "")
                mimetype = f.get("mimetype", mimetype)
                filetype = f.get("filetype", filetype)
            except Exception as e:
                log.warning(f"files.info 실패 ({file_id}): {e}")

        is_audio = (
            mimetype in AUDIO_MIMETYPES
            or filetype in ("ogg", "mp3", "mp4", "m4a", "wav", "webm", "aac", "flac")
            or mimetype.startswith("audio/")
            or mimetype.startswith("video/")   # Slack이 m4a를 video/로 보내는 경우
        )
        log.info(f"  파일: id={file_id} mime={mimetype} type={filetype} audio={is_audio} url={'있음' if url else '없음'}")

        if is_audio and url:
            asyncio.create_task(_process_audio(channel_id, thread_ts, f, client))


# ── file_share subtype 핸들러 (DM·채널 파일 공유 전용) ──────────────────────────
# Slack은 파일 공유 시 subtype="file_share" 로 보내는데,
# @app.event("message") 는 기본적으로 subtype 이벤트를 무시함.
# 반드시 subtype 을 명시해야 수신됨.
@app.event({"type": "message", "subtype": "file_share"})
async def handle_file_share(event, client):
    """파일 공유 전용 핸들러 (subtype=file_share)."""
    log.info("[voice] file_share 이벤트 도착")
    await _dispatch_files(event, client)


# ── 일반 message 이벤트 (files 포함 가능) ──────────────────────────────────────
@app.event("message")
async def handle_message(event, client):
    """일반 메시지 + 파일 첨부 처리 (subtype 없는 경우 포함)."""
    # file_share subtype 은 위 핸들러에서 처리하므로 중복 방지
    if event.get("subtype") == "file_share":
        return
    if not event.get("files"):
        return
    await _dispatch_files(event, client)


@app.event("app_mention")
async def handle_mention(event, client):
    """채널 멘션 — 음성 파일 없으면 안내 메시지."""
    channel_id = event.get("channel", "")
    if not _allowed(channel_id):
        return
    if event.get("files"):
        await _dispatch_files(event, client)
        return
    thread_ts = event.get("thread_ts")
    await client.chat_postMessage(
        channel=channel_id,
        text="🎙️ 음성/오디오 파일을 공유해주세요. `/help` 로 도움말을 확인하세요.",
        **({"thread_ts": thread_ts} if thread_ts else {}),
    )


@app.error
async def on_error(error, body):
    log.exception(f"Slack 오류: {error}")


# ── 진입점 ────────────────────────────────────────────────────────────────────
async def _async_main() -> None:
    log.info("✅ Voice 봇 준비 완료")
    handler = AsyncSocketModeHandler(app, SLACK_APP_TOKEN)
    try:
        await handler.start_async()
    finally:
        await handler.close_async()


def main() -> None:
    print("🚀 Slack Voice 봇 시작")
    print(f"   Whisper: {'활성화' if OPENAI_API_KEY else '⚠️ OPENAI_API_KEY 미설정'}")
    print(f"   요약 모델: {LLM_MODEL}")
    print(f"   로그 경로: {VOICE_LOG_DIR}")
    if ALLOWED_CHANNEL_IDS:
        print(f"   허용 채널: {ALLOWED_CHANNEL_IDS}")
    else:
        print("   ⚠️ ALLOWED_CHANNEL_IDS_VOICE 미설정 — 전체 허용")
    print("✅ Socket Mode 시작. Ctrl+C 로 종료.")
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
