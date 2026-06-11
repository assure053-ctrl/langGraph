"""
Voice 알람 봇 — 음성 메시지 수신·변환·기록·알림 채널

기능:
- 음성 메시지 / 오디오 파일 수신
- OpenAI Whisper API 로 텍스트 변환 (로컬 Whisper 엔드포인트도 지원)
- 빠른 LLM 으로 핵심 요약 생성
- voice_logs/ 에 타임스탬프 파일로 기록 저장
- /start, /help, /logs (최근 기록 조회)

환경 변수:
  TELEGRAM_VOICE_TOKEN   — 이 봇 전용 토큰 (필수)
  OPENAI_API_KEY         — Whisper 호출용 (없으면 변환 생략)
  WHISPER_BASE_URL       — 로컬 Whisper 서버 주소 (비우면 OpenAI 공식)
  VOICE_LOG_DIR          — 기록 저장 경로 (기본: ./voice_logs)
  LLM_BASE_URL           — 요약용 LLM 주소
  MODEL_NAME             — 요약용 빠른 모델 (기본: qwen3:14b)
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Windows cp949 출력 깨짐 방지
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ContextTypes, filters,
)

# ── 설정 ──────────────────────────────────────────────────────────────────────
TOKEN          = os.environ.get("TELEGRAM_VOICE_TOKEN", "").strip()
LLM_BASE_URL   = os.environ.get("LLM_BASE_URL", "http://192.168.0.201:11435/v1")
LLM_MODEL      = os.environ.get("MODEL_NAME", "qwen3:14b")   # 요약은 빠른 모델
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
WHISPER_BASE   = os.environ.get("WHISPER_BASE_URL", "").strip()
VOICE_LOG_DIR  = Path(
    os.environ.get("VOICE_LOG_DIR", "")
    or Path(__file__).resolve().parent.parent / "voice_logs"
)
ALLOWED_IDS    = {
    int(x) for x in os.environ.get("ALLOWED_CHAT_IDS", "").split(",")
    if x.strip().isdigit()
}
LOG_LEVEL      = os.environ.get("LOG_LEVEL", "INFO").upper()

# ── 로그 ──────────────────────────────────────────────────────────────────────
_log_file = Path(__file__).resolve().parent.parent / "bot_voice.log"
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
log = logging.getLogger("bot-voice")

VOICE_LOG_DIR.mkdir(parents=True, exist_ok=True)


# ── Whisper 변환 ──────────────────────────────────────────────────────────────
async def _transcribe(audio_path: Path, suffix: str) -> str:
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
    """빠른 모델로 변환 텍스트 한 문장 요약. 실패해도 빈 문자열 반환."""
    if len(text) < 30:
        return ""
    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            base_url=LLM_BASE_URL,
            api_key="ollama",
            temperature=0.3,
            timeout=60,
        )
        prompt = f"다음 음성 녹음 내용을 핵심만 한 문장으로 요약하세요:\n\n{text[:3000]}"
        result = await llm.ainvoke([HumanMessage(prompt)])
        return result.content.strip()
    except Exception as e:
        log.warning("요약 실패: %s", e)
        return ""


# ── 기록 저장 ──────────────────────────────────────────────────────────────────
def _save_log(chat_id: int, text: str, summary: str, duration_sec: int | None) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = VOICE_LOG_DIR / f"{ts}_{chat_id}.txt"
    lines = [
        f"시간: {datetime.now().isoformat()}",
        f"채팅: {chat_id}",
        f"길이: {duration_sec}초" if duration_sec else "길이: 알 수 없음",
        f"",
        f"[변환]",
        text,
        f"",
        f"[요약]",
        summary or "(요약 없음)",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path


# ── 공통 유틸 ──────────────────────────────────────────────────────────────────
def _allowed(chat_id: int) -> bool:
    return not ALLOWED_IDS or chat_id in ALLOWED_IDS


# ── 핸들러 ────────────────────────────────────────────────────────────────────
async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_chat.id):
        return
    whisper_status = "✅ 연결됨" if OPENAI_API_KEY else "⚠️ OPENAI_API_KEY 미설정"
    await update.message.reply_text(
        "🎙️ *Voice 알람 봇*\n\n"
        "음성 메시지를 보내면 자동으로:\n"
        "1️⃣ 텍스트로 변환 (Whisper)\n"
        "2️⃣ 핵심 내용 요약\n"
        "3️⃣ `voice_logs/` 에 기록 저장\n\n"
        f"Whisper: {whisper_status}\n"
        f"요약 모델: `{LLM_MODEL}`\n\n"
        "음성 메시지를 보내보세요!",
        parse_mode="Markdown",
    )


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🎙️ *Voice 봇 도움말*\n\n"
        "• 음성 메시지 → 자동 변환 + 요약\n"
        "• 오디오 파일 (.mp3, .m4a, .wav 등)도 지원\n"
        "• 기록은 `voice_logs/` 폴더에 날짜별 저장\n\n"
        "/logs — 최근 기록 10개 조회",
        parse_mode="Markdown",
    )


async def cmd_logs(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """최근 voice 기록 파일 목록 반환."""
    if not _allowed(update.effective_chat.id):
        return
    files = sorted(VOICE_LOG_DIR.glob("*.txt"), reverse=True)[:10]
    if not files:
        await update.message.reply_text("저장된 기록이 없습니다.")
        return

    lines = ["📂 *최근 Voice 기록*\n"]
    for f in files:
        ts_part = f.stem[:15]  # YYYYmmdd_HHMMSS
        try:
            dt = datetime.strptime(ts_part, "%Y%m%d_%H%M%S").strftime("%m/%d %H:%M:%S")
        except ValueError:
            dt = ts_part
        # 요약 한 줄만 읽기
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

    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


async def handle_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """음성 메시지 또는 오디오 파일 처리."""
    if not _allowed(update.effective_chat.id):
        await update.message.reply_text("권한이 없습니다.")
        return

    msg = update.message
    voice = msg.voice or msg.audio
    if not voice:
        return

    duration = getattr(voice, "duration", None)
    await msg.chat.send_action(ChatAction.TYPING)
    status = await msg.reply_text("🎙️ 음성 처리 중...")

    tmp_path: Path | None = None
    try:
        # 1. 파일 다운로드
        file_obj = await ctx.bot.get_file(voice.file_id)
        suffix = ".ogg" if msg.voice else ".mp3"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        await file_obj.download_to_drive(str(tmp_path))

        # 2. Whisper 변환
        text = await _transcribe(tmp_path, suffix)

        # 3. LLM 요약
        summary = await _summarize(text)

        # 4. 로컬 기록 저장
        log_path = _save_log(update.effective_chat.id, text, summary, duration)

        # 5. 응답 메시지 조립
        dur_str = f"{duration}초" if duration else ""
        header = f"📝 *변환 결과*" + (f" ({dur_str})" if dur_str else "")
        reply_parts = [header, "", text or "(변환 결과 없음)"]
        if summary:
            reply_parts += ["", "💡 *요약*", summary]
        reply_parts += ["", f"🕐 `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"]
        reply = "\n".join(reply_parts)

        # 4096자 초과 시 분할
        if len(reply) > 4000:
            await status.edit_text(reply[:4000], parse_mode="Markdown")
            for chunk in (reply[i : i + 4000] for i in range(4000, len(reply), 4000)):
                await msg.reply_text(chunk)
        else:
            await status.edit_text(reply, parse_mode="Markdown")

        log.info(
            "음성 변환 완료 [chat_id=%s, len=%d, file=%s]",
            update.effective_chat.id, len(text), log_path.name,
        )

    except Exception:
        log.exception("음성 처리 오류")
        await status.edit_text("음성 처리 중 오류가 발생했습니다.")
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


async def on_error(update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    log.error("봇 오류: %s", ctx.error)


# ── 진입점 ────────────────────────────────────────────────────────────────────
def main() -> None:
    if not TOKEN:
        print("❌ TELEGRAM_VOICE_TOKEN 이 .env 에 없습니다.")
        sys.exit(1)

    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("logs", cmd_logs))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_error_handler(on_error)

    print("✅ Voice 봇 폴링 시작")
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
