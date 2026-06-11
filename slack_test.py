"""Slack 최소 테스트 — @app.message() 방식"""
import asyncio
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent / ".env")

SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
SLACK_APP_TOKEN = os.environ.get("SLACK_APP_TOKEN", "")

from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler

app = AsyncApp(token=SLACK_BOT_TOKEN)


# 방식 1: @app.message — 모든 텍스트 메시지 캐치
@app.message("")
async def catch_all_messages(message, say):
    print(f"\n✅ [message] 수신: {message}")
    await say("받았습니다!")


# 방식 2: @app.event — 이벤트 타입으로 캐치
@app.event({"type": "message", "channel_type": "im"})
async def catch_dm_events(event, say):
    print(f"\n✅ [event/im] 수신: {event}")


# 처리 안 된 이벤트도 로그로 출력
@app.error
async def on_error(error, body):
    print(f"\n❌ 에러: {error}")
    print(f"   body: {str(body)[:200]}")


async def main():
    print("⚡ 연결 시도 중...")
    handler = AsyncSocketModeHandler(app, SLACK_APP_TOKEN)
    await handler.start_async()


if __name__ == "__main__":
    asyncio.run(main())
