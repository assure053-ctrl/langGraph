"""
browser-use + browser-use 내장 ChatGoogle (Cloud LLM) 버전
pip install browser-use google-genai
"""
import asyncio
import os
from dotenv import load_dotenv
from browser_use import Agent
from browser_use.browser.profile import BrowserProfile
from browser_use.llm.google.chat import ChatGoogle

load_dotenv()


def build_llm() -> ChatGoogle:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(".env에 GEMINI_API_KEY를 설정해주세요.")
    return ChatGoogle(
        model="gemini-2.5-flash",
        api_key=api_key,
    )


async def run_browser_task(task: str, headless: bool = False) -> str:
    profile = BrowserProfile(headless=headless)
    agent = Agent(
        task=task,
        llm=build_llm(),
        browser_profile=profile,
        use_thinking=False,
        max_failures=5,
    )
    try:
        result = await agent.run()
        return result.final_result() or "작업 완료 (결과 없음)"
    finally:
        if agent.browser_session:
            await agent.browser_session.stop()


async def main():
    print("=== browser-use Cloud (ChatGoogle / Gemini 2.5 Flash) ===")
    print("종료: Ctrl+C\n")

    while True:
        task = input("작업 입력 (예: 네이버에서 오늘 날씨 검색해줘): ").strip()
        if not task:
            continue
        headless_input = input("창 숨기기? (y/N): ").strip().lower()
        headless = headless_input == "y"

        print("\n실행 중...\n")
        try:
            result = await run_browser_task(task, headless=headless)
            print(f"\n[결과]\n{result}\n")
        except Exception as e:
            print(f"[오류] {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
