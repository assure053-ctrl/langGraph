"""
browser-use + langchain_openai ChatOpenAI (vllm-glm 연동) 버전
pip install browser-use langchain-openai

서버: 192.168.0.201:8004 (vllm-glm)
모델: GLM-4.6V-Flash (비전 + tool calling)
"""
import asyncio
import os
from dotenv import load_dotenv
from browser_use import Agent
from browser_use.browser.profile import BrowserProfile
from browser_use.llm.openai.chat import ChatOpenAI

load_dotenv()

LLM_BASE_URL = os.getenv("BROWSER_LLM_BASE_URL", "http://192.168.0.201:8004/v1")
LLM_MODEL = os.getenv("BROWSER_MODEL", "/models/glm-4.6v-flash")


def build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key="dummy",
        temperature=0.0,
        max_completion_tokens=2048,
    )


async def run_browser_task(task: str, headless: bool = False) -> str:
    profile = BrowserProfile(headless=headless)
    agent = Agent(
        task=task,
        llm=build_llm(),
        browser_profile=profile,
        max_actions_per_step=4,
        max_failures=3,
    )
    try:
        result = await agent.run(max_steps=30)
        return result.final_result() or "작업 완료 (결과 없음)"
    finally:
        if agent.browser_session:
            await agent.browser_session.stop()


async def main():
    print(f"=== browser-use (vllm-glm: {LLM_BASE_URL}) ===")
    print(f"모델: {LLM_MODEL}")
    print("종료: Ctrl+C\n")

    while True:
        task = input("작업 입력 (예: 구글에서 파이썬 최신 버전 검색해줘): ").strip()
        if not task:
            continue
        headless_input = input("창 숨기기? (y/N): ").strip().lower()
        headless = headless_input == "y"

        print("\n실행 중 (로컬 모델은 느릴 수 있음)...\n")
        try:
            result = await run_browser_task(task, headless=headless)
            print(f"\n[결과]\n{result}\n")
        except Exception as e:
            print(f"[오류] {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
