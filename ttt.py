
from langchain_ollama import ChatOllama
from browser_use import Agent
import asyncio

async def main():
    # 192.168.0.201 서버의 gemma4:31b 모델 설정
    llm = ChatOllama(
        model='gemma4:31b',
        base_url='http://192.168.0.201:11434',
    )
    # browser-use 호환성을 위해 provider 속성 강제 추가
    # llm.provider = 'ollama'
    
    agent = Agent(
        task='Search for the latest AI news on Google and summarize it.',
        llm=llm,
    )
    
    result = await agent.run()
    print(result)

if __name__ == '__main__':
    asyncio.run(main())
