"""
LangGraph 기반 Playwright 브라우저 에이전트 (Ollama, 로컬 LLM)
- DOM 인터랙티브 요소를 텍스트로 추출 → Ollama가 JSON 액션 결정 → Playwright 실행
- API 키 불필요. 로컬에서 동작. .env의 OLLAMA_MODEL 사용.

설치:
  pip install playwright langgraph langchain-ollama python-dotenv
  playwright install chromium
  ollama pull qwen2.5:7b  (또는 gemma2, llama3.1 등)
"""
import asyncio
import json
import os
import re
from typing import Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from playwright.async_api import async_playwright, Page

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# JSON 응답에 강한 모델 권장: qwen2.5, llama3.1, gemma2
OLLAMA_MODEL = os.getenv("OLLAMA_BROWSER_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
MAX_STEPS = 25

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2,
    num_ctx=8192,
    format="json",  # Ollama JSON 모드
)


# ── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    task: str
    page: Page | None
    url: str
    page_title: str
    elements: list[dict]
    history: list[dict]
    next_action: dict | None
    step: int
    done: bool
    final_message: str


# ── DOM 요소 추출 ────────────────────────────────────────────────────────────

EXTRACT_ELEMENTS_JS = """
() => {
    const SELECTOR = 'a, button, input, textarea, select, [role="button"], [role="link"], [role="textbox"], [role="searchbox"]';
    const nodes = Array.from(document.querySelectorAll(SELECTOR));
    const visible = (el) => {
        const r = el.getBoundingClientRect();
        const s = window.getComputedStyle(el);
        return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
    };
    return nodes.filter(visible).slice(0, 60).map((el, i) => {
        const tag = el.tagName.toLowerCase();
        const text = (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || '').trim().slice(0, 80);
        const attrs = {};
        for (const a of ['id', 'name', 'placeholder', 'type', 'href', 'aria-label']) {
            const v = el.getAttribute(a);
            if (v) attrs[a] = v.slice(0, 80);
        }
        return { id: i + 1, tag, text, attrs };
    });
}
"""


# ── 노드 1: 관찰 ─────────────────────────────────────────────────────────────

async def observe(state: AgentState) -> AgentState:
    page = state["page"]
    try:
        state["url"] = page.url
        state["page_title"] = await page.title()
        elements = await page.evaluate(EXTRACT_ELEMENTS_JS)
        state["elements"] = elements
        print(f"[STEP {state['step']}] 👁  URL: {state['url'][:80]}")
        print(f"[STEP {state['step']}] 📋 요소 {len(elements)}개")
    except Exception as e:
        print(f"[STEP {state['step']}] ⚠️ 관찰 실패: {e}")
        state["elements"] = []
    return state


# ── 노드 2: 계획 (Ollama) ────────────────────────────────────────────────────

PLANNER_PROMPT_TEMPLATE = """당신은 웹 브라우저 자동화 에이전트입니다. 단일 JSON 객체만 응답하세요.

## 사용 가능한 액션
{{"action": "navigate", "url": "https://...", "reason": "..."}}
{{"action": "click", "id": 요소ID, "reason": "..."}}
{{"action": "fill", "id": 요소ID, "text": "입력텍스트", "reason": "..."}}
{{"action": "press", "key": "Enter", "reason": "..."}}
{{"action": "scroll", "direction": "down", "reason": "..."}}
{{"action": "wait", "seconds": 2, "reason": "..."}}
{{"action": "extract_text", "reason": "..."}}
{{"action": "done", "message": "결과 요약", "reason": "..."}}

## 규칙
- 응답은 JSON 객체 하나만. 다른 텍스트 절대 금지.
- 클릭/입력은 아래 요소 목록의 id 사용.
- about:blank이면 navigate 부터.

## 작업
{task}

## 현재 URL
{url}

## 페이지 제목
{title}

## 요소 목록
{elements}

## 최근 액션
{history}

JSON 객체 하나로 다음 액션을 응답하세요.
"""


def _format_elements(elements: list[dict]) -> str:
    if not elements:
        return "(없음)"
    lines = []
    for el in elements[:50]:
        attrs = " ".join(f'{k}="{v}"' for k, v in el.get("attrs", {}).items())
        line = f"[{el['id']}] <{el['tag']} {attrs}> {el.get('text', '')[:50]}"
        lines.append(line.strip())
    return "\n".join(lines)


async def plan(state: AgentState) -> AgentState:
    prompt = PLANNER_PROMPT_TEMPLATE.format(
        task=state["task"],
        url=state["url"] or "about:blank",
        title=state["page_title"] or "(없음)",
        elements=_format_elements(state["elements"]),
        history=json.dumps(state["history"][-5:], ensure_ascii=False, indent=2) if state["history"] else "(없음)",
    )

    try:
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        raw = response.content.strip()
    except Exception as e:
        print(f"[STEP {state['step']}] ⚠️ Ollama 호출 실패: {e}")
        state["next_action"] = {"action": "done", "message": f"LLM 오류: {e}"}
        return state

    # JSON 추출 (format=json이면 보통 깔끔하게 옴)
    try:
        action = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            print(f"[STEP {state['step']}] ⚠️ JSON 추출 실패: {raw[:200]}")
            state["next_action"] = {"action": "done", "message": f"파싱 실패: {raw[:200]}"}
            return state
        try:
            action = json.loads(match.group(0))
        except json.JSONDecodeError as e:
            print(f"[STEP {state['step']}] ⚠️ JSON 디코드: {e}")
            state["next_action"] = {"action": "done", "message": f"JSON 오류: {e}"}
            return state

    print(f"[STEP {state['step']}] 🧠 {action.get('action')} | {action.get('reason', '')[:80]}")
    state["next_action"] = action
    return state


# ── 노드 3: 실행 ─────────────────────────────────────────────────────────────

async def execute(state: AgentState) -> AgentState:
    page = state["page"]
    action = state["next_action"]
    if not action:
        return state

    name = action.get("action")
    log = {"step": state["step"], "action": name}

    try:
        if name == "navigate":
            url = action["url"]
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(1000)
            log["url"] = url

        elif name == "click":
            await _click_by_id(page, state["elements"], action["id"])
            await page.wait_for_timeout(800)
            log["id"] = action["id"]

        elif name == "fill":
            await _fill_by_id(page, state["elements"], action["id"], action.get("text", ""))
            log.update({"id": action["id"], "text": action.get("text", "")})

        elif name == "press":
            key = action.get("key", "Enter")
            await page.keyboard.press(key)
            await page.wait_for_timeout(1200)
            log["key"] = key

        elif name == "scroll":
            direction = action.get("direction", "down")
            delta = 600 if direction == "down" else -600
            await page.mouse.wheel(0, delta)
            await page.wait_for_timeout(500)
            log["scroll"] = direction

        elif name == "wait":
            sec = action.get("seconds", 1)
            await page.wait_for_timeout(int(sec * 1000))
            log["wait"] = sec

        elif name == "extract_text":
            text = (await page.evaluate("document.body.innerText"))[:4000]
            log["text_excerpt"] = text[:300]
            state["history"].append({"step": state["step"], "action": "extract_text", "content": text})
            state["step"] += 1
            return state

        elif name == "done":
            state["done"] = True
            state["final_message"] = action.get("message", "작업 완료")
            log["message"] = state["final_message"]

        else:
            log["error"] = f"unknown action: {name}"

    except Exception as e:
        print(f"[STEP {state['step']}] ❌ 실행 오류: {e}")
        log["error"] = str(e)

    state["history"].append(log)
    state["step"] += 1
    return state


# ── Playwright 헬퍼 ──────────────────────────────────────────────────────────

async def _click_by_id(page: Page, elements: list[dict], element_id: int):
    el = next((e for e in elements if e["id"] == element_id), None)
    if not el:
        raise ValueError(f"요소 id={element_id} 없음")
    selector = _build_selector(el)
    try:
        await page.locator(selector).first.click(timeout=8000)
    except Exception:
        text = el.get("text", "").strip()
        if text:
            await page.get_by_text(text, exact=False).first.click(timeout=8000)
        else:
            raise


async def _fill_by_id(page: Page, elements: list[dict], element_id: int, text: str):
    el = next((e for e in elements if e["id"] == element_id), None)
    if not el:
        raise ValueError(f"요소 id={element_id} 없음")
    selector = _build_selector(el)
    await page.locator(selector).first.fill(text, timeout=8000)


def _build_selector(el: dict) -> str:
    tag = el["tag"]
    attrs = el.get("attrs", {})
    if "id" in attrs:
        return f'#{attrs["id"]}'
    if "name" in attrs:
        return f'{tag}[name="{attrs["name"]}"]'
    if "placeholder" in attrs:
        return f'{tag}[placeholder="{attrs["placeholder"]}"]'
    if "aria-label" in attrs:
        return f'{tag}[aria-label="{attrs["aria-label"]}"]'
    if "href" in attrs and tag == "a":
        return f'a[href="{attrs["href"]}"]'
    text = el.get("text", "").strip()
    if text:
        return f'{tag}:has-text("{text[:30]}")'
    return tag


# ── 조건부 엣지 ──────────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> Literal["continue", "end"]:
    if state["done"]:
        return "end"
    if state["step"] >= MAX_STEPS:
        state["final_message"] = f"⚠️ 최대 스텝({MAX_STEPS}) 도달"
        return "end"
    return "continue"


# ── 그래프 빌드 ──────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("observe", observe)
    g.add_node("plan", plan)
    g.add_node("execute", execute)

    g.set_entry_point("observe")
    g.add_edge("observe", "plan")
    g.add_edge("plan", "execute")
    g.add_conditional_edges("execute", should_continue, {"continue": "observe", "end": END})
    return g.compile()


graph = build_graph()


# ── 진입점 ──────────────────────────────────────────────────────────────────

async def run_task(task: str, headless: bool = False, start_url: str | None = None) -> str:
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=headless)
        context = await browser.new_context(viewport={"width": 1280, "height": 800}, locale="ko-KR")
        page = await context.new_page()
        if start_url:
            await page.goto(start_url, wait_until="domcontentloaded")

        state: AgentState = {
            "task": task,
            "page": page,
            "url": page.url,
            "page_title": "",
            "elements": [],
            "history": [],
            "next_action": None,
            "step": 1,
            "done": False,
            "final_message": "",
        }

        try:
            result = await graph.ainvoke(state, config={"recursion_limit": MAX_STEPS * 4 + 10})
            return result["final_message"] or "작업 완료 (메시지 없음)"
        finally:
            await browser.close()


# ── CLI ──────────────────────────────────────────────────────────────────────

async def main():
    print(f"=== LangGraph + Playwright (Ollama: {OLLAMA_MODEL}) ===")
    print(f"서버: {OLLAMA_BASE_URL}")
    print("※ JSON 응답 가능한 모델 권장 (qwen2.5, llama3.1, gemma2)")
    print("종료: Ctrl+C\n")

    while True:
        task = input("작업 입력: ").strip()
        if not task:
            continue
        headless = input("창 숨기기? (y/N): ").strip().lower() == "y"

        print("\n실행 중 (로컬 모델은 느릴 수 있음)...\n")
        try:
            result = await run_task(task, headless=headless)
            print(f"\n✅ [결과]\n{result}\n")
        except Exception as e:
            print(f"\n❌ [오류] {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
