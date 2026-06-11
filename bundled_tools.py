"""
번들 도구 (ReAct 에이전트의 LLM 호출 횟수 감소용)

기존 micro tool(browser_open → browser_get_text → browser_get_links 등)을
파이썬 함수로 합쳐 단일 호출로 처리. LLM 라운드트립이 5번→1~2번으로 줄어듦.

- open_and_extract: URL 열기 + 본문/표/링크 추출 한 번에
- fill_form_and_submit: 폼 필드 채우기 + 제출 + 결과 페이지 본문 반환

각 함수는 내부적으로 browser_tools의 BrowserManager를 공유.
"""
from __future__ import annotations

import asyncio
import re
from typing import Literal

from langchain_core.tools import tool

# 같은 브라우저 인스턴스 공유
from browser_tools import _mgr, _trunc


# ==========================================
# 헬퍼: 본문 추출 (boilerplate 제거)
# ==========================================
_BOILERPLATE_TAGS = [
    "script", "style", "noscript", "iframe", "header", "footer", "nav",
    "aside", "form",
]


async def _extract_main_text(page) -> str:
    """페이지에서 본문 텍스트만 추출 (스크립트/네비 등 제거).
    article > main > body 순으로 시도."""
    text = await page.evaluate(
        """
        () => {
            const drop = ['script','style','noscript','iframe','header','footer','nav','aside','form'];
            const root = document.querySelector('article')
                       || document.querySelector('main')
                       || document.body;
            if (!root) return '';
            const clone = root.cloneNode(true);
            for (const t of drop) {
                for (const el of clone.querySelectorAll(t)) el.remove();
            }
            return (clone.innerText || '').replace(/\\n{3,}/g, '\\n\\n').trim();
        }
        """
    )
    return text or ""


async def _extract_tables(page) -> str:
    """페이지의 모든 table 요소를 마크다운으로 변환 (간단 변환)."""
    tables = await page.evaluate(
        """
        () => {
            const out = [];
            for (const t of document.querySelectorAll('table')) {
                const rows = [];
                for (const tr of t.querySelectorAll('tr')) {
                    const cells = [];
                    for (const c of tr.querySelectorAll('th, td')) {
                        cells.push((c.innerText || '').trim().replace(/\\s+/g, ' '));
                    }
                    if (cells.length) rows.push(cells);
                }
                if (rows.length) out.push(rows);
            }
            return out;
        }
        """
    )
    if not tables:
        return "(테이블 없음)"
    md = []
    for i, rows in enumerate(tables, 1):
        md.append(f"\n[표 {i}]")
        for r in rows[:30]:  # 최대 30행
            md.append("| " + " | ".join(c[:60] for c in r) + " |")
    return "\n".join(md)


async def _extract_links(page, limit: int = 15) -> str:
    """페이지 링크를 추출 (browser_get_links와 동일하지만 짧게)."""
    links = await page.evaluate(
        """
        (lim) => {
            const out = [];
            const seen = new Set();
            for (const a of document.querySelectorAll('a[href]')) {
                const text = (a.innerText || '').trim().replace(/\\s+/g, ' ');
                const href = a.href;
                if (!text || text.length < 2 || href.startsWith('javascript:')) continue;
                const key = text + '|' + href;
                if (seen.has(key)) continue;
                seen.add(key);
                out.push({ text: text.slice(0, 60), href: href.slice(0, 120) });
                if (out.length >= lim) break;
            }
            return out;
        }
        """,
        limit,
    )
    if not links:
        return "(링크 없음)"
    return "\n".join(f"{i+1}. {l['text']}  →  {l['href']}" for i, l in enumerate(links))


# ==========================================
# 번들 도구 1: open_and_extract
# ==========================================
@tool
async def open_and_extract(
    url: str,
    what: Literal["본문", "표", "링크", "전체"] = "본문",
    max_chars: int = 2000,
) -> str:
    """URL 열기와 콘텐츠 추출을 단일 호출로 수행. 일반적인 페이지 정보 수집은 이 도구 1번이면 충분.

    Args:
        url: 열 URL (http(s):// 자동 보정)
        what: "본문" | "표" | "링크" | "전체" (본문+표+링크)
        max_chars: 결과 최대 길이 (기본 2000)

    Returns:
        제목 + URL + 추출된 콘텐츠

    예시:
        - 뉴스/블로그 본문 → open_and_extract("https://...", "본문")
        - 주가 표 가져오기 → open_and_extract("https://finance...", "표")
        - 페이지 탐색용 링크 → open_and_extract("https://...", "링크")
        - 모든 정보 한번에 → open_and_extract("https://...", "전체")
    """
    page = await _mgr.ensure_page()
    if not re.match(r"^https?://", url):
        url = "https://" + url
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await asyncio.sleep(0.8)
        title = await page.title()

        parts = [f"제목: {title}", f"URL: {page.url}", ""]

        if what == "본문":
            text = await _extract_main_text(page)
            parts.append("[본문]")
            parts.append(text)
        elif what == "표":
            parts.append(await _extract_tables(page))
        elif what == "링크":
            parts.append("[링크]")
            parts.append(await _extract_links(page, limit=15))
        elif what == "전체":
            text = await _extract_main_text(page)
            parts.append("[본문]")
            parts.append(text[:1200])
            parts.append("\n[표]")
            parts.append((await _extract_tables(page))[:800])
            parts.append("\n[링크]")
            parts.append(await _extract_links(page, limit=10))
        else:
            return f"ERROR what 값 잘못됨: {what} (본문|표|링크|전체)"

        return _trunc("\n".join(parts), max_chars)
    except Exception as e:
        return f"ERROR open_and_extract 실패: {e}"


# ==========================================
# 번들 도구 2: fill_form_and_submit
# ==========================================
@tool
async def fill_form_and_submit(
    url: str,
    fields: dict,
    submit_selector: str = "",
    press_enter_on: str = "",
    wait_after: float = 1.0,
    max_chars: int = 2000,
) -> str:
    """페이지 열기 → 폼 필드 채우기 → 제출 → 결과 페이지 본문 반환을 단일 호출로 수행.
    검색, 로그인, 신청서 입력 등 다단계 폼 작업에 필수.

    Args:
        url: 폼이 있는 페이지 URL (이미 그 페이지에 있다면 빈 문자열 ""도 가능)
        fields: {"CSS셀렉터": "입력값", ...}
                예: {"input[name='query']": "SK하이닉스", "#email": "a@b.com"}
        submit_selector: 제출 버튼 CSS 셀렉터. 빈 문자열이면 클릭 안 함.
                예: "button[type='submit']" 또는 ".btn-search"
        press_enter_on: Enter로 제출할 때 사용할 셀렉터 (submit_selector 대신).
                예: "input[name='query']"
        wait_after: 제출 후 대기 시간(초). 기본 1.0
        max_chars: 결과 본문 최대 길이 (기본 2000)

    예시:
        # 네이버 검색
        fill_form_and_submit(
            url="https://search.naver.com",
            fields={"input[name='query']": "삼성전자"},
            press_enter_on="input[name='query']",
        )
        # 폼 + 제출 버튼
        fill_form_and_submit(
            url="https://example.com/contact",
            fields={"#name": "홍길동", "#email": "a@b.com", "textarea": "문의"},
            submit_selector="button[type='submit']",
        )
    """
    page = await _mgr.ensure_page()

    # 1. URL 이동 (옵션)
    if url:
        if not re.match(r"^https?://", url):
            url = "https://" + url
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await asyncio.sleep(0.5)
        except Exception as e:
            return f"ERROR 페이지 열기 실패: {e}"

    # 2. 각 필드 채우기
    filled = []
    for sel, value in fields.items():
        try:
            await page.fill(sel, str(value), timeout=5000)
            filled.append(f"{sel}={value!r}")
        except Exception as e:
            return f"ERROR 필드 입력 실패 ({sel}): {e}"

    # 3. 제출 (submit_selector 우선, 없으면 press_enter_on)
    submit_method = ""
    try:
        if submit_selector:
            await page.click(submit_selector, timeout=5000)
            submit_method = f"click({submit_selector})"
        elif press_enter_on:
            await page.press(press_enter_on, "Enter")
            submit_method = f"Enter on {press_enter_on}"
        else:
            submit_method = "(제출 안 함)"

        if submit_selector or press_enter_on:
            try:
                await page.wait_for_load_state(
                    "domcontentloaded", timeout=10000
                )
            except Exception:
                pass  # 일부 SPA는 load 이벤트 없음
            await asyncio.sleep(wait_after)
    except Exception as e:
        return (
            f"⚠️ 필드 채우기는 성공 ({len(filled)}개)했으나 제출 실패: {e}\n"
            f"입력: {filled}"
        )

    # 4. 결과 페이지 본문 반환
    title = await page.title()
    body = await _extract_main_text(page)

    return _trunc(
        f"제목: {title}\nURL: {page.url}\n"
        f"입력: {filled}\n제출: {submit_method}\n\n[결과 본문]\n{body}",
        max_chars,
    )


# 외부에서 import 할 도구 목록
BUNDLED_TOOLS = [
    open_and_extract,
    fill_form_and_submit,
]
