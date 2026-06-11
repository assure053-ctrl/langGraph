"""
네이버 예약 자동화 (LangGraph + Playwright)

사용 예:
    python naver_booking_agent.py --date 2026-05-30 --time 16:00
    python naver_booking_agent.py --date 2026-05-30 --time 16:00 --confirm
    python naver_booking_agent.py --date 2026-05-30 --time 16:00 --headless

옵션:
    --date YYYY-MM-DD       예약 일자 (기본: 오늘)
    --time HH:MM            이 시각 이후로 가능한 첫 슬롯을 예약 (기본: 00:00)
    --url URL               네이버 예약 상품 URL (기본: 사용자 지정 URL)
    --confirm               실제로 "예약하기" 버튼까지 클릭 (기본: 슬롯 선택까지만)
    --headless              헤드리스 모드
    --profile-dir PATH      네이버 로그인 세션을 보관할 Chromium 프로필 디렉토리

처음 실행할 때:
    프로필 디렉토리가 비어 있으면 브라우저 창이 열리고 로그인 화면이 뜹니다.
    네이버에 한 번 로그인한 뒤 터미널에서 Enter 를 누르면 세션이 저장되고
    이후 실행부터는 자동으로 로그인 상태가 유지됩니다.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from datetime import datetime, date as date_cls
from pathlib import Path
from typing import Optional, TypedDict, List

from langgraph.graph import StateGraph, START, END
from playwright.async_api import async_playwright, BrowserContext, Page, TimeoutError as PWTimeoutError


DEFAULT_URL = (
    "https://booking.naver.com/booking/13/bizes/206046/items/6134274"
)
DEFAULT_PROFILE_DIR = Path(__file__).resolve().parent / "naver_profile"


# ============================================================
# 그래프 상태
# ============================================================
class BookingState(TypedDict, total=False):
    # 입력
    url: str
    target_date: str          # YYYY-MM-DD
    target_time: str          # HH:MM (이 시각 이후 가능한 첫 슬롯)
    category: str             # 시술양식 카테고리 (예: '컷')
    menu: str                 # 시술양식 세부 메뉴 (예: '남자컷+다운펌')
    payment_text: str         # 결제수단 라벨 텍스트 (예: '현금, 카드로 사장님께 결제하기')
    confirm: bool             # 진짜 예약 버튼까지 누를지
    headless: bool
    profile_dir: str

    # 런타임 (그래프 노드 사이에서 공유)
    page: Page
    context: BrowserContext

    # 결과
    chosen_time: Optional[str]
    available_times: List[str]
    status: str               # "ok" | "needs_login" | "no_slot" | "error" | "pending"
    message: str
    confirmed: bool           # 예약 확정 페이지에서 '예약이 확정되었습니다' 발견 여부
    booking_details: dict     # 예약 내역 (번호/매장/일시/메뉴/결제 등)
    confirmation_url: str


# ============================================================
# 유틸: 날짜/시간 파싱
# ============================================================
def _parse_date(s: str) -> date_cls:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _parse_hhmm(s: str) -> int:
    """HH:MM -> 분 단위 정수"""
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _hhmm_to_minutes(s: str) -> Optional[int]:
    """텍스트에서 'HH:MM' 또는 'H:MM' 패턴을 찾아 분 단위로 변환."""
    import re
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", s)
    if not m:
        return None
    h, mm = int(m.group(1)), int(m.group(2))
    if 0 <= h <= 23 and 0 <= mm <= 59:
        return h * 60 + mm
    return None


# ============================================================
# 노드 1: 브라우저 열기
# ============================================================
async def node_open_browser(state: BookingState) -> BookingState:
    profile_dir = Path(state["profile_dir"])
    profile_dir.mkdir(parents=True, exist_ok=True)

    pw = await async_playwright().start()
    # persistent_context = 프로필 디렉토리에 쿠키/세션 저장 → 다음 실행부터 로그인 유지
    context = await pw.chromium.launch_persistent_context(
        user_data_dir=str(profile_dir),
        headless=state["headless"],
        viewport={"width": 1280, "height": 900},
        locale="ko-KR",
        args=["--disable-blink-features=AutomationControlled"],
    )
    page = context.pages[0] if context.pages else await context.new_page()

    state["context"] = context
    state["page"] = page
    print(f"[open_browser] profile={profile_dir}, headless={state['headless']}")
    return state


# ============================================================
# 노드 2: 예약 페이지로 이동 + 로그인 확인
# ============================================================
async def node_navigate(state: BookingState) -> BookingState:
    page = state["page"]
    url = f"{state['url']}?startDate={state['target_date']}"
    print(f"[navigate] -> {url}")
    await page.goto(url, wait_until="domcontentloaded")
    await page.wait_for_timeout(1500)

    # 로그인 여부 가볍게 체크 (네이버 GNB의 로그인 버튼이 보이면 비로그인)
    try:
        login_btn = page.locator("a[href*='nid.naver.com/nidlogin.login']").first
        if await login_btn.count() > 0 and await login_btn.is_visible():
            state["status"] = "needs_login"
            state["message"] = (
                "네이버에 로그인되어 있지 않습니다. 열린 브라우저 창에서 직접 로그인한 뒤 "
                "이 스크립트를 다시 실행하세요. (프로필 디렉토리에 세션이 저장됩니다)"
            )
            print(f"[navigate] {state['message']}")
            # 사용자가 직접 로그인할 수 있도록 잠깐 기다림
            print("  >> 브라우저에서 로그인 후 터미널에서 Enter 를 누르세요...")
            try:
                input()
            except EOFError:
                pass
            await page.goto(url, wait_until="domcontentloaded")
            await page.wait_for_timeout(1500)
    except Exception as e:
        print(f"[navigate] 로그인 체크 중 예외(무시): {e}")

    return state


# ============================================================
# 노드 3: 날짜 선택
# ============================================================
# 네이버 예약 캘린더 구조:
#   button.calendar_date > span.num
#   - disabled 속성 또는 .unselectable 클래스: 예약 불가
#   - .dayoff 클래스: 휴무일이지만 disabled=False 인 경우도 있어 disabled 체크가 우선
#   - .selected: 이미 선택된 상태
#   - data-date / aria-label 없음 → day 텍스트로 매칭
# URL 에 startDate=YYYY-MM-DD 를 주면 해당 날짜가 자동으로 selected 됨.
async def node_pick_date(state: BookingState) -> BookingState:
    page = state["page"]
    target = _parse_date(state["target_date"])
    target_day = target.day
    print(f"[pick_date] target={state['target_date']} (day={target_day})")

    try:
        await page.wait_for_selector("table.calendar_table button.calendar_date", timeout=10000)
    except Exception:
        state["status"] = "error"
        state["message"] = "캘린더 영역이 표시되지 않았습니다."
        print(f"[pick_date] {state['message']}")
        return state

    # 1) 이미 selected 상태이고 day 가 일치하면 그대로 OK
    selected_day = await page.evaluate(
        """
        () => {
          const sel = document.querySelector('button.calendar_date.selected');
          if (!sel) return null;
          const num = sel.querySelector('.num');
          return num ? parseInt(num.textContent.trim(), 10) : null;
        }
        """
    )
    if selected_day == target_day:
        print(f"[pick_date] 이미 {target_day}일이 selected — 클릭 생략")
        return state

    # 2) 활성 셀 클릭 시도 (텍스트로 day 매칭)
    selector_active = (
        f"button.calendar_date:not([disabled]):not(.unselectable)"
        f":has(span.num:text-is('{target_day}'))"
    )
    btn = page.locator(selector_active).first
    if await btn.count() > 0:
        try:
            await btn.click(timeout=5000)
            await page.wait_for_timeout(1200)
            print(f"[pick_date] 클릭 성공 (day={target_day})")
            return state
        except Exception as e:
            print(f"[pick_date] 첫 시도 실패: {e}, 다음달 이동 시도")

    # 3) 못 찾으면 '다음달' 버튼을 최대 6번 누르며 재시도
    for _ in range(6):
        next_btn = page.locator("button.btn_next:not([disabled])").first
        try:
            if await next_btn.count() == 0 or not await next_btn.is_visible():
                break
            await next_btn.click()
            await page.wait_for_timeout(700)
            btn = page.locator(selector_active).first
            if await btn.count() > 0:
                await btn.click(timeout=5000)
                await page.wait_for_timeout(1200)
                print(f"[pick_date] 클릭 성공 (day={target_day}, 다음달 이동 후)")
                return state
        except Exception:
            continue

    # 4) 진단용 정보 수집
    diag = await page.evaluate(
        f"""
        () => Array.from(document.querySelectorAll('button.calendar_date'))
          .filter(b => {{
            const n = b.querySelector('.num');
            return n && n.textContent.trim() === '{target_day}';
          }})
          .map(b => ({{ cls: b.className, disabled: b.hasAttribute('disabled') }}))
        """
    )
    state["status"] = "error"
    state["message"] = (
        f"{state['target_date']} 셀을 찾지 못했거나 활성 셀이 없습니다. 진단: {diag}"
    )
    print(f"[pick_date] {state['message']}")
    return state


# ============================================================
# 노드 3-1: 시술양식 선택 (카테고리 → 세부 메뉴)
# 예: 카테고리='컷', 메뉴='남자컷+다운펌'
# ============================================================
async def node_pick_treatment(state: BookingState) -> BookingState:
    page = state["page"]
    category = state.get("category", "").strip()
    menu = state.get("menu", "").strip()

    if not category and not menu:
        print("[pick_treatment] category/menu 미지정 — 스킵")
        return state

    print(f"[pick_treatment] category='{category}', menu='{menu}'")

    # 시술양식 영역까지 스크롤되도록 잠깐 대기
    await page.wait_for_timeout(800)

    async def _click_with_text(label: str) -> tuple[bool, str]:
        """라벨 텍스트와 일치하는 클릭 가능 요소를 여러 셀렉터로 찾아 클릭."""
        # text-is 는 정확 일치, has-text 는 부분 일치
        candidates = [
            f"button:text-is('{label}')",
            f"a:text-is('{label}')",
            f"li:text-is('{label}')",
            f"label:text-is('{label}')",
            f"div[role='button']:text-is('{label}')",
            # 부분 일치 (공백/특수문자 차이 흡수)
            f"button:has-text('{label}')",
            f"a:has-text('{label}')",
            f"li:has-text('{label}')",
            f"label:has-text('{label}')",
            f"div[role='button']:has-text('{label}')",
        ]
        for sel in candidates:
            loc = page.locator(sel).first
            try:
                if await loc.count() == 0:
                    continue
                if not await loc.is_visible():
                    continue
                # 화면 밖이면 스크롤
                try:
                    await loc.scroll_into_view_if_needed(timeout=2000)
                except Exception:
                    pass
                await loc.click(timeout=4000)
                return True, sel
            except Exception:
                continue
        return False, ""

    # 1) 카테고리 클릭 ('컷')
    if category:
        ok, used = await _click_with_text(category)
        if not ok:
            diag = await page.evaluate(
                f"""
                () => Array.from(document.querySelectorAll('button, a, li, label, div[role="button"]'))
                    .filter(el => (el.innerText || '').trim().includes('{category}'))
                    .slice(0, 10)
                    .map(el => ({{tag: el.tagName, text: (el.innerText||'').trim().slice(0,60),
                                  cls: (el.className||'').toString().slice(0,80)}}))
                """
            )
            state["status"] = "error"
            state["message"] = f"카테고리 '{category}' 클릭 실패. 후보: {diag}"
            print(f"[pick_treatment] {state['message']}")
            return state
        print(f"[pick_treatment] 카테고리 '{category}' 클릭 ({used})")
        await page.wait_for_timeout(700)

    # 2) 세부 메뉴 클릭 ('남자컷+다운펌')
    if menu:
        ok, used = await _click_with_text(menu)
        if not ok:
            diag = await page.evaluate(
                f"""
                () => Array.from(document.querySelectorAll('button, a, li, label, div[role="button"]'))
                    .filter(el => (el.innerText || '').trim().includes('{menu[:6]}'))
                    .slice(0, 12)
                    .map(el => ({{tag: el.tagName, text: (el.innerText||'').trim().slice(0,80),
                                  cls: (el.className||'').toString().slice(0,80)}}))
                """
            )
            state["status"] = "error"
            state["message"] = f"메뉴 '{menu}' 클릭 실패. 후보: {diag}"
            print(f"[pick_treatment] {state['message']}")
            return state
        print(f"[pick_treatment] 메뉴 '{menu}' 클릭 ({used})")
        await page.wait_for_timeout(800)

    return state


# ============================================================
# 노드 4: 시간 슬롯 선택 (target_time 이후 첫 슬롯)
# ============================================================
# 실제 DOM:
#   <div class="calendar_time_slot">
#     <div class="time_title">오전</div>
#     <ul class="time_list">
#       <li class="time_item"><button class="btn_time">10:00</button></li> ...
# 시간 텍스트는 12시간제 (예: '4:00' = 16:00). 오전/오후 섹션 라벨로 24시간제 변환.
async def node_pick_time(state: BookingState) -> BookingState:
    import re as _re
    page = state["page"]
    threshold = _parse_hhmm(state["target_time"])
    print(f"[pick_time] threshold={state['target_time']} ({threshold}분, 24시간제)")

    try:
        await page.wait_for_selector("button.btn_time", timeout=10000)
    except Exception:
        state["status"] = "no_slot"
        state["message"] = "시간 슬롯 영역(button.btn_time)이 표시되지 않았습니다."
        print(f"[pick_time] {state['message']}")
        return state

    # 모든 btn_time 을 수집하면서, 가장 가까운 .time_title (오전/오후) 도 함께
    js = r"""
    () => {
      const out = [];
      const btns = Array.from(document.querySelectorAll('button.btn_time'));
      btns.forEach((b, i) => {
        const text = (b.innerText || '').trim();
        // 자기 자신을 포함하는 .calendar_time_slot 컨테이너에서 .time_title 을 찾는다
        let title = '';
        let cur = b;
        for (let depth = 0; depth < 6 && cur; depth++) {
          const tt = cur.querySelector && cur.querySelector('.time_title');
          if (tt) { title = (tt.innerText || '').trim(); break; }
          // 형제 위로 거슬러 올라가며 직전 .time_title 찾기
          let prev = cur.previousElementSibling;
          while (prev) {
            if (prev.classList && prev.classList.contains('time_title')) {
              title = (prev.innerText || '').trim();
              break;
            }
            const inner = prev.querySelector && prev.querySelector('.time_title');
            if (inner) { title = (inner.innerText || '').trim(); break; }
            prev = prev.previousElementSibling;
          }
          if (title) break;
          cur = cur.parentElement;
        }
        out.push({
          index: i,
          text,
          title,
          disabled: b.hasAttribute('disabled') || b.getAttribute('aria-disabled') === 'true',
          cls: b.className,
        });
      });
      return out;
    }
    """
    raw = await page.evaluate(js)
    print(f"[pick_time] btn_time 총 {len(raw)}개")

    candidates: List[tuple[int, int, str, str]] = []  # (minutes24, index, text, section)
    for s in raw:
        if s.get("disabled"):
            continue
        text = s.get("text", "")
        title = s.get("title", "")
        m = _re.search(r"(\d{1,2}):(\d{2})", text)
        if not m:
            continue
        hh = int(m.group(1))
        mm = int(m.group(2))
        # 12시간제 → 24시간제. 섹션 라벨을 신뢰.
        if "오후" in title:
            if hh != 12:
                hh += 12
        elif "오전" in title:
            if hh == 12:
                hh = 0
        # 라벨이 없을 때: 텍스트가 13~23 사이면 이미 24시간제로 간주
        # (네이버 예약은 보통 12시간제이므로 일반적으로는 도달하지 않음)
        minutes24 = hh * 60 + mm
        if minutes24 >= threshold:
            candidates.append((minutes24, s["index"], text, title))

    candidates.sort(key=lambda x: x[0])
    state["available_times"] = [
        f"{m // 60:02d}:{m % 60:02d} ({sec} {t})" for m, _, t, sec in candidates
    ]

    if not candidates:
        # 진단을 위해 비활성 포함 전체 슬롯 일부도 보여줌
        sample = [(s.get("title"), s.get("text"), s.get("disabled")) for s in raw[:20]]
        state["status"] = "no_slot"
        state["message"] = (
            f"{state['target_time']} 이후로 활성 시간 슬롯이 없습니다. 샘플: {sample}"
        )
        print(f"[pick_time] {state['message']}")
        return state

    chosen_min, chosen_idx, chosen_text, chosen_section = candidates[0]
    chosen_label = (
        f"{chosen_min // 60:02d}:{chosen_min % 60:02d} "
        f"({chosen_section} {chosen_text})"
    )
    print(f"[pick_time] 선택: {chosen_label} (가능 슬롯 {len(candidates)}개)")

    try:
        await page.locator("button.btn_time").nth(chosen_idx).click(timeout=5000)
        await page.wait_for_timeout(1000)
        state["chosen_time"] = chosen_label
    except Exception as e:
        state["status"] = "error"
        state["message"] = f"시간 슬롯 클릭 실패: {e}"
        print(f"[pick_time] {state['message']}")
        return state

    return state


# ============================================================
# 노드 5: '예약하기' 버튼 → 결제 페이지로 진행
# ============================================================
async def node_proceed_to_payment(state: BookingState) -> BookingState:
    page = state["page"]

    if not state.get("confirm", False):
        state["status"] = "ok"
        state["message"] = (
            f"드라이런 모드: {state['target_date']} {state.get('chosen_time')} 슬롯 선택까지만. "
            "실제 예약 신청까지 가려면 --confirm 플래그를 붙이세요."
        )
        print(f"[proceed_to_payment] {state['message']}")
        return state

    # 시간 슬롯 선택 후, 하단의 '다음단계' 버튼을 누르면 결제 페이지로 이동
    # ('예약하기' 는 결제 페이지의 최종 제출 버튼이므로 여기서는 '다음단계' 우선)
    confirm_texts = ["다음단계", "다음 단계", "다음", "예약하기", "예약신청", "예약 신청", "신청하기"]
    clicked_text = None
    for t in confirm_texts:
        loc = page.get_by_role("button", name=t).first
        try:
            if await loc.count() == 0 or not await loc.is_visible():
                continue
            disabled_attr = await loc.get_attribute("disabled")
            aria_disabled = await loc.get_attribute("aria-disabled")
            if disabled_attr is not None or aria_disabled == "true":
                continue
            await loc.click()
            clicked_text = t
            break
        except Exception:
            continue

    if clicked_text is None:
        state["status"] = "error"
        state["message"] = "결제 페이지 진입용 '예약하기' 버튼을 찾지 못했습니다."
        print(f"[proceed_to_payment] {state['message']}")
        return state

    print(f"[proceed_to_payment] '{clicked_text}' 클릭 → 결제 페이지로 이동 대기")
    try:
        await page.wait_for_load_state("networkidle", timeout=15000)
    except Exception:
        pass
    await page.wait_for_timeout(1500)
    print(f"[proceed_to_payment] 현재 URL: {page.url}")
    return state


# ============================================================
# 노드 6: 결제수단 = '현장결제' 선택
# ============================================================
async def node_select_payment_method(state: BookingState) -> BookingState:
    page = state["page"]
    if not state.get("confirm", False):
        return state

    # 결제 페이지가 충분히 그려지길 잠깐 기다림
    await page.wait_for_timeout(1500)

    # 1차: 사용자가 지정한 정확한 라벨 텍스트 (예: '현금, 카드로 사장님께 결제하기')
    user_text = (state.get("payment_text") or "").strip()
    candidates_text: List[str] = []
    if user_text:
        candidates_text.append(user_text)
    candidates_text.extend([
        "현금, 카드로 사장님께 결제하기",
        "사장님께 결제",
        "현장결제",
        "현장 결제",
        "방문결제",
        "매장결제",
    ])

    clicked = False
    matched_text = None

    for txt in candidates_text:
        for sel in [
            f"label:has-text('{txt}')",
            f"li:has-text('{txt}')",
            f"button:has-text('{txt}')",
            f"div[role='button']:has-text('{txt}')",
            f"span:has-text('{txt}')",
        ]:
            loc = page.locator(sel).first
            try:
                if await loc.count() == 0 or not await loc.is_visible():
                    continue
                try:
                    await loc.scroll_into_view_if_needed(timeout=2000)
                except Exception:
                    pass
                await loc.click()
                clicked = True
                matched_text = sel
                break
            except Exception:
                continue
        if clicked:
            break

    # 2차: 라디오/체크박스 input value 또는 name 으로 시도
    if not clicked:
        for sel in [
            "input[type='radio'][value*='현장']",
            "input[type='radio'][value*='현금']",
            "input[type='radio'][value*='OFFLINE']",
            "input[type='radio'][value*='offline']",
            "input[type='radio'][value*='ONSITE']",
        ]:
            loc = page.locator(sel).first
            try:
                if await loc.count() > 0:
                    await loc.check(force=True)
                    clicked = True
                    matched_text = sel
                    break
            except Exception:
                continue

    if not clicked:
        # 진단: 페이지에 보이는 결제 옵션 후보 덤프
        diag = await page.evaluate(
            r"""
            () => {
              const out = [];
              const re = /현장|방문|매장|네이버페이|결제/;
              const sel = 'label, button, li, div[role="button"], input[type="radio"]';
              for (const el of document.querySelectorAll(sel)) {
                const t = (el.innerText || el.value || '').trim();
                if (!t || !re.test(t)) continue;
                const r = el.getBoundingClientRect();
                if (r.width === 0 && r.height === 0) continue;
                out.push({tag: el.tagName, text: t.slice(0,80),
                          cls: (el.className||'').toString().slice(0,80)});
                if (out.length > 15) break;
              }
              return out;
            }
            """
        )
        state["status"] = "error"
        state["message"] = f"'현장결제' 옵션을 찾지 못했습니다. 결제수단 후보: {diag}"
        print(f"[select_payment_method] {state['message']}")
        return state

    print(f"[select_payment_method] 현장결제 선택: {matched_text}")
    await page.wait_for_timeout(500)
    return state


# ============================================================
# 노드 7: 약관 동의 + 최종 '예약하기/신청하기' 제출
# ============================================================
#async def node_finalize_booking(state: BookingState) -> BookingState:
#    page = state["page"]
#    if not state.get("confirm", False):
#        return state

    # 1) '전체 동의' 체크박스가 있으면 누름
#    agree_selectors = [
#        "label:has-text('전체동의')",
#        "label:has-text('전체 동의')",
#        "label:has-text('약관에 모두 동의')",
#        "label:has-text('이용약관 모두 동의')",
#        "input[type='checkbox'][name*='all']",
#        "input[type='checkbox'][id*='all']",
#    ]
#    for sel in agree_selectors:
#        loc = page.locator(sel).first
#        try:
#            if await loc.count() > 0 and await loc.is_visible():
                # 이미 체크돼 있으면 굳이 다시 누르지 않음
#                try:
#                    if await loc.is_checked():
#                        print(f"[finalize] 이미 동의 체크됨: {sel}")
#                        break
#                except Exception:
#                    pass
#                await loc.click()
#                print(f"[finalize] 동의 체크: {sel}")
#                break
#        except Exception:
#            continue

#    await page.wait_for_timeout(500)

    # 2) 최종 제출 버튼 — 결제 페이지 하단의 '예약하기/신청하기/결제하기'
    #    네이버 예약은 보통 sticky bottom CTA. last() 로 가장 마지막의 활성 버튼을 잡는다.
#    submit_texts = ["예약하기", "예약 신청", "예약신청", "신청하기", "결제하기"]
#    submitted_text = None
#    for txt in submit_texts:
#        loc = page.get_by_role("button", name=txt).last
#        try:
#            if await loc.count() == 0 or not await loc.is_visible():
#                continue
#            disabled_attr = await loc.get_attribute("disabled")
#            aria_disabled = await loc.get_attribute("aria-disabled")
#            if disabled_attr is not None or aria_disabled == "true":
#                continue
#            await loc.click()
#            submitted_text = txt
#            break
#        except Exception:
#            continue

#    if submitted_text is None:
#        state["status"] = "error"
#        state["message"] = (
#            "최종 제출 버튼을 찾지 못했습니다. 약관 동의가 누락됐거나 추가 입력이 필요할 수 있습니다."
#        )
#        print(f"[finalize] {state['message']}")
#        return state

#    print(f"[finalize] '{submitted_text}' 제출 → 확정 페이지 대기")
#    try:
#        await page.wait_for_load_state("networkidle", timeout=20000)
#    except Exception:
#        pass
#    await page.wait_for_timeout(1500)
    # 다음 노드(verify) 가 확정 텍스트를 기다리고 결과를 채움
#    return state


# ============================================================
# 노드 8: 예약 확정 검증 + 예약 내역 추출
# ============================================================
async def node_verify_confirmation(state: BookingState) -> BookingState:
    page = state["page"]
    if not state.get("confirm", False):
        # 드라이런이면 검증할 게 없음
        return state

    # 1) "예약이 확정되었습니다" 텍스트가 뜰 때까지 기다림 (최대 25초)
    confirmed = False
    confirm_phrases = [
        "예약이 확정되었습니다",
        "예약이 완료되었습니다",
        "예약 신청이 완료",
        "예약신청이 완료",
        "예약이 접수되었습니다",
    ]

    deadline = 25_000  # ms
    elapsed = 0
    step = 1000
    while elapsed < deadline:
        text_on_page = ""
        try:
            text_on_page = await page.evaluate("() => document.body.innerText || ''")
        except Exception:
            text_on_page = ""
        for phrase in confirm_phrases:
            if phrase in text_on_page:
                confirmed = True
                state["message_phrase"] = phrase  # 일시적으로 보관
                break
        if confirmed:
            break
        await page.wait_for_timeout(step)
        elapsed += step

    state["confirmed"] = confirmed
    state["confirmation_url"] = page.url

    # 2) 확정 페이지에서 예약 내역 추출
    #    네이버 예약 확정 페이지는 'dl/dt/dd', 'div.info_item', 'li' 등 다양한 구조라
    #    1) 라벨-값 쌍을 다양한 셀렉터로 시도하고
    #    2) 보조로 '예약번호/일시/매장/메뉴/결제' 키워드 주변 텍스트를 긁는다.
    details: dict = {}
    try:
        details = await page.evaluate(
            r"""
            () => {
              const out = {};
              const norm = s => (s || '').replace(/\s+/g, ' ').trim();

              // (a) <dl><dt>라벨</dt><dd>값</dd></dl> 패턴
              for (const dl of document.querySelectorAll('dl')) {
                const dts = dl.querySelectorAll('dt');
                const dds = dl.querySelectorAll('dd');
                for (let i = 0; i < Math.min(dts.length, dds.length); i++) {
                  const k = norm(dts[i].innerText);
                  const v = norm(dds[i].innerText);
                  if (k && v && !out[k]) out[k] = v;
                }
              }

              // (b) <th>라벨</th><td>값</td>
              for (const tr of document.querySelectorAll('tr')) {
                const th = tr.querySelector('th');
                const td = tr.querySelector('td');
                if (th && td) {
                  const k = norm(th.innerText);
                  const v = norm(td.innerText);
                  if (k && v && !out[k]) out[k] = v;
                }
              }

              // (c) 'tit' / 'label' 같은 클래스를 가진 요소 다음에 값이 오는 패턴
              const labelClassRe = /title|label|tit|head|name/i;
              for (const el of document.querySelectorAll('div, li, p, span')) {
                const cls = (el.className || '').toString();
                if (!labelClassRe.test(cls)) continue;
                const k = norm(el.innerText);
                if (!k || k.length > 30) continue;
                // 형제 또는 부모의 다음 형제에서 값 찾기
                let v = '';
                const sib = el.nextElementSibling;
                if (sib) v = norm(sib.innerText);
                if (!v && el.parentElement) {
                  const psib = el.parentElement.nextElementSibling;
                  if (psib) v = norm(psib.innerText);
                }
                if (v && v !== k && !out[k]) out[k] = v.slice(0, 200);
              }

              return out;
            }
            """
        )
    except Exception as e:
        print(f"[verify] 내역 추출 중 예외: {e}")
        details = {}

    # 키워드로 관심 항목만 추리기
    interesting_keys = [
        "예약번호", "예약 번호", "신청번호",
        "매장", "업체", "업체명",
        "일시", "예약일시", "방문일시", "이용일시", "예약 일시",
        "메뉴", "상품", "옵션", "시술",
        "결제", "결제수단", "결제 수단", "결제방법",
        "이용자", "예약자", "고객명",
        "인원", "수량",
        "금액", "가격", "결제금액",
    ]
    summary: dict = {}
    for key, val in details.items():
        if any(kw in key for kw in interesting_keys):
            summary[key] = val

    state["booking_details"] = summary or details  # 매칭 안 되면 원본 전체 보관

    if confirmed:
        state["status"] = "ok"
        phrase = state.pop("message_phrase", "예약이 확정되었습니다")
        state["message"] = f"확정 텍스트 발견: '{phrase}'"
        print(f"[verify] {state['message']}")
    else:
        # 텍스트는 못 봤지만 페이지 전환은 됐을 수 있음 — pending 으로 표시
        state["status"] = "pending"
        state["message"] = (
            "확정 텍스트('예약이 확정되었습니다' 등)를 25초 안에 찾지 못했습니다. "
            "매장 승인 대기형 예약일 수 있으니 브라우저에서 직접 확인하세요."
        )
        print(f"[verify] {state['message']}")

    return state


# ============================================================
# 분기 함수
# ============================================================
def route_after_navigate(state: BookingState) -> str:
    if state.get("status") == "needs_login":
        # 로그인 후 다시 navigate 했으므로 그대로 진행
        return "pick_date"
    return "pick_date"


def route_after_pick_date(state: BookingState) -> str:
    if state.get("status") in ("error", "needs_login", "no_slot"):
        return END
    return "pick_treatment"


def route_after_pick_treatment(state: BookingState) -> str:
    if state.get("status") in ("error", "needs_login", "no_slot"):
        return END
    return "pick_time"


def route_after_pick_time(state: BookingState) -> str:
    if state.get("status") in ("error", "no_slot"):
        return END
    return "proceed_to_payment"


def route_after_proceed(state: BookingState) -> str:
    # 드라이런이면 status='ok'로 이미 종료, 그 외 에러도 종료
    if state.get("status") in ("ok", "error"):
        return END
    return "select_payment"


def route_after_payment(state: BookingState) -> str:
    if state.get("status") == "error":
        return END
    return "finalize"


# ============================================================
# 그래프 빌드
# ============================================================
def build_graph():
    g = StateGraph(BookingState)
    g.add_node("open_browser", node_open_browser)
    g.add_node("navigate", node_navigate)
    g.add_node("pick_date", node_pick_date)
    g.add_node("pick_treatment", node_pick_treatment)
    g.add_node("pick_time", node_pick_time)
    g.add_node("proceed_to_payment", node_proceed_to_payment)
    g.add_node("select_payment", node_select_payment_method)
    g.add_node("finalize", node_finalize_booking)
    g.add_node("verify", node_verify_confirmation)

    g.add_edge(START, "open_browser")
    g.add_edge("open_browser", "navigate")
    g.add_conditional_edges("navigate", route_after_navigate, {"pick_date": "pick_date"})
    g.add_conditional_edges("pick_date", route_after_pick_date,
                            {"pick_treatment": "pick_treatment", END: END})
    g.add_conditional_edges("pick_treatment", route_after_pick_treatment,
                            {"pick_time": "pick_time", END: END})
    g.add_conditional_edges("pick_time", route_after_pick_time,
                            {"proceed_to_payment": "proceed_to_payment", END: END})
    g.add_conditional_edges("proceed_to_payment", route_after_proceed,
                            {"select_payment": "select_payment", END: END})
    g.add_conditional_edges("select_payment", route_after_payment,
                            {"finalize": "finalize", END: END})
    # finalize 가 에러로 끝나면 종료, 그 외엔 verify 로 넘어가 확정 텍스트/내역 확인
    g.add_conditional_edges(
        "finalize",
        lambda s: END if s.get("status") == "error" else "verify",
        {"verify": "verify", END: END},
    )
    g.add_edge("verify", END)
    return g.compile()


# ============================================================
# CLI
# ============================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Naver booking automation (LangGraph + Playwright)")
    p.add_argument("--date", default=date_cls.today().isoformat(), help="YYYY-MM-DD (기본: 오늘)")
    p.add_argument("--time", default="00:00", help="HH:MM, 이 시각 이후 가능한 첫 슬롯을 선택")
    p.add_argument("--url", default=DEFAULT_URL, help="네이버 예약 상품 URL")
    p.add_argument("--category", default="컷", help="시술양식 카테고리 (기본: '컷')")
    p.add_argument("--menu", default="남자컷+다운펌", help="시술양식 세부 메뉴 (기본: '남자컷+다운펌')")
    p.add_argument(
        "--payment-text",
        default="현금, 카드로 사장님께 결제하기",
        help="결제수단 라벨 텍스트",
    )
    p.add_argument("--confirm", action="store_true", help="실제 '예약하기' 버튼까지 누름")
    p.add_argument("--headless", action="store_true", help="헤드리스 모드")
    p.add_argument(
        "--profile-dir",
        default=str(DEFAULT_PROFILE_DIR),
        help="네이버 로그인 세션을 보관할 Chromium 프로필 디렉토리",
    )
    p.add_argument("--keep-open", action="store_true", help="작업 후 브라우저를 닫지 않음")
    return p.parse_args()


async def main_async() -> int:
    args = parse_args()

    # 입력 검증
    try:
        _parse_date(args.date)
        _parse_hhmm(args.time)
    except Exception as e:
        print(f"[error] 일자/시간 형식 오류: {e}", file=sys.stderr)
        return 2

    initial: BookingState = {
        "url": args.url,
        "target_date": args.date,
        "target_time": args.time,
        "category": args.category,
        "menu": args.menu,
        "payment_text": args.payment_text,
        "confirm": args.confirm,
        "headless": args.headless,
        "profile_dir": args.profile_dir,
        "available_times": [],
        "status": "",
        "message": "",
        "chosen_time": None,
    }

    graph = build_graph()
    final_state: BookingState = await graph.ainvoke(initial)

    print("\n=========== 결과 ===========")
    print(f"상태: {final_state.get('status')}")
    print(f"메시지: {final_state.get('message')}")
    if final_state.get("chosen_time"):
        print(f"선택된 시간: {final_state['chosen_time']}")
    if final_state.get("available_times"):
        print(f"가능 슬롯들: {final_state['available_times']}")

    # 예약 확정 결과 요약
    confirmed = final_state.get("confirmed")
    if final_state.get("confirm"):
        print("\n=========== 예약 확정 ===========")
        if confirmed:
            print("✅ 예약이 확정되었습니다")
        elif confirmed is False:
            print("⚠️  확정 텍스트를 확인하지 못했습니다 (승인 대기형이거나 별도 확인 필요)")
        if final_state.get("confirmation_url"):
            print(f"URL: {final_state['confirmation_url']}")

        details = final_state.get("booking_details") or {}
        if details:
            print("\n[예약 내역]")
            # 보기 좋은 순서로 우선 노출
            preferred_order = [
                "예약번호", "예약 번호", "신청번호",
                "매장", "업체", "업체명",
                "예약일시", "방문일시", "이용일시", "일시", "예약 일시",
                "메뉴", "상품", "옵션", "시술",
                "이용자", "예약자", "고객명",
                "인원", "수량",
                "결제수단", "결제 수단", "결제방법", "결제",
                "금액", "가격", "결제금액",
            ]
            shown_keys = set()
            for k in preferred_order:
                if k in details:
                    print(f"  - {k}: {details[k]}")
                    shown_keys.add(k)
            for k, v in details.items():
                if k in shown_keys:
                    continue
                print(f"  - {k}: {v}")
        else:
            print("\n[예약 내역] 추출된 항목이 없습니다. 브라우저에서 직접 확인하세요.")

    if args.keep_open:
        print("\n--keep-open: 브라우저를 열어 둡니다. 종료하려면 Ctrl+C")
        try:
            await asyncio.Event().wait()
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass

    ctx = final_state.get("context")
    if ctx is not None:
        try:
            await ctx.close()
        except Exception:
            pass

    return 0 if final_state.get("status") == "ok" else 1


def main() -> None:
    # Windows 의 ProactorEventLoop 가 Playwright 와 잘 동작
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    code = asyncio.run(main_async())
    sys.exit(code)


if __name__ == "__main__":
    main()
