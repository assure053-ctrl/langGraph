"""
강남 회계사 사무실 정보 수집기 (LangGraph + Playwright)

수집 소스:
  - 네이버 플레이스(지도) — 업체명/주소/전화/홈페이지 후보 발굴
  - 각 업체 홈페이지   — 이메일/카톡채널 추출

흐름:
  Node 0 · search_node — 네이버 플레이스에서 강남 회계사 후보 명단 스캔
                         → 클릭하여 entryIframe에서 전화/주소/홈페이지 추출
  Node 1 · enrich_node — 홈페이지 보유 후보는 메인 + 내부 contact 링크 + 서브경로 깊이 탐색
                         → 이메일·카톡채널 정규식·mailto 직접 추출 (선택사항 — 못 찾아도 유지)
  Node 2 · save_node   — 텍스트 파일 저장

필수 수집: 상호명, 주소, 전화 (이 중 하나라도 없으면 제외)
선택 수집: 이메일, 카톡채널, 홈페이지 (있으면 채우고, 없으면 빈칸)

사용법:
  python collect_accountants.py
  python collect_accountants.py --query "강남 세무사 사무실" --count 15

설정 변수(SEARCH_QUERY / TARGET_COUNT / HEADLESS)는 파일 상단에서 직접 수정 가능.
"""

# ── 필요 패키지 ───────────────────────────────────────────────
#   pip install playwright langgraph
#   playwright install chromium
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import io
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, TypedDict
from urllib.parse import quote

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout
from langgraph.graph import END, StateGraph


# ══════════════════════════════════════════════════════════════
# 설정
# ══════════════════════════════════════════════════════════════
SEARCH_QUERY     = "강남 회계사 사무실"
TARGET_COUNT     = 10        # 최종 수집 목표 (이메일+전화 모두 있는 업체)
MAX_CANDIDATES   = 30        # 1단계 후보 최대 (전화만 필수 — 목표의 2~3배만 모아도 충분)
SCROLL_STEPS     = 10        # 네이버 플레이스 결과 lazy-load 스크롤 횟수
HEADLESS         = False     # True 면 백그라운드(빠름), False 면 창 표시(디버그)
NAV_TIMEOUT      = 30_000    # 페이지 이동 타임아웃 (ms)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# 강남구 동/지명 키워드 — 주소 줄 식별용
GANGNAM_KEYWORDS = (
    "강남", "역삼", "논현", "삼성동", "대치", "신사", "압구정",
    "청담", "도곡", "개포", "수서", "일원",
)

# 정규식
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(0\d{1,2}[-.\s)]{0,2}\d{3,4}[-.\s]?\d{4}|1\d{3}[-.\s]?\d{4})(?!\d)")
KAKAO_RE = re.compile(
    r"(?:pf\.kakao\.com/[\w_]+"
    r"|kakao\.me/\S+"
    r"|(?:카카오톡채널|카톡채널|카카오채널)[\s:]*@?[\w가-힣_\-]+)"
)

# 홈페이지 내에서 추가 탐색할 서브경로 (contact 페이지에 이메일 흔히 있음)
SUBPATHS = ["/contact", "/contact.html", "/about", "/about.html",
            "/회사소개", "/문의", "/문의하기", "/inquiry"]


# ══════════════════════════════════════════════════════════════
# 헬퍼
# ══════════════════════════════════════════════════════════════
def _first(rx: re.Pattern, text: str) -> str:
    m = rx.search(text or "")
    return m.group(0) if m else ""


def _new_context(p, headless: bool):
    browser = p.chromium.launch(headless=headless)
    ctx = browser.new_context(
        user_agent=USER_AGENT,
        viewport={"width": 1280, "height": 900},
        locale="ko-KR",
    )
    return browser, ctx


def _looks_like_address(line: str) -> bool:
    if not (6 < len(line) < 120):
        return False
    if not any(k in line for k in GANGNAM_KEYWORDS):
        return False
    return any(k in line for k in ("구", "로", "길", "동", "층", "번지"))


# ══════════════════════════════════════════════════════════════
# LangGraph State
# ══════════════════════════════════════════════════════════════
class State(TypedDict, total=False):
    query: str
    target_count: int
    candidates: List[Dict[str, str]]
    companies: List[Dict[str, Any]]
    error: str
    output_path: str


# ══════════════════════════════════════════════════════════════
# Node 0 — 네이버 플레이스에서 후보 수집
# ══════════════════════════════════════════════════════════════
def _get_search_frame(page):
    """map.naver.com 페이지에서 searchIframe Frame 객체 반환."""
    for f in page.frames:
        if f.name == "searchIframe":
            return f
    elem = page.query_selector("iframe#searchIframe")
    return elem.content_frame() if elem else None


def _get_entry_frame(page):
    """클릭 후 열리는 entryIframe Frame 객체 반환."""
    for f in page.frames:
        if f.name == "entryIframe":
            return f
    elem = page.query_selector("iframe#entryIframe")
    return elem.content_frame() if elem else None


def _scroll_inside_iframe(frame) -> None:
    """iframe 내부 결과 컨테이너를 스크롤 (lazy-load 트리거)."""
    try:
        frame.evaluate("""
            () => {
                const cands = [
                    '#_pcmap_list_scroll_container',
                    '.Ryr1F', '.AKETp', '.YwYLL',
                    'ul', '#app-root',
                ];
                for (const s of cands) {
                    const el = document.querySelector(s);
                    if (el && el.scrollHeight > el.clientHeight) {
                        el.scrollBy(0, 1500);
                        return;
                    }
                }
                document.scrollingElement?.scrollBy(0, 1500);
            }
        """)
    except Exception:
        pass


def search_node(state: State) -> dict:
    print("\n🔍 [Node 0] 네이버 지도에서 강남 회계사 후보 수집…", flush=True)
    query = state.get("query") or SEARCH_QUERY

    candidates: List[Dict[str, str]] = []
    seen = set()

    with sync_playwright() as p:
        browser, ctx = _new_context(p, HEADLESS)
        page = ctx.new_page()

        url = f"https://map.naver.com/p/search/{quote(query)}"
        print(f"   URL: {url}", flush=True)
        try:
            page.goto(url, timeout=NAV_TIMEOUT, wait_until="domcontentloaded")
            page.wait_for_timeout(3500)
        except PWTimeout:
            browser.close()
            return {"error": "네이버 지도 로드 타임아웃"}

        # searchIframe 대기 (네이버 지도의 결과 목록은 이 iframe 안)
        try:
            page.wait_for_selector("iframe#searchIframe", timeout=15_000)
        except Exception:
            browser.close()
            return {"error": "searchIframe 미발견 (네이버 UI 변경 가능성)"}

        search_frame = _get_search_frame(page)
        if search_frame is None:
            browser.close()
            return {"error": "searchIframe Frame 객체 획득 실패"}
        print("   searchIframe 진입 성공", flush=True)

        try:
            search_frame.wait_for_selector("li", timeout=10_000)
        except Exception:
            pass
        page.wait_for_timeout(1500)

        # iframe 내부 lazy-load 스크롤
        for _ in range(SCROLL_STEPS):
            _scroll_inside_iframe(search_frame)
            page.wait_for_timeout(700)
        print(f"   스크롤 {SCROLL_STEPS}회 완료", flush=True)

        items = search_frame.query_selector_all("li")
        print(f"   li 후보 {len(items)}개 스캔  (각각 클릭하여 entryIframe에서 전화/주소/홈페이지 추출)", flush=True)

        # 리스트 카드 식별 키워드 (리스트 li에 공통적으로 나타남)
        CARD_MARKERS = ("출발도착", "상세주소", "현재 위치", "영업")
        # 첫 줄에서 떼낼 카테고리 접미사
        CATEGORY_SUFFIXES = ("세무사", "회계사", "회계법인", "세무회계", "법무사", "노무사", "관세사")

        for idx, it in enumerate(items):
            if len(candidates) >= MAX_CANDIDATES:
                break
            try:
                text = (it.inner_text() or "").strip()
            except Exception:
                continue
            if len(text) < 15:
                continue
            # 결과 카드인지 휴리스틱 판별
            if not any(m in text for m in CARD_MARKERS):
                continue

            lines = [l.strip() for l in text.split("\n") if l.strip()]
            if not lines:
                continue

            # 이름 — 첫 줄에서 카테고리 접미사 제거
            name = lines[0][:80]
            for cat in CATEGORY_SUFFIXES:
                if name.endswith(cat):
                    name = name[:-len(cat)].strip()
                    break
            if len(name) < 2 or name in ("광고", "예약", "방문자리뷰"):
                continue

            # 리스트 뷰에서 보이는 약식 주소 (강남구 + 동까지)
            short_address = ""
            for l in lines:
                if ("서울" in l or "경기" in l) and any(k in l for k in GANGNAM_KEYWORDS):
                    short_address = l
                    break

            # ── 클릭 → entryIframe 에서 전화/주소/홈페이지 추출 ──
            phone = ""
            full_address = ""
            homepage = ""
            try:
                clickable = (
                    it.query_selector("a.tit") or
                    it.query_selector("a.place_bluelink") or
                    it.query_selector("span.place_bluelink") or
                    it.query_selector("a") or
                    it
                )
                clickable.click(timeout=5000)
                page.wait_for_timeout(1800)

                entry_frame = _get_entry_frame(page)
                if entry_frame is not None:
                    try:
                        entry_frame.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception:
                        pass
                    page.wait_for_timeout(900)

                    try:
                        entry_text = entry_frame.inner_text("body")
                    except Exception:
                        entry_text = ""
                    phone = _first(PHONE_RE, entry_text)

                    # 상세 주소: 서울/경기 시작 + 강남 키워드 포함하는 줄 중 가장 긴 것
                    addr_cands = [
                        l.strip() for l in entry_text.split("\n")
                        if l.strip().startswith(("서울", "경기"))
                        and any(k in l for k in GANGNAM_KEYWORDS)
                        and 8 < len(l.strip()) < 120
                    ]
                    if addr_cands:
                        full_address = max(addr_cands, key=len)

                    # 홈페이지 외부 링크
                    for a in entry_frame.query_selector_all("a"):
                        href = (a.get_attribute("href") or "").strip()
                        if not href.startswith("http"):
                            continue
                        if any(k in href for k in (
                            "naver.com", "naver.me", "place.naver", "map.naver",
                            "instagram.com", "facebook.com", "youtube.com",
                            "blog.naver", "cafe.naver", "ncpwemf",
                        )):
                            continue
                        homepage = href
                        break
            except Exception as e:
                print(f"      ⚠️ 클릭/추출 실패: {type(e).__name__}", flush=True)

            # 전화 없으면 제외 (필수)
            if not phone:
                continue

            key = (name, phone)
            if key in seen:
                continue
            seen.add(key)

            candidates.append({
                "name":     name,
                "address":  full_address or short_address,
                "phone":    phone,
                "homepage": homepage,
            })
            print(f"      [{len(candidates):2}] {name[:24]:24} 📞 {phone}  "
                  f"{'🌐 ' + homepage[:45] if homepage else '(홈페이지 없음)'}", flush=True)

        # 디버그: 카드는 있는데 전화 못 찾았을 때
        if not candidates and items:
            print("   ⚠️ 결과 카드 없음. 첫 li 텍스트 샘플:", flush=True)
            for it in items[:3]:
                try:
                    print(f"      [{(it.inner_text() or '')[:150]!r}]", flush=True)
                except Exception:
                    pass

        browser.close()

    if not candidates:
        return {"error": "후보 업체 없음. searchIframe 진입했으나 결과 미발견."}

    have_homepage = sum(1 for c in candidates if c["homepage"])
    print(f"   → 후보 {len(candidates)}건 수집  (홈페이지 보유 {have_homepage}건)", flush=True)
    return {"candidates": candidates}


# ══════════════════════════════════════════════════════════════
# Node 1 — 홈페이지 + 서브페이지에서 이메일/카톡 추출
# ══════════════════════════════════════════════════════════════
def _scrape_contacts_deep(page, url: str, timeout: int = 15_000) -> Dict[str, str]:
    """url 방문 → text/html 모두에서 이메일·카톡 정규식 + mailto 링크 직접 추출."""
    try:
        page.goto(url, timeout=timeout, wait_until="domcontentloaded")
        page.wait_for_timeout(1800)
    except Exception:
        return {"email": "", "kakao": "", "phone": "", "internal_links": []}

    email = ""
    kakao = ""
    phone = ""
    internal_links: List[str] = []

    # 1. mailto 링크 직접 수집 (가장 정확)
    try:
        mailtos = page.evaluate(
            """() => Array.from(document.querySelectorAll('a[href^="mailto:"]'))
                  .map(a => a.href.replace(/^mailto:/, '').split('?')[0])"""
        )
        for m in mailtos:
            m = m.strip()
            if EMAIL_RE.match(m):
                email = m
                break
    except Exception:
        pass

    # 2. innerText + HTML 모두에서 정규식 매칭
    try:
        text = page.inner_text("body")
    except Exception:
        text = ""
    try:
        html = page.content()
    except Exception:
        html = ""
    combined = (text + "\n" + html)

    if not email:
        email = _first(EMAIL_RE, combined)
    if not kakao:
        kakao = _first(KAKAO_RE, combined)
    if not phone:
        phone = _first(PHONE_RE, text)

    # 3. 내부 contact-like 링크 수집 (다음 단계 BFS용)
    try:
        from urllib.parse import urlparse
        domain = urlparse(url).netloc
        links = page.evaluate(
            """(domain) => Array.from(document.querySelectorAll('a[href]'))
                  .map(a => a.href)
                  .filter(h => h.startsWith('http'))
                  .filter(h => new URL(h).hostname.endsWith(domain))""",
            domain,
        )
        # contact/about/문의/info 키워드 우선
        pri_pat = re.compile(r"(contact|about|문의|inquiry|info|회사|메일|mail)", re.I)
        prioritized = [l for l in links if pri_pat.search(l)]
        # 중복 제거 + 5개로 제한
        seen_l = set()
        for l in prioritized:
            if l not in seen_l and l != url:
                seen_l.add(l)
                internal_links.append(l)
            if len(internal_links) >= 5:
                break
    except Exception:
        pass

    return {"email": email, "kakao": kakao, "phone": phone, "internal_links": internal_links}


def enrich_node(state: State) -> dict:
    """이메일·카톡·홈페이지는 선택 — 연락처(전화)만 필수.
    홈페이지 있는 후보는 이메일/카톡 추출을 시도하고,
    없거나 못 찾아도 후보는 그대로 보존."""
    if state.get("error"):
        return state
    target = state.get("target_count") or TARGET_COUNT
    print(f"\n🔎 [Node 1] 후보 보강 (이메일/카톡 — 선택사항, 목표 {target}건)…", flush=True)

    companies: List[Dict[str, Any]] = []

    with sync_playwright() as p:
        browser, ctx = _new_context(p, HEADLESS)
        page = ctx.new_page()

        for idx, cand in enumerate(state.get("candidates", []), 1):
            if len(companies) >= target:
                break

            name = cand["name"]
            phone = cand["phone"]
            homepage = cand.get("homepage") or ""

            if not phone:
                # 필수 누락 — 이론상 search_node에서 걸러졌지만 안전망
                print(f"   [{idx:>2}] {name[:30]:30}  ✗ 전화 미발견 → 제외", flush=True)
                continue

            print(f"   [{idx:>2}] {name[:30]:30}  📞 {phone}", flush=True)

            email = ""
            kakao = ""

            if homepage:
                print(f"        → 홈페이지: {homepage}", flush=True)
                tried = {homepage}

                # 1차: 홈페이지 메인 (mailto + text + html)
                c = _scrape_contacts_deep(page, homepage)
                email = c["email"]; kakao = c["kakao"]

                # 2차: 페이지에서 발견된 내부 contact-like 링크
                if not email:
                    for link in c.get("internal_links", []):
                        if link in tried:
                            continue
                        tried.add(link)
                        print(f"        → 내부 시도: {link[:65]}", flush=True)
                        c2 = _scrape_contacts_deep(page, link, timeout=10_000)
                        if c2["email"]:
                            email = c2["email"]
                            kakao = kakao or c2["kakao"]
                            break

                # 3차: 정형 서브경로 fallback
                if not email:
                    base = homepage.rstrip("/")
                    for sub in SUBPATHS:
                        sub_url = base + sub
                        if sub_url in tried:
                            continue
                        tried.add(sub_url)
                        c3 = _scrape_contacts_deep(page, sub_url, timeout=6_000)
                        if c3["email"]:
                            email = c3["email"]
                            kakao = kakao or c3["kakao"]
                            print(f"        → 서브 발견: {sub}", flush=True)
                            break

                if email:
                    print(f"        ✓ 📧 {email}  {f'💬 {kakao}' if kakao else ''}", flush=True)
                else:
                    print(f"        ⚪ 이메일 미발견 (선택 항목 — 수집 유지)", flush=True)
            else:
                print(f"        ⚪ 홈페이지 없음 (선택 항목 — 수집 유지)", flush=True)

            companies.append({
                "name":     name,
                "address":  cand.get("address") or "",
                "phone":    phone,
                "email":    email,
                "kakao":    kakao,
                "homepage": homepage,
            })

        browser.close()

    have_email    = sum(1 for c in companies if c["email"])
    have_kakao    = sum(1 for c in companies if c["kakao"])
    have_homepage = sum(1 for c in companies if c["homepage"])
    print(f"   → 최종 {len(companies)}건 수집  (목표 {target}건)", flush=True)
    print(f"     · 전화: {len(companies)}건 (필수)  "
          f"· 이메일: {have_email}건  · 카톡: {have_kakao}건  · 홈페이지: {have_homepage}건", flush=True)
    return {"companies": companies}


# ══════════════════════════════════════════════════════════════
# Node 2 — 텍스트 파일 저장
# ══════════════════════════════════════════════════════════════
def save_node(state: State) -> dict:
    if state.get("error"):
        return state
    print("\n💾 [Node 2] 텍스트 파일 저장…", flush=True)

    companies = state.get("companies", [])
    ts = datetime.now()
    out = Path(__file__).parent / f"강남_회계사_사무실_{ts:%Y%m%d_%H%M%S}.txt"

    target = state.get("target_count") or TARGET_COUNT
    have_email    = sum(1 for c in companies if c.get("email"))
    have_kakao    = sum(1 for c in companies if c.get("kakao"))
    have_homepage = sum(1 for c in companies if c.get("homepage"))

    lines: List[str] = [
        "강남 회계사 사무실 수집 결과",
        f"  조건       : 지역=강남 · 업종=회계사 · 연락처(전화) 필수 · 이메일·홈페이지·카톡 선택",
        f"  수집일시   : {ts:%Y-%m-%d %H:%M:%S}",
        f"  목표/실제  : {target}건 / {len(companies)}건",
        f"  보유율     : 이메일 {have_email}/{len(companies)} · 카톡 {have_kakao}/{len(companies)} · 홈페이지 {have_homepage}/{len(companies)}",
        f"  데이터소스 : 네이버 플레이스 + 각 업체 홈페이지",
        "=" * 72,
        "",
    ]

    for i, c in enumerate(companies, 1):
        lines.extend([
            f"[{i}] {c['name']}",
            f"    주소    : {c.get('address') or '(미수집)'}",
            f"    연락처  : {c['phone']}",
            f"    이메일  : {c['email']}",
            f"    카톡채널: {c.get('kakao') or '(없음)'}",
            f"    홈페이지: {c.get('homepage') or '(없음)'}",
            "",
        ])

    if not companies:
        lines.append("⚠️ 전화번호가 확보된 업체를 찾지 못했습니다.")
        lines.append("   - 네이버 지도 UI가 변경됐을 가능성")
        lines.append("   - 검색어를 바꿔 재시도해 보세요 (예: '역삼동 세무사', '강남 회계법인')")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"   저장: {out}", flush=True)
    return {"output_path": str(out)}


# ══════════════════════════════════════════════════════════════
# LangGraph 조립
# ══════════════════════════════════════════════════════════════
_wf = StateGraph(State)
_wf.add_node("search", search_node)
_wf.add_node("enrich", enrich_node)
_wf.add_node("save",   save_node)

_wf.set_entry_point("search")
_wf.add_edge("search", "enrich")
_wf.add_edge("enrich", "save")
_wf.add_edge("save",   END)
app = _wf.compile()


# ══════════════════════════════════════════════════════════════
# 실행부
# ══════════════════════════════════════════════════════════════
def run(query: str = SEARCH_QUERY, count: int = TARGET_COUNT) -> None:
    t0 = datetime.now()
    print(f"🚀 강남 회계사 사무실 수집 시작: {t0:%Y-%m-%d %H:%M:%S}")
    print(f"   검색어: {query}")
    print(f"   목표  : {count}건  (이메일+전화 필수)")

    state = app.invoke({"query": query, "target_count": count})

    if state.get("error"):
        print(f"\n❌ 오류: {state['error']}")
        sys.exit(1)

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n✅ 완료 ({elapsed:.1f}초)")
    print(f"   → {state.get('output_path')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="강남 회계사 사무실 정보 수집 (네이버 플레이스 + 홈페이지)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--query", default=SEARCH_QUERY,
                        help=f"검색어 (기본: '{SEARCH_QUERY}')")
    parser.add_argument("--count", type=int, default=TARGET_COUNT,
                        help=f"목표 수집 건수 (기본: {TARGET_COUNT})")
    args = parser.parse_args()
    run(args.query, args.count)
