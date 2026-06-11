"""
네이버 예약 페이지 진단용 스크립트.

페이지를 열고 캘린더/시간 슬롯 영역의 HTML 구조를 출력합니다.
출력 결과를 보고 naver_booking_agent.py 의 셀렉터를 보정합니다.

사용:
    python naver_booking_inspect.py --date 2026-05-30
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from playwright.async_api import async_playwright

DEFAULT_URL = "https://booking.naver.com/booking/13/bizes/206046/items/6134274"
DEFAULT_PROFILE_DIR = Path(__file__).resolve().parent / "naver_profile"


async def main_async() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--profile-dir", default=str(DEFAULT_PROFILE_DIR))
    ap.add_argument("--proceed-to-payment", action="store_true",
                    help="첫 시간 슬롯과 '예약하기' 버튼까지 클릭한 뒤 결제 페이지 DOM 을 덤프")
    ap.add_argument("--time", default="16:00", help="--proceed-to-payment 시 이 시각 이후 첫 슬롯")
    args = ap.parse_args()

    pw = await async_playwright().start()
    ctx = await pw.chromium.launch_persistent_context(
        user_data_dir=args.profile_dir,
        headless=False,
        viewport={"width": 1280, "height": 900},
        locale="ko-KR",
    )
    page = ctx.pages[0] if ctx.pages else await ctx.new_page()

    url = f"{args.url}?startDate={args.date}"
    print(f"[goto] {url}")
    await page.goto(url, wait_until="networkidle")
    await page.wait_for_timeout(3000)

    # 1) 캘린더 후보 컨테이너 탐색
    print("\n========== 1) 'calendar' 가 들어간 요소들 ==========")
    info = await page.evaluate(
        """
        () => {
          const out = [];
          const all = document.querySelectorAll('*');
          for (const el of all) {
            const cls = (el.className && el.className.toString) ? el.className.toString() : '';
            const id = el.id || '';
            if (/calendar|datepicker|date_picker|날짜|date_list/i.test(cls + ' ' + id)) {
              out.push({tag: el.tagName, id, cls, sample: el.outerHTML.slice(0, 400)});
              if (out.length > 8) break;
            }
          }
          return out;
        }
        """
    )
    for x in info:
        print(f"- <{x['tag']} id='{x['id']}' class='{x['cls'][:120]}'>")
        print(f"  {x['sample'][:300]}")

    # 2) 본문에서 '30' 텍스트를 가진 클릭 가능 요소들
    print("\n========== 2) 본문에서 '30' 텍스트가 있는 button/a/td/li ==========")
    elems = await page.evaluate(
        """
        () => {
          const out = [];
          const sel = 'button, a, td, li, div[role="button"], span';
          for (const el of document.querySelectorAll(sel)) {
            const t = (el.innerText || '').trim();
            if (t === '30' || /(^|\\s)30(\\s|$)/.test(t)) {
              const rect = el.getBoundingClientRect();
              if (rect.width === 0 && rect.height === 0) continue;
              out.push({
                tag: el.tagName,
                cls: (el.className && el.className.toString) ? el.className.toString() : '',
                id: el.id || '',
                aria: el.getAttribute('aria-label') || '',
                dataDate: el.getAttribute('data-date') || '',
                disabled: el.hasAttribute('disabled') || el.getAttribute('aria-disabled') === 'true',
                text: t.slice(0, 60),
                outer: el.outerHTML.slice(0, 300),
              });
              if (out.length > 20) break;
            }
          }
          return out;
        }
        """
    )
    for x in elems:
        print(
            f"- <{x['tag']} id='{x['id']}' class='{x['cls'][:80]}' "
            f"aria-label='{x['aria']}' data-date='{x['dataDate']}' disabled={x['disabled']}>"
        )
        print(f"  text='{x['text']}'  outer={x['outer'][:200]}")

    # 3) 'data-date' 속성 가진 요소들 모두
    print("\n========== 3) [data-date] 속성을 가진 요소들 ==========")
    dd = await page.evaluate(
        """
        () => Array.from(document.querySelectorAll('[data-date]')).slice(0, 20)
            .map(el => ({tag: el.tagName, dataDate: el.getAttribute('data-date'),
                         cls: (el.className||'').toString().slice(0,80),
                         aria: el.getAttribute('aria-label')||'',
                         disabled: el.hasAttribute('disabled') || el.getAttribute('aria-disabled')==='true'}))
        """
    )
    for x in dd:
        print(x)

    # 4) iframe 사용 여부
    print("\n========== 4) iframe 목록 ==========")
    frames = page.frames
    for f in frames:
        print(f"- frame url={f.url}")

    # 4-1) 시술양식(메뉴) 영역 — '컷' / '메뉴' / '상품' 등의 키워드
    print("\n========== 4-1) 시술양식 영역 후보 ==========")
    menu_areas = await page.evaluate(
        """
        () => {
          const out = [];
          const re = /menu|item_list|product|service|category|biz_item|시술|메뉴|상품/i;
          for (const el of document.querySelectorAll('*')) {
            const cls = (el.className && el.className.toString) ? el.className.toString() : '';
            const id = el.id || '';
            if (re.test(cls + ' ' + id)) {
              out.push({tag: el.tagName, id, cls: cls.slice(0,120),
                        sample: el.outerHTML.slice(0, 280)});
              if (out.length > 10) break;
            }
          }
          return out;
        }
        """
    )
    for x in menu_areas:
        print(f"- <{x['tag']} id='{x['id']}' class='{x['cls']}'>")
        print(f"  {x['sample']}")

    print("\n========== 4-2) '컷' 텍스트를 가진 클릭 가능 요소들 ==========")
    cut_elems = await page.evaluate(
        """
        () => {
          const out = [];
          for (const el of document.querySelectorAll('button, a, li, label, div[role="button"], span')) {
            const t = (el.innerText || '').trim();
            if (!t.includes('컷')) continue;
            const r = el.getBoundingClientRect();
            if (r.width === 0 && r.height === 0) continue;
            out.push({tag: el.tagName, text: t.slice(0,80),
                      cls: (el.className||'').toString().slice(0,100),
                      outer: el.outerHTML.slice(0, 250)});
            if (out.length > 20) break;
          }
          return out;
        }
        """
    )
    for x in cut_elems:
        print(x)

    print("\n========== 4-3) '남자컷' 또는 '다운펌' 텍스트를 가진 요소들 ==========")
    menu_elems = await page.evaluate(
        """
        () => {
          const out = [];
          for (const el of document.querySelectorAll('button, a, li, label, div[role="button"], span')) {
            const t = (el.innerText || '').trim();
            if (!t.includes('남자컷') && !t.includes('다운펌')) continue;
            const r = el.getBoundingClientRect();
            if (r.width === 0 && r.height === 0) continue;
            out.push({tag: el.tagName, text: t.slice(0,80),
                      cls: (el.className||'').toString().slice(0,100),
                      outer: el.outerHTML.slice(0, 250)});
            if (out.length > 20) break;
          }
          return out;
        }
        """
    )
    for x in menu_elems:
        print(x)

    # 5) 캘린더 영역에서 활성/비활성/선택 셀 요약
    print("\n========== 5) calendar_date 버튼들의 상태 요약 ==========")
    cal = await page.evaluate(
        """
        () => {
          const btns = Array.from(document.querySelectorAll('button.calendar_date'));
          return btns.slice(0, 60).map(b => {
            const num = b.querySelector('.num');
            return {
              day: num ? num.textContent.trim() : '',
              cls: b.className,
              disabled: b.hasAttribute('disabled'),
            };
          });
        }
        """
    )
    for x in cal:
        print(x)

    # 6) 시간 슬롯 후보 — 'time', 'slot', 'schedule', 'hour' 키워드 + HH:MM 텍스트
    print("\n========== 6) 시간 슬롯 영역 후보 (class 키워드) ==========")
    time_areas = await page.evaluate(
        """
        () => {
          const out = [];
          const re = /time|slot|schedule|hour|시간|시각/i;
          for (const el of document.querySelectorAll('*')) {
            const cls = (el.className && el.className.toString) ? el.className.toString() : '';
            const id = el.id || '';
            if (re.test(cls + ' ' + id)) {
              out.push({tag: el.tagName, id, cls: cls.slice(0,120),
                        sample: el.outerHTML.slice(0, 280)});
              if (out.length > 10) break;
            }
          }
          return out;
        }
        """
    )
    for x in time_areas:
        print(f"- <{x['tag']} id='{x['id']}' class='{x['cls']}'>")
        print(f"  {x['sample']}")

    print("\n========== 7) 본문에서 'HH:MM' 패턴 텍스트 가진 button/li/div ==========")
    time_btns = await page.evaluate(
        """
        () => {
          const out = [];
          const re = /\\b\\d{1,2}:\\d{2}\\b/;
          for (const el of document.querySelectorAll('button, li, div[role="button"], a')) {
            const t = (el.innerText || '').trim();
            if (!re.test(t)) continue;
            const rect = el.getBoundingClientRect();
            if (rect.width === 0 && rect.height === 0) continue;
            out.push({
              tag: el.tagName,
              cls: (el.className && el.className.toString) ? el.className.toString().slice(0,120) : '',
              disabled: el.hasAttribute('disabled') || el.getAttribute('aria-disabled')==='true',
              text: t.slice(0, 80),
            });
            if (out.length > 30) break;
          }
          return out;
        }
        """
    )
    for x in time_btns:
        print(x)

    # 8) (옵션) 시간 선택 후 '예약하기' 클릭 → 결제 페이지 덤프
    if args.proceed_to_payment:
        import re as _re
        print("\n========== 8) 결제 페이지로 진행 ==========")
        # 시간 슬롯 클릭
        threshold_h, threshold_m = map(int, args.time.split(":"))
        threshold = threshold_h * 60 + threshold_m
        slots = await page.evaluate(
            r"""
            () => Array.from(document.querySelectorAll('button.btn_time')).map((b, i) => {
              let title = '';
              let cur = b;
              for (let depth = 0; depth < 6 && cur; depth++) {
                let prev = cur.previousElementSibling;
                while (prev) {
                  if (prev.classList && prev.classList.contains('time_title')) { title = prev.innerText.trim(); break; }
                  const inner = prev.querySelector && prev.querySelector('.time_title');
                  if (inner) { title = inner.innerText.trim(); break; }
                  prev = prev.previousElementSibling;
                }
                if (title) break;
                cur = cur.parentElement;
              }
              return {index: i, text: (b.innerText||'').trim(), title,
                      disabled: b.hasAttribute('disabled')};
            })
            """
        )
        chosen = None
        for s in slots:
            if s["disabled"]:
                continue
            m = _re.search(r"(\d{1,2}):(\d{2})", s["text"])
            if not m:
                continue
            hh, mm = int(m.group(1)), int(m.group(2))
            if "오후" in s["title"] and hh != 12:
                hh += 12
            elif "오전" in s["title"] and hh == 12:
                hh = 0
            if hh * 60 + mm >= threshold:
                chosen = (s["index"], s["text"], s["title"])
                break
        if chosen is None:
            print("[proceed] 진행할 시간 슬롯을 못 찾음")
        else:
            print(f"[proceed] 시간 슬롯 클릭: index={chosen[0]} ({chosen[2]} {chosen[1]})")
            await page.locator("button.btn_time").nth(chosen[0]).click()
            await page.wait_for_timeout(1000)
            # '예약하기' 버튼
            for txt in ["예약하기", "예약신청", "예약 신청", "다음", "신청하기"]:
                btn = page.get_by_role("button", name=txt).first
                try:
                    if await btn.count() > 0 and await btn.is_visible():
                        await btn.click()
                        print(f"[proceed] '{txt}' 클릭")
                        break
                except Exception:
                    continue
            try:
                await page.wait_for_load_state("networkidle", timeout=15000)
            except Exception:
                pass
            await page.wait_for_timeout(2000)
            print(f"[proceed] 현재 URL: {page.url}")

            print("\n----- 결제 페이지: 결제수단 후보 (현장/방문/매장/네이버페이) -----")
            pay = await page.evaluate(
                r"""
                () => {
                  const out = [];
                  const re = /현장|방문|매장|네이버페이|결제|payment|pay/i;
                  for (const el of document.querySelectorAll('label, button, li, div[role="button"], input[type="radio"]')) {
                    const t = (el.innerText || el.value || '').trim();
                    if (!t || !re.test(t)) continue;
                    const r = el.getBoundingClientRect();
                    if (r.width === 0 && r.height === 0) continue;
                    out.push({tag: el.tagName, text: t.slice(0,80),
                              cls: (el.className||'').toString().slice(0,100),
                              type: el.getAttribute('type'),
                              value: el.getAttribute('value'),
                              outer: el.outerHTML.slice(0, 250)});
                    if (out.length > 20) break;
                  }
                  return out;
                }
                """
            )
            for x in pay:
                print(x)

            print("\n----- 결제 페이지: 약관 동의 체크박스 -----")
            ag = await page.evaluate(
                r"""
                () => {
                  const out = [];
                  const re = /동의|약관|개인정보/;
                  for (const el of document.querySelectorAll('label, input[type="checkbox"]')) {
                    const t = (el.innerText || '').trim();
                    if (!t && el.tagName !== 'INPUT') continue;
                    if (el.tagName === 'INPUT' || re.test(t)) {
                      const r = el.getBoundingClientRect();
                      if (r.width === 0 && r.height === 0) continue;
                      out.push({tag: el.tagName, text: t.slice(0,80),
                                cls: (el.className||'').toString().slice(0,80),
                                id: el.id,
                                name: el.getAttribute('name'),
                                outer: el.outerHTML.slice(0, 200)});
                      if (out.length > 20) break;
                    }
                  }
                  return out;
                }
                """
            )
            for x in ag:
                print(x)

            print("\n----- 결제 페이지: 하단 제출 버튼 후보 -----")
            sb = await page.evaluate(
                r"""
                () => {
                  const out = [];
                  const re = /예약|결제|신청|확인|completed/i;
                  for (const el of document.querySelectorAll('button')) {
                    const t = (el.innerText || '').trim();
                    if (!t || !re.test(t)) continue;
                    const r = el.getBoundingClientRect();
                    if (r.width === 0 && r.height === 0) continue;
                    out.push({text: t.slice(0,40), cls: (el.className||'').toString().slice(0,80),
                              disabled: el.hasAttribute('disabled')});
                    if (out.length > 15) break;
                  }
                  return out;
                }
                """
            )
            for x in sb:
                print(x)

    print("\n브라우저는 열어두었습니다. 확인 후 창을 직접 닫으세요. (Ctrl+C 로 종료)")
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    await ctx.close()
    return 0


def main() -> None:
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    sys.exit(asyncio.run(main_async()))


if __name__ == "__main__":
    main()
