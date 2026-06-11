"""
스케줄 도구 — 예약 시각/주기에 에이전트가 자기 자신에게 명령을 내려 실행

핵심 아이디어:
  사용자: "매일 9시 SK하이닉스 분석해서 알려줘"
    → schedule_recurring("0 9 * * *", "SK하이닉스 분석해줘") 호출
  매일 9시:
    → 스케줄러가 발화 → fire_callback이 task 문자열을 user 메시지처럼 에이전트에 전달
    → ReAct 루프가 도구를 호출하며 작업 수행
    → 결과를 텔레그램으로 전송

영속성: agent_memory.db 의 apscheduler_jobs 테이블에 저장 (봇 재시작해도 살아남음)
"""
from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from langchain_core.tools import tool
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo  # py<3.9

from memory_store import current_chat_id


log = logging.getLogger("scheduler")

DEFAULT_TZ = os.environ.get("TIMEZONE", "Asia/Seoul")

# 런타임 상태 (telegram_agent.py 에서 주입)
_runtime: dict = {
    "scheduler": None,        # AsyncIOScheduler
    "fire_callback": None,    # async callable(chat_id, task, label)
}


def start_scheduler(db_path: str) -> AsyncIOScheduler:
    """APScheduler 시작. SQLite jobstore로 영구 저장.
    LangGraph 체크포인터/메모리 store와 SQLite 락 충돌을 피하기 위해
    스케줄러 전용 DB 파일을 사용 (agent_memory.db → scheduler.db).
    WAL 모드 + busy_timeout 으로 동시성 안정성도 강화."""
    if _runtime["scheduler"] is not None:
        return _runtime["scheduler"]

    # 스케줄러 전용 DB (agent_memory.db 와 분리)
    from pathlib import Path
    sched_db = str(Path(db_path).with_name("scheduler.db"))

    # WAL 모드 + 5초 busy timeout 으로 락 충돌 최소화
    jobstore = SQLAlchemyJobStore(
        url=f"sqlite:///{sched_db}",
        engine_options={
            "connect_args": {"timeout": 5.0, "check_same_thread": False},
        },
    )
    scheduler = AsyncIOScheduler(
        jobstores={"default": jobstore},
        timezone=DEFAULT_TZ,
    )
    scheduler.start()
    _runtime["scheduler"] = scheduler
    log.info(f"⏰ APScheduler 시작 (tz={DEFAULT_TZ}, db={sched_db})")
    return scheduler


def shutdown_scheduler() -> None:
    sch = _runtime.get("scheduler")
    if sch is not None:
        try:
            sch.shutdown(wait=False)
        except Exception:
            pass


def set_fire_callback(callback) -> None:
    """텔레그램 에이전트가 fire_callback 주입.
    callback(chat_id: int, task: str, label: str) -> awaitable[None]"""
    _runtime["fire_callback"] = callback


async def _fire(chat_id: int, task: str, label: str = ""):
    """예약 작업이 발화될 때 호출되는 모듈 레벨 함수 (jobstore 직렬화용)."""
    cb = _runtime.get("fire_callback")
    if cb is None:
        log.error("fire_callback 미설정 — 작업을 실행할 수 없음")
        return
    try:
        await cb(chat_id, task, label)
    except Exception as e:
        log.exception(f"예약 작업 실행 오류: {e}")


# ==========================================
# when 파서: "+초", "+30m", "+1h", "+1d", ISO datetime
# ==========================================
def _parse_when(s: str) -> datetime:
    s = s.strip()
    if s.startswith("+"):
        rel = s[1:]
        if rel.isdigit():
            return datetime.now(ZoneInfo(DEFAULT_TZ)) + timedelta(seconds=int(rel))
        m = re.match(r"^(\d+)([smhd])$", rel)
        if not m:
            raise ValueError(f"상대시간 형식 오류: {s} (예: +30 / +30m / +1h / +1d)")
        n, unit = int(m.group(1)), m.group(2)
        delta = {
            "s": timedelta(seconds=n),
            "m": timedelta(minutes=n),
            "h": timedelta(hours=n),
            "d": timedelta(days=n),
        }[unit]
        return datetime.now(ZoneInfo(DEFAULT_TZ)) + delta
    else:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo(DEFAULT_TZ))
        return dt


# ==========================================
# Tool 함수들 (모델이 호출)
# ==========================================
@tool
async def schedule_once(when: str, task: str, label: str = "") -> str:
    """특정 시각에 한 번만 실행될 작업을 예약합니다.

    when 형식:
      - ISO datetime (현지시간 가정): '2026-05-14T09:00:00'
      - 상대 시간: '+30' (30초 후) / '+30m' / '+1h' / '+1d'

    task: 그 시각에 에이전트가 받을 자연어 명령
    label: 식별용 라벨 (선택)

    예: schedule_once("+1h", "1시간 후 점검 알림 보내줘")
        schedule_once("2026-05-14T09:00:00", "SK하이닉스 분석 보고서")
    """
    cid = current_chat_id.get()
    if cid is None:
        return "ERROR chat_id 컨텍스트 없음"
    sch = _runtime.get("scheduler")
    if sch is None:
        return "ERROR 스케줄러 미초기화"

    try:
        run_time = _parse_when(when)
    except Exception as e:
        return f"ERROR when 파싱 실패: {e}"

    job = sch.add_job(
        _fire,
        trigger=DateTrigger(run_date=run_time),
        kwargs={"chat_id": cid, "task": task, "label": label},
    )
    return (
        f"OK 1회 예약 완료\n"
        f"  job_id: {job.id}\n"
        f"  시각:   {run_time.isoformat()}\n"
        f"  내용:   {task}"
    )


@tool
async def schedule_recurring(cron: str, task: str, label: str = "") -> str:
    """cron 표현식 기반 반복 작업을 예약합니다.

    cron 5필드: '분 시 일 월 요일'
      - '0 9 * * *'      → 매일 09:00
      - '*/30 * * * *'   → 30분마다
      - '0 8 * * 1-5'    → 평일 08:00
      - '0 0 1 * *'      → 매월 1일 00:00

    task: 발화 시각에 받을 자연어 명령
    label: 식별용 라벨

    예: schedule_recurring("0 9 * * *", "오늘 시황 요약해줘", "morning_brief")
    """
    cid = current_chat_id.get()
    if cid is None:
        return "ERROR chat_id 컨텍스트 없음"
    sch = _runtime.get("scheduler")
    if sch is None:
        return "ERROR 스케줄러 미초기화"

    try:
        trigger = CronTrigger.from_crontab(cron, timezone=DEFAULT_TZ)
    except Exception as e:
        return f"ERROR cron 파싱 실패: {e}"

    job = sch.add_job(
        _fire,
        trigger=trigger,
        kwargs={"chat_id": cid, "task": task, "label": label},
    )
    nxt = job.next_run_time.isoformat() if job.next_run_time else "?"
    return (
        f"OK 반복 예약 완료\n"
        f"  job_id:    {job.id}\n"
        f"  cron:      {cron}\n"
        f"  다음 실행: {nxt}\n"
        f"  내용:      {task}"
    )


@tool
async def list_schedules() -> str:
    """현재 사용자의 예약 작업 전체 목록을 반환합니다."""
    cid = current_chat_id.get()
    sch = _runtime.get("scheduler")
    if sch is None:
        return "ERROR 스케줄러 미초기화"

    jobs = sch.get_jobs()
    mine = [j for j in jobs if j.kwargs.get("chat_id") == cid] if cid else jobs
    if not mine:
        return "(예약된 작업 없음)"

    lines = [f"예약 작업 {len(mine)}개:"]
    for j in mine:
        nxt = j.next_run_time.isoformat() if j.next_run_time else "?"
        task = (j.kwargs.get("task") or "")[:70]
        label = j.kwargs.get("label") or ""
        kind = type(j.trigger).__name__.replace("Trigger", "")
        lines.append(f"- {j.id}  [{kind}]  다음:{nxt}  {label}  → {task}")
    return "\n".join(lines)


@tool
async def cancel_schedule(job_id: str) -> str:
    """job_id로 예약 작업을 취소합니다."""
    sch = _runtime.get("scheduler")
    if sch is None:
        return "ERROR 스케줄러 미초기화"
    try:
        sch.remove_job(job_id)
        return f"OK 취소: {job_id}"
    except Exception as e:
        return f"ERROR 취소 실패: {e}"


SCHEDULER_TOOLS = [schedule_once, schedule_recurring, list_schedules, cancel_schedule]
