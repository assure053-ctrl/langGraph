"""
Telegram 봇 ↔ LangGraph ReAct 에이전트 (하이브리드 스킬 + 영구 메모리)

기능:
- 스킬 시스템: skills/*.md 파일 정의, 3가지 트리거 방식
    ① 키워드 자동 매칭   - 메시지에 trigger 단어 있으면 본문 자동 주입
    ② load_skill 도구    - 모델이 직접 호출
    ③ 명시적 지정        - /skill <이름> ... 또는 [스킬:이름] ...
- 영구 메모리:
    ① 대화 히스토리      - SqliteSaver (chat_id별 영구 보존)
    ② 사실 메모리        - remember/recall/list_memories/forget 도구
- 도구 카테고리:
    브라우저 12 + 윈도우 7 + 스킬 3 + 메모리 4 = 총 26개
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import socket
import sqlite3
import sys
import time
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import aiosqlite

# Windows cp949 출력 깨짐 방지
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.messages import SystemMessage, HumanMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
import telegram
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ContextTypes, filters,
)

from browser_tools import BROWSER_TOOLS, shutdown_browser
from windows_tools import WINDOWS_TOOLS
import memory_store
from memory_store import MEMORY_TOOLS, current_chat_id, init_db as init_memory_db
import skill_loader
from skill_loader import SKILL_TOOLS, registry as skill_registry
import scheduler_tools
from scheduler_tools import (
    SCHEDULER_TOOLS, start_scheduler, shutdown_scheduler, set_fire_callback,
)
from coding_tools import CODING_TOOLS
import file_tools
from file_tools import FILE_TOOLS
from bundled_tools import BUNDLED_TOOLS


# ==========================================
# 설정
# ==========================================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
#LM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://192.168.0.201:11435/v1")
#MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3:14b")
#LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "300"))

LLM_BASE_URL = "http://192.168.0.201:11435/v1"
MODEL_NAME = "qwen3:14b"
LLM_TIMEOUT = int(300)

MEMORY_DB_PATH = Path(
    os.environ.get(
        "MEMORY_DB_PATH",
        str(Path(__file__).resolve().parent / "agent_memory.db"),
    )
)
ALLOWED_CHAT_IDS = {
    int(x) for x in os.environ.get("ALLOWED_CHAT_IDS", "").split(",") if x.strip().isdigit()
}

# LLM 호출 시 messages 트리밍 상한 (이전 도구 결과 누적으로 컨텍스트 폭증 방지)
# OCR·파일 읽기 등 큰 도구 결과를 전달할 수 있도록 충분히 확보
LLM_MAX_INPUT_TOKENS = int(os.environ.get("LLM_MAX_INPUT_TOKENS", "8000"))

# 로그 설정
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
LOG_FILE = Path(
    os.environ.get(
        "LOG_FILE",
        str(Path(__file__).resolve().parent / "agent.log"),
    )
)

if not TELEGRAM_TOKEN:
    print("❌ TELEGRAM_BOT_TOKEN 이 .env 에 설정되지 않았습니다.")
    print("   .env.example 을 참고하여 .env 파일을 만들어 주세요.")
    sys.exit(1)


class _ChatIdMaskFilter(logging.Filter):
    """로그 메시지에서 chat_id 값을 끝 4자리만 남기고 마스킹.

    매칭 패턴:
      - 'chat_id=1234567890' → 'chat_id=***7890'
      - 'chat-1234567890-0'  → 'chat-***7890-0'  (thread_id)
      - 단독 10자리 숫자가 chat_id와 일치하면 마스킹
    """

    def __init__(self, also_mask_bare: bool = True) -> None:
        super().__init__()
        self.also_mask_bare = also_mask_bare
        self._known: set[str] = set()
        # 환경변수에서 알려진 chat_id 미리 등록
        for x in os.environ.get("ALLOWED_CHAT_IDS", "").split(","):
            x = x.strip()
            if x.isdigit():
                self._known.add(x)

    @staticmethod
    def _mask(s: str) -> str:
        return f"***{s[-4:]}" if len(s) >= 4 else "***"

    def _sub(self, msg: str) -> str:
        def repl_id(m: re.Match) -> str:
            v = m.group(1)
            self._known.add(v)
            return f"chat_id={self._mask(v)}"

        def repl_thread(m: re.Match) -> str:
            v = m.group(1)
            self._known.add(v)
            return f"chat-{self._mask(v)}-{m.group(2)}"

        msg = re.sub(r"chat_id=(\d+)", repl_id, msg)
        msg = re.sub(r"chat-(\d+)-(\d+)", repl_thread, msg)
        # 본문 중에 알려진 chat_id 숫자가 그대로 나오면 마스킹
        if self.also_mask_bare:
            for cid in self._known:
                if cid in msg:
                    msg = msg.replace(cid, self._mask(cid))
        return msg

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            original = record.getMessage()
            masked = self._sub(original)
            if masked != original:
                record.msg = masked
                record.args = None
        except Exception:
            pass
        return True


def _setup_logging() -> logging.Logger:
    """콘솔 + 회전 파일 핸들러로 로그 출력. chat_id는 자동 마스킹."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    formatter = logging.Formatter(fmt)
    mask_filter = _ChatIdMaskFilter()

    root = logging.getLogger()
    root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    for h in list(root.handlers):
        root.removeHandler(h)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.addFilter(mask_filter)
    root.addHandler(console)

    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            str(LOG_FILE), maxBytes=5_000_000, backupCount=5, encoding="utf-8"
        )
        fh.setFormatter(formatter)
        fh.addFilter(mask_filter)
        root.addHandler(fh)
    except Exception as e:
        print(f"⚠️ 로그 파일 설정 실패: {e}")

    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger("telegram-agent")


log = _setup_logging()


# ==========================================
# 명시적 스킬 호출 추적용 contextvar
# ==========================================
current_explicit_skill: contextvars.ContextVar = contextvars.ContextVar(
    "current_explicit_skill", default=None
)


# ==========================================
# 시스템 프롬프트
# ==========================================
BASE_SYSTEM_PROMPT = """당신은 Windows PC를 제어하는 자율 에이전트입니다.
사용자가 한국어로 명령하면, 사용 가능한 도구들을 조합해 작업을 수행하세요.

핵심 원칙:
1. **도구를 적극 활용하세요.** 모르는 것은 추측하지 말고 도구로 직접 확인.
   **절대 금지: 도구 결과를 확인하기 전에 작업이 완료됐다고 보고하는 것.**
   도구 실행 결과에 ERROR가 있으면 반드시 실패로 보고하고 원인을 설명할 것.
   파일 생성 후에는 반드시 Test-Path 또는 list_directory로 존재 확인 후 보고.
2. **사실 메모리 활용**: 작업 시작 전 recall로 관련 컨텍스트를 확인하세요.
   사용자가 자신에 관한 정보(이름, 선호, 자주 쓰는 경로/종목 등)를 말하면
   remember로 저장해 미래에 활용하세요.
3. **스킬 시스템**: 현재 메시지에 관련 스킬 절차가 자동 첨부됐으면 그것을 따르세요.
   첨부 안 됐는데 필요하면 load_skill("이름")으로 절차를 로드.
4. **브라우저 작업은 번들 도구 우선** (매우 중요 — 속도 5배 차이):
   - 페이지에서 정보만 가져오기 → **open_and_extract(url, what="본문"|"표"|"링크"|"전체")**
   - 검색/로그인/폼 입력 → **fill_form_and_submit(url, fields, submit_selector|press_enter_on)**
   - 위 두 도구로 안 되는 세밀한 작업만 micro 도구 사용 (browser_open, browser_click_link 등).
   - 같은 페이지에서 여러 정보가 필요해도 open_and_extract(what="전체") 1번이면 본문+표+링크 한꺼번에 받음.
5. **Windows 작업**: PowerShell = run_powershell, 프로그램 = open_program,
   파일 = read_file/write_file/list_directory.
   **엑셀(.xlsx)·PDF 등 바이너리 파일 생성은 반드시 code_graph_local 스킬** 사용.
   write_file로 xlsx를 만들면 깨진 파일이 됨. run_command로 code_graph_local.py --task "..." 호출.
   **파일 생성 후 반드시 검증**: Test-Path나 list_directory로 파일이 실제 존재하는지 확인 후 보고.
6. **응답은 간결하게**: 작업 결과만 한글로 깔끔히 보고. 도구 호출 과정 생략.
7. **위험한 작업** (시스템 종료, 디스크 포맷, 시스템 디렉터리 삭제 등)은 거부.
8. **한 번에 한 도구씩** 호출하고 결과를 확인한 뒤 다음을 결정.
9. **스케줄 작업**: 사용자가 "매일 N시", "N시간 후", "내일 N시" 등을 말하면 자연어를 cron이나 ISO datetime으로 변환해 schedule_recurring/schedule_once 호출.
   - 한국 시간 기준(Asia/Seoul). 현재 시각이 필요하면 run_powershell("Get-Date") 사용.
10. **코딩 작업**: 코드 수정 요청 시:
    - tree(project_dir, 3) 로 구조 → search_code 로 관련 파일 찾기 → read_file 로 읽기
    - 작은 변경은 edit_file(path, old_string, new_string) — 정확히 일치하는 컨텍스트 필요
    - 큰 변경/새 파일은 write_file
    - 변경 후 run_command 로 lint/test 실행해 검증
    - 작업 폴더는 remember("project_dir", "...") 로 저장해 두면 다음 요청에서 recall 가능
    - git commit/push 는 사용자가 명시할 때만
"""


def _last_user_text(messages: list) -> str:
    """messages 리스트에서 마지막 사용자 메시지 텍스트를 추출."""
    for m in reversed(messages):
        # langchain_core HumanMessage
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
        # dict 형식 fallback
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content", ""))
        if hasattr(m, "type") and m.type == "human":
            return getattr(m, "content", "") or ""
    return ""


def make_prompt(state) -> list:
    """매 LLM 호출 시 동적으로 system prompt 생성.
    - 명시적 스킬 (contextvar) → 본문 주입
    - 키워드 매칭 스킬 → 본문 주입
    - 스킬 목록 요약 항상 첨부 → 모델이 load_skill 호출 가능
    """
    messages = state.get("messages") if isinstance(state, dict) else state.messages
    last_text = _last_user_text(messages)

    skills_to_inject = []

    # ① 명시적
    explicit = current_explicit_skill.get()
    if explicit is not None:
        skills_to_inject.append(explicit)

    # ② 키워드 매칭
    for s in skill_registry.match_by_keyword(last_text):
        if s not in skills_to_inject:
            skills_to_inject.append(s)

    parts = [BASE_SYSTEM_PROMPT]

    if skills_to_inject:
        parts.append("\n=== 이번 메시지에 적용할 스킬 절차 ===")
        for s in skills_to_inject:
            parts.append(f"\n[스킬: {s.name}]\n설명: {s.description}\n절차:\n{s.body}")

    parts.append("\n=== 등록된 스킬 목록 (필요시 load_skill로 본문 호출) ===")
    parts.append(skill_registry.list_summary())

    system_content = "\n".join(parts)

    # 컨텍스트 다이어트: DB에는 풀히스토리 유지하되, LLM에 들어가는 메시지만 트리밍.
    # ReAct 루프에서 도구 결과가 누적돼 컨텍스트가 폭증하는 것을 방지.
    try:
        trimmed = trim_messages(
            list(messages),
            strategy="last",
            token_counter=count_tokens_approximately,
            max_tokens=LLM_MAX_INPUT_TOKENS,
            start_on="human",
            end_on=("human", "tool"),
            include_system=False,
            allow_partial=False,
        )
        if not trimmed:
            # 트리밍 결과가 비면 마지막 user message만이라도 보존
            trimmed = [m for m in messages if isinstance(m, HumanMessage)][-1:]
    except Exception as e:
        log.warning(f"trim_messages 실패 → 원본 사용: {e}")
        trimmed = list(messages)

    return [SystemMessage(content=system_content)] + trimmed


# ==========================================
# LLM + 도구 + 체크포인터
# ==========================================
def build_llm(model_name: str | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=LLM_BASE_URL,
        api_key="dummy",
        model=model_name or MODEL_NAME,
        temperature=0,
        timeout=LLM_TIMEOUT,
        max_tokens=4096,   # 단일 호출 출력 상한 (OCR 등 긴 결과 전달 대응)
    )


TOOLS = (
    BUNDLED_TOOLS + BROWSER_TOOLS + WINDOWS_TOOLS + SKILL_TOOLS + MEMORY_TOOLS
    + SCHEDULER_TOOLS + CODING_TOOLS + FILE_TOOLS
)

# 에이전트와 체크포인터는 비동기 환경에서 초기화 (AsyncSqliteSaver는 async 전용)
_state: dict = {
    "agent": None,        # 기본 모델 에이전트
    "agents": {},         # { model_name: agent }  스킬별 모델 캐시
    "checkpointer": None,
    "aio_conn": None,
    "bot": None,
}

# chat_id별 실행 중인 에이전트 태스크 추적
_active_tasks: dict[int, asyncio.Task] = {}

# 작업 중지 트리거 키워드
_STOP_KEYWORDS = ["모든 작업 멈춰", "작업 멈춰", "모든 작업 stop", "작업 stop", "멈춰", "stop task"]

# (이전 상황보고 키워드 제거됨 — 작업 중 모든 메시지 무시로 단순화)
_STATUS_KEYWORDS = [
    "어떻게 되", "어떻게 돼", "어때", "어떻게 됐",
    "상황보고", "상황 보고", "상황 알려", "상황 좀",
    "진행상황", "진행 상황", "지금 뭐", "지금 어때",
    "얼마나 됐", "얼마나 남", "다 됐어", "다 됐나",
]


def _build_agent(model_name: str | None = None):
    """checkpointer가 준비된 뒤 호출. model_name=None 이면 기본 모델."""
    return create_react_agent(
        model=build_llm(model_name),
        tools=TOOLS,
        prompt=make_prompt,
        checkpointer=_state["checkpointer"],
    )


async def init_agent() -> None:
    """비동기 컨텍스트에서 에이전트 + 체크포인터 + 스케줄러 초기화."""
    if _state["agent"] is not None:
        return
    conn = await aiosqlite.connect(str(MEMORY_DB_PATH))
    checkpointer = AsyncSqliteSaver(conn=conn)
    _state["aio_conn"] = conn
    _state["checkpointer"] = checkpointer
    _state["agent"] = _build_agent()         # 기본 모델
    # 스케줄러 시작 + 발화 콜백 등록
    start_scheduler(str(MEMORY_DB_PATH))
    set_fire_callback(scheduled_task_callback)


async def scheduled_task_callback(chat_id: int, task: str, label: str = "") -> None:
    """예약 시각에 스케줄러가 호출. task를 사용자 메시지처럼 에이전트에 전달."""
    log.info(f"⏰ 예약 발화 chat_id={chat_id} label='{label}' task='{task[:80]}'")
    bot = _state.get("bot")

    chat_id_token = current_chat_id.set(chat_id)
    explicit_token = current_explicit_skill.set(None)
    try:
        if bot is not None:
            label_str = f"[{label}] " if label else ""
            await bot.send_message(
                chat_id=chat_id, text=f"⏰ 예약 작업 시작 {label_str}\n→ {task[:200]}"
            )

        thread_id = f"chat-{chat_id}-0"
        _sched_config = {
            "recursion_limit": 30,
            "run_name": "telegram-scheduled",
            "metadata": {
                "chat_id": str(chat_id),
                "label": label,
                "model": MODEL_NAME,
            },
            "tags": ["telegram", "scheduled", MODEL_NAME],
        }
        try:
            result = await get_agent().ainvoke(
                {"messages": [{"role": "user", "content": task}]},
                config={"configurable": {"thread_id": thread_id}, **_sched_config},
            )
        except ValueError as ve:
            if "tool_calls that do not have a corresponding ToolMessage" in str(ve):
                # 체크포인터 오염 → suffix 1 스레드로 재시도
                log.warning(
                    f"⏰ 예약 작업: 체크포인터 오염 감지 → thread_id suffix=1 로 재시도"
                )
                thread_id = f"chat-{chat_id}-1"
                result = await get_agent().ainvoke(
                    {"messages": [{"role": "user", "content": task}]},
                    config={"configurable": {"thread_id": thread_id}, **_sched_config},
                )
            else:
                raise
        last = result["messages"][-1]
        content = getattr(last, "content", "") or "(빈 응답)"

        if bot is not None:
            for i in range(0, len(content), 4000):
                await bot.send_message(chat_id=chat_id, text=content[i:i + 4000])
    except Exception as e:
        log.exception("예약 작업 실행 오류")
        if bot is not None:
            await bot.send_message(chat_id=chat_id, text=f"⚠️ 예약 작업 실패: {e}")
    finally:
        current_chat_id.reset(chat_id_token)
        current_explicit_skill.reset(explicit_token)


_THREAD_SUFFIX_KEY = "__thread_suffix__"


def _load_thread_suffix(chat_id: int) -> int:
    """SQLite memories 테이블에서 thread_suffix 읽기. 없으면 0."""
    try:
        with sqlite3.connect(str(MEMORY_DB_PATH)) as c:
            row = c.execute(
                "SELECT value FROM memories WHERE chat_id=? AND key=?",
                (chat_id, _THREAD_SUFFIX_KEY),
            ).fetchone()
            return int(row[0]) if row else 0
    except Exception:
        return 0


def _save_thread_suffix(chat_id: int, suffix: int) -> None:
    """SQLite memories 테이블에 thread_suffix 저장 (재시작 후에도 유지)."""
    try:
        import time as _time
        now = int(_time.time())
        with sqlite3.connect(str(MEMORY_DB_PATH)) as c:
            c.execute(
                """
                INSERT INTO memories(chat_id, key, value, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(chat_id, key) DO UPDATE SET
                    value=excluded.value, updated_at=excluded.updated_at
                """,
                (chat_id, _THREAD_SUFFIX_KEY, str(suffix), now, now),
            )
    except Exception as e:
        log.warning(f"thread_suffix 저장 실패: {e}")


def get_agent(model_name: str | None = None):
    """에이전트 반환. model_name 지정 시 해당 모델 에이전트(캐시).
    미초기화 시 RuntimeError."""
    if _state["agent"] is None:
        raise RuntimeError("agent 미초기화 — init_agent()를 먼저 호출하세요.")
    if not model_name or model_name == MODEL_NAME:
        return _state["agent"]
    # 스킬 오버라이드 모델 — 캐시에 없으면 새로 만들어 저장
    if model_name not in _state["agents"]:
        log.info(f"🔀 스킬 모델 에이전트 생성: {model_name}")
        _state["agents"][model_name] = _build_agent(model_name)
    return _state["agents"][model_name]


# ==========================================
# 직접 디스패치 (스킬 키워드 → LLM 없이 바로 실행)
# ==========================================

_BASE_DIR = str(Path(__file__).resolve().parent)
_PYTHON   = str(Path(__file__).resolve().parent / "venv" / "Scripts" / "python.exe")

# 자식 subprocess가 한글을 cp949 대신 utf-8로 출력하도록 강제
_SUBPROC_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

# 스킬명 → (타임아웃초, 실행함수)
# 실행함수는 task 문자열을 받아 (stdout, stderr) 튜플을 반환하는 동기 함수
def _make_browser_local(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "-c",
         f"import asyncio\nfrom browser_use_local import run_browser_task\n"
         f"result = asyncio.run(run_browser_task({repr(task)}, headless=False))\nprint(result)"],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()

def _make_browser_cloud(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "-c",
         f"import asyncio\nfrom browser_use_cloud import run_browser_task\n"
         f"result = asyncio.run(run_browser_task({repr(task)}))\nprint(result)"],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()

def _make_code_graph(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "code_graph_local.py", "--task", task],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()

def _make_gemma_agent(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "gemma_agent.py", "--task", task],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()

def _make_computer_use(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "computer_use_graph.py", "--task", task],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=600, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


# ── 공통 유틸 ─────────────────────────────────────────────────
def _extract_path_from_task(task: str, extensions: list | None = None) -> str | None:
    """task 텍스트에서 파일/폴더 경로 추출.
    우선순위:
      1. '저장 경로: <path>' 패턴 (handle_photo가 생성)
      2. Windows 절대 경로 (드라이브 문자 포함)
    extensions: 허용 확장자 목록(None이면 무조건 반환)
    """
    # 1) 저장 경로: 패턴
    m = re.search(r'저장 경로:\s*(.+?)(?:\n|$)', task)
    if m:
        p = m.group(1).strip()
        if extensions is None or any(p.lower().endswith(e) for e in extensions):
            return p
    # 2) Windows 절대 경로
    for p in re.findall(r'[A-Za-z]:\\[^\s\n"\'<>|?*]+', task):
        if extensions is None or any(p.lower().endswith(e) for e in extensions):
            return p
    return None


# ── 이미지 OCR 스킬 ───────────────────────────────────────────
def _make_gemini_ocr(task: str) -> tuple[str, str]:
    """gemini_ocr.py 직접 실행 → .gemini.txt 파일 읽어 반환."""
    import subprocess
    from pathlib import Path as _Path
    path = _extract_path_from_task(task, extensions=[".png", ".jpg", ".jpeg"])
    if not path:
        return "", (
            "❌ 이미지 경로를 찾을 수 없습니다.\n"
            "파일 경로를 직접 입력하거나 이미지를 전송해주세요.\n"
            f"(입력: {task[:120]})"
        )
    r = subprocess.run(
        [_PYTHON, "gemini_ocr.py", path],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=180, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    # .gemini.txt 결과 파일이 있으면 우선 반환 (stdout보다 신뢰성 높음)
    img_p = _Path(path)
    result_file = img_p.with_name(img_p.stem + ".gemini.txt")
    if result_file.exists():
        try:
            content = result_file.read_text(encoding="utf-8").strip()
            if content:
                header = f"📄 결과 파일: {result_file}\n\n"
                return header + content, (r.stderr.strip() if r.returncode != 0 else "")
        except Exception:
            pass
    return r.stdout.strip(), r.stderr.strip()


def _make_bill_ocr_hybrid(task: str) -> tuple[str, str]:
    """bill_ocr_hybrid.py 직접 실행."""
    import subprocess
    path = _extract_path_from_task(task, extensions=[".png", ".jpg", ".jpeg"])
    if not path:
        return "", "❌ 이미지 경로를 찾을 수 없습니다."
    r = subprocess.run(
        [_PYTHON, "bill_ocr_hybrid.py", path],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


def _make_bill_ocr_test(task: str) -> tuple[str, str]:
    """bill_ocr_test.py 직접 실행."""
    import subprocess
    path = _extract_path_from_task(task, extensions=[".png", ".jpg", ".jpeg"])
    if not path:
        return "", "❌ 이미지 경로를 찾을 수 없습니다."
    r = subprocess.run(
        [_PYTHON, "bill_ocr_test.py", path],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


# ── 파일 변환 스킬 ────────────────────────────────────────────
def _make_creditcard_to_douzone(task: str) -> tuple[str, str]:
    """creditcard_to_douzone.py 직접 실행."""
    import subprocess
    path = _extract_path_from_task(task, extensions=[".xlsx", ".xls", ".csv"])
    if not path:
        return "", "❌ 엑셀/CSV 파일 경로를 찾을 수 없습니다."
    r = subprocess.run(
        [_PYTHON, "creditcard_to_douzone.py", path],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=60, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


def _make_xml_pdf_converter(task: str) -> tuple[str, str]:
    """xml-pdf_converter_excel.py 직접 실행."""
    import subprocess
    path = _extract_path_from_task(task)
    if not path:
        return "", "❌ 파일 또는 폴더 경로를 찾을 수 없습니다."
    r = subprocess.run(
        [_PYTHON, "xml-pdf_converter_excel.py", path],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


def _make_pdf_extractor(task: str) -> tuple[str, str]:
    """pdf_extractor.py --input 직접 실행."""
    import subprocess
    path = _extract_path_from_task(task, extensions=[".pdf"])
    if not path:
        return "", "❌ PDF 파일 경로를 찾을 수 없습니다."
    r = subprocess.run(
        [_PYTHON, "pdf_extractor.py", "--input", path],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=120, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


# ── 수집 스킬 ─────────────────────────────────────────────────
def _make_collect_accountants(task: str) -> tuple[str, str]:
    """collect_accountants.py 직접 실행 (선택적 --region / --limit)."""
    import subprocess
    args = [_PYTHON, "collect_accountants.py"]
    m_region = re.search(r'--region\s+(\S+)', task)
    m_limit  = re.search(r'--limit\s+(\d+)', task)
    if m_region:
        args += ["--region", m_region.group(1)]
    if m_limit:
        args += ["--limit", m_limit.group(1)]
    r = subprocess.run(
        args,
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=600, encoding="utf-8", errors="replace",
        env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


# ── 이미지 첨부 전용 디스패치 (handle_photo에서 사용) ──────────
# (trigger_keywords_list, runner_func)
# caption에 키워드가 포함되면 LLM 없이 직접 실행
_IMAGE_DISPATCH: list[tuple[list[str], callable]] = [
    (
        ["gemini_ocr", "이미지 마크다운", "이미지마크다운",
         "gemini ocr", "gemini 마크다운", "gemini pro", "이미지 텍스트"],
        _make_gemini_ocr,
    ),
    (["bill_ocr_hybrid"], _make_bill_ocr_hybrid),
    (["bill_ocr_test"],   _make_bill_ocr_test),
]


# trigger 키워드 → 실행 함수 매핑 (순서 중요: 긴 키워드 먼저)
DIRECT_DISPATCH: list[tuple[str, callable]] = [
    ("browser_use_local",       _make_browser_local),
    ("browser_use_cloud",       _make_browser_cloud),
    ("code_graph_local",        _make_code_graph),
    ("computer_use_graph",      _make_computer_use),
    ("gemma_agent",             _make_gemma_agent),
    # ── 이미지 OCR (텍스트로 경로 직접 입력 시) ──
    ("bill_ocr_hybrid",         _make_bill_ocr_hybrid),
    ("bill_ocr_test",           _make_bill_ocr_test),
    ("gemini_ocr",              _make_gemini_ocr),
    # ── 파일 변환 ──
    ("xml_pdf_converter_excel", _make_xml_pdf_converter),
    ("xml-pdf_converter_excel", _make_xml_pdf_converter),
    ("creditcard_to_douzone",   _make_creditcard_to_douzone),
    ("pdf_extractor",           _make_pdf_extractor),
    # ── 수집 ──
    ("collect_accountants",     _make_collect_accountants),
]


def _parse_direct_skill(msg: str) -> tuple[str | None, str]:
    """메시지에서 직접 디스패치 스킬 키워드와 task를 분리.
    반환: (runner_func | None, task_text)
    """
    msg_stripped = msg.strip()
    for trigger, runner in DIRECT_DISPATCH:
        if msg_stripped.lower().startswith(trigger):
            task = msg_stripped[len(trigger):].strip()
            if not task:
                task = trigger  # 키워드만 입력하면 키워드 자체를 task로
            return runner, task
    return None, msg_stripped


async def _run_direct(
    runner: callable,
    task: str,
    cid: int,
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """직접 디스패치 실행: LLM 없이 스크립트 직접 실행 → 결과 전송."""
    await context.bot.send_chat_action(chat_id=cid, action=ChatAction.TYPING)

    typing_active = True
    async def _keep_typing():
        while typing_active:
            try:
                await context.bot.send_chat_action(chat_id=cid, action=ChatAction.TYPING)
            except Exception:
                pass
            await asyncio.sleep(4)
    typing_task = asyncio.create_task(_keep_typing())

    try:
        status_msg = await update.message.reply_text("🔄 실행 중…")
    except Exception:
        status_msg = None

    try:
        stdout, stderr = await asyncio.to_thread(runner, task)

        if status_msg:
            try:
                await status_msg.edit_text("✅ 완료")
            except Exception:
                pass

        content = stdout or stderr or "(출력 없음)"
        # stderr만 있으면 오류 표시
        if not stdout and stderr:
            content = f"⚠️ 오류:\n{stderr}"

    except asyncio.CancelledError:
        try:
            await update.message.reply_text("⛔ 작업이 중지되었습니다.")
        except Exception:
            pass
        return
    except Exception as e:
        log.exception("직접 디스패치 오류")
        content = f"⚠️ 실행 오류: {e}"
    finally:
        typing_active = False
        typing_task.cancel()

    await _safe_reply(update, cid, content)


# ==========================================
# Telegram 핸들러
# ==========================================
def _authorized(chat_id: int) -> bool:
    if not ALLOWED_CHAT_IDS:
        return True
    return chat_id in ALLOWED_CHAT_IDS


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    log.info(f"/start from chat_id={cid}")
    if not _authorized(cid):
        await update.message.reply_text(f"❌ 권한 없음. chat_id={cid}")
        return
    msg = (
        f"🤖 LangGraph ReAct 에이전트\n"
        f"모델: {MODEL_NAME}\n"
        f"도구 {len(TOOLS)}개 (번들 {len(BUNDLED_TOOLS)} + 브라우저 {len(BROWSER_TOOLS)} "
        f"+ 윈도우 {len(WINDOWS_TOOLS)} + 스킬 {len(SKILL_TOOLS)} + 메모리 {len(MEMORY_TOOLS)} "
        f"+ 스케줄 {len(SCHEDULER_TOOLS)} + 코딩 {len(CODING_TOOLS)} + 파일 {len(FILE_TOOLS)})\n"
        f"스킬 {len(skill_registry.skills)}개 로드됨\n\n"
        f"자연어로 명령하면 모델이 알아서 도구를 선택합니다.\n\n"
        f"명령:\n"
        f"/skills /skill <이름> <내용> /reload\n"
        f"/memory /tools /reset\n"
        f"/schedules /cancel <job_id>"
    )
    await update.message.reply_text(msg)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    msg = (
        "📋 <b>스킬 목록</b>  (파일명(확장자 제외)을 메시지 앞에 붙이세요)\n\n"
        "🌐 <b>브라우저 / 웹 자동화</b>\n"
        "<pre>"
        "키워드                      | 기능                 | 모델\n"
        "--------------------------- | -------------------- | ----------\n"
        "browser_use_local           | 브라우저 자동화      | GLM Vision\n"
        "browser_use_cloud           | 브라우저 자동화      | Gemini\n"
        "computer_use_graph          | 화면 마우스/키보드   | Gemini\n"
        "playwright_graph_gemini     | DOM 웹 자동화        | Gemini\n"
        "playwright_graph_ollama     | DOM 웹 자동화        | Ollama\n"
        "</pre>\n"
        "💻 <b>코드 실행</b>\n"
        "<pre>"
        "키워드                      | 기능\n"
        "--------------------------- | --------------------\n"
        "code_graph_local            | Python 코드 생성·실행\n"
        "</pre>\n"
        "🖼 <b>OCR / 이미지 분석</b>\n"
        "<pre>"
        "키워드                      | 기능\n"
        "--------------------------- | --------------------\n"
        "bill_ocr_hybrid             | 영수증 OCR (PaddleOCR+VLM)\n"
        "bill_ocr_test               | 영수증 OCR 2단계 검증\n"
        "gemini_ocr                  | 이미지→마크다운\n"
        "</pre>\n"
        "📊 <b>데이터 변환 / 파일 처리</b>\n"
        "<pre>"
        "키워드                      | 기능\n"
        "--------------------------- | --------------------\n"
        "creditcard_to_douzone       | 신용카드→더존 SmartA\n"
        "xml_pdf_converter_excel     | 전자세금계산서→엑셀\n"
        "sam_converter               | 더존→국세청 SAM 파일\n"
        "pdf_extractor               | PDF 텍스트·표 추출\n"
        "text_to_pptx                | 텍스트→디자인 PPTX\n"
        "convert                     | JSON→PPTX/XLSX/TXT\n"
        "</pre>\n"
        "🔍 <b>웹 크롤링 / 데이터 수집</b>\n"
        "<pre>"
        "키워드                      | 기능\n"
        "--------------------------- | --------------------\n"
        "collect_accountants         | 네이버 플레이스 수집\n"
        "naver_booking_agent         | 네이버 예약 자동화\n"
        "</pre>\n"
        "⚖️ <b>한국 법률 검색</b>\n"
        "<pre>"
        "키워드                      | 기능\n"
        "--------------------------- | --------------------\n"
        "법령 / 판례 / 법률          | 법령·판례·행정규칙 검색\n"
        "민법 / 형법 / 상법 등       | 법령 조문 조회\n"
        "손해배상 / 계약 / 해고      | 관련 판례 검색\n"
        "고시 / 훈령 / 예규          | 행정규칙 검색\n"
        "</pre>\n"
        "📈 <b>기타 스킬 (기존)</b>\n"
        "<pre>"
        "키워드                      | 기능\n"
        "--------------------------- | --------------------\n"
        "주식 / 종목                 | 네이버 금융 주가 분석\n"
        "요약 / 링크                 | 웹페이지 URL 요약\n"
        "이미지 / 사진               | 이미지→마크다운\n"
        "코드 / 버그                 | 코드 작성·수정\n"
        "폴더 / 정리                 | 디렉터리 정리\n"
        "</pre>\n"
        "🛠 <b>명령어</b>\n"
        "/start - 봇 시작\n"
        "/help - 도움말\n"
        "/skills - 스킬 상세 목록\n"
        "/reload - 스킬 재로드\n"
        "/memory - 저장된 메모리 확인\n"
        "/tools - 도구 목록\n"
        "/schedules - 예약 작업 목록\n"
        "/cancel &lt;job_id&gt; - 예약 작업 취소\n"
        "/reset - 대화 히스토리 초기화\n\n"
        "🛑 <b>작업 중지</b>\n"
        "실행 중인 작업을 즉시 중단하려면:\n"
        "• <code>작업 멈춰</code>\n"
        "• <code>모든 작업 멈춰</code>\n\n"
        "💬 <b>사용 예시</b>\n"
        "• <code>browser_use_local 네이버에서 날씨 검색해줘</code>\n"
        "• <code>code_graph_local 바탕화면 파일 목록 엑셀로 만들어줘</code>\n"
        "• <code>computer_use_graph 메모장 열고 안녕 입력해줘</code>\n"
        "• <code>bill_ocr_hybrid</code> + 영수증 사진 전송\n"
        "• <code>creditcard_to_douzone</code> + 카드명세 파일 전송\n"
        "• 키워드 없으면 일반 AI 대화"
    )
    await update.message.reply_text(msg, parse_mode="HTML")


async def cmd_skills(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    text = "🧩 등록된 스킬:\n\n" + skill_registry.list_summary()
    text += "\n\n사용법: /skill <이름> <요청내용>\n예: /skill 네이버주식분석 SK하이닉스"
    await update.message.reply_text(text[:4000])


async def cmd_reload(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    n = skill_registry.reload()
    await update.message.reply_text(f"🔄 스킬 재로드: {n}개")


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    # 메모리는 contextvar 의존이므로 직접 SQL 조회
    with sqlite3.connect(str(MEMORY_DB_PATH)) as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT key, value FROM memories WHERE chat_id = ? "
            "ORDER BY updated_at DESC",
            (cid,),
        ).fetchall()
    if not rows:
        await update.message.reply_text("📭 저장된 사실 메모리 없음")
        return
    lines = ["🧠 사실 메모리:"]
    for r in rows:
        v = r["value"]
        if len(v) > 100:
            v = v[:100] + "..."
        lines.append(f"• {r['key']}: {v}")
    await update.message.reply_text("\n".join(lines)[:4000])


async def cmd_schedules(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    sch = scheduler_tools._runtime.get("scheduler")
    if sch is None:
        await update.message.reply_text("⚠️ 스케줄러 미초기화")
        return
    jobs = [j for j in sch.get_jobs() if j.kwargs.get("chat_id") == cid]
    if not jobs:
        await update.message.reply_text("📭 예약된 작업 없음")
        return
    lines = ["⏰ 예약 작업:"]
    for j in jobs:
        nxt = j.next_run_time.isoformat() if j.next_run_time else "?"
        task = (j.kwargs.get("task") or "")[:60]
        label = j.kwargs.get("label") or ""
        kind = type(j.trigger).__name__.replace("Trigger", "")
        lines.append(f"• `{j.id}` [{kind}] 다음:{nxt} {label}\n  → {task}")
    await update.message.reply_text("\n".join(lines)[:4000])


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    if not context.args:
        await update.message.reply_text("사용법: /cancel <job_id>")
        return
    job_id = context.args[0]
    sch = scheduler_tools._runtime.get("scheduler")
    if sch is None:
        await update.message.reply_text("⚠️ 스케줄러 미초기화")
        return
    try:
        sch.remove_job(job_id)
        await update.message.reply_text(f"🗑 취소: {job_id}")
    except Exception as e:
        await update.message.reply_text(f"⚠️ 취소 실패: {e}")


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    # 새 thread_id로 분기 (이전 히스토리는 DB에 남지만 사용 안 함). SQLite에 저장.
    new_suffix = _load_thread_suffix(cid) + 1
    _save_thread_suffix(cid, new_suffix)
    await update.message.reply_text(f"🧹 대화 히스토리 초기화 (thread_suffix={new_suffix}, 사실 메모리는 유지)")


async def cmd_tools(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    lines = ["🔧 도구 목록:"]
    for t in TOOLS:
        doc = (t.description or "").splitlines()[0]
        lines.append(f"• {t.name} — {doc}")
    msg = "\n".join(lines)
    for i in range(0, len(msg), 4000):
        await update.message.reply_text(msg[i:i + 4000])


def _friendly_error(e: Exception) -> str:
    """에러를 사용자 친화적인 한국어 메시지로 변환. 원시 스택/에러문 노출 방지."""
    s = str(e)
    sl = s.lower()
    # LLM 서버 내부 오류 (Ollama runner 실패, 모델 로딩 실패 등)
    if "error code: 5" in sl or "runner failed" in sl or "failed to load" in sl or "internal server error" in sl:
        return "⚠️ AI 모델 서버가 일시적인 오류를 경험했습니다.\n잠시 후 다시 시도해주세요."
    # LLM 타임아웃
    if "timeout" in sl or "timed out" in sl or "read timeout" in sl:
        return "⚠️ AI 응답 시간이 초과됐습니다.\n질문이 복잡하거나 서버가 바쁜 경우입니다. 잠시 후 다시 시도해주세요."
    # LLM 서버 연결 실패
    if ("connection" in sl or "connect error" in sl) and ("11435" in s or "openai" in sl or "ollama" in sl):
        return "⚠️ AI 모델 서버에 연결할 수 없습니다.\n서버 상태를 확인하고 다시 시도해주세요."
    # 브라우저/도구 연결 실패 ("All connection attempts failed" 등)
    if "all connection attempts failed" in sl or "getaddrinfo failed" in sl or "connect" in sl:
        return "⚠️ 도구 실행 중 연결 오류가 발생했습니다.\n잠시 후 다시 시도해주세요."
    # 기타 오류
    return "⚠️ 처리 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."


async def _safe_reply(update: Update, cid: int, text: str) -> None:
    """Telegram reply_text 안전 전송.
    - 4000자 단위 분할
    - RetryAfter 자동 대기
    - 전송 실패 시 최대 2회 재시도 후 오류 알림
    - 청크 간 0.3s 딜레이 (rate limit 방지)
    """
    if not text:
        return
    chunks = [text[i:i + 4000] for i in range(0, len(text), 4000)]
    for idx, chunk in enumerate(chunks):
        sent = False
        for attempt in range(3):
            try:
                await update.message.reply_text(chunk)
                sent = True
                break
            except telegram.error.RetryAfter as e:
                wait = int(getattr(e, "retry_after", 5)) + 1
                log.warning("[chat_id=%s] RetryAfter %ds (청크 %d/%d)", cid, wait, idx + 1, len(chunks))
                await asyncio.sleep(wait)
            except Exception as send_err:
                log.error("[chat_id=%s] reply_text 실패 (청크 %d/%d, 시도 %d): %s",
                          cid, idx + 1, len(chunks), attempt + 1, send_err)
                await asyncio.sleep(1)
        if not sent:
            log.error("[chat_id=%s] 청크 %d/%d 전송 최종 실패", cid, idx + 1, len(chunks))
            try:
                await update.message.reply_text(
                    f"⚠️ 결과 전송 중 오류가 발생했습니다. (파트 {idx + 1}/{len(chunks)})\n"
                    "잠시 후 다시 시도하거나 결과 파일을 직접 확인해주세요."
                )
            except Exception:
                pass
            return  # 이후 청크는 포기
        # 여러 청크일 때 청크 사이 짧은 딜레이
        if idx < len(chunks) - 1:
            await asyncio.sleep(0.3)


async def _run_agent(
    cid: int,
    user_msg: str,
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """에이전트 실행 + 텔레그램 결과 전송. handle_text / handle_photo 공용."""
    # 명시적 스킬 호출 파싱 ([스킬:이름] 또는 "/skill 이름 ..." 슬래시 명령은
    # 텔레그램이 잘라서 args만 넘기지만, 본문에도 [스킬:이름] 형식 허용)
    explicit_skill, remaining = skill_loader.parse_explicit(user_msg)
    if explicit_skill:
        log.info(f"[chat_id={cid}] 명시적 스킬: {explicit_skill.name}")
        user_msg = remaining or f"위 '{explicit_skill.name}' 스킬 절차를 시작해 주세요."

    # 키워드 매칭 사전 로그 (디버그용)
    keyword_matches = skill_registry.match_by_keyword(user_msg)
    if keyword_matches:
        log.info(f"[chat_id={cid}] 키워드 매칭 스킬: "
                 f"{[s.name for s in keyword_matches]}")

    # 스킬 모델 오버라이드 결정
    # 명시적 스킬 우선, 없으면 키워드 매칭 스킬 중 model 필드 있는 첫 번째
    active_model: str | None = None
    skill_candidates = ([explicit_skill] if explicit_skill else []) + keyword_matches
    for _sk in skill_candidates:
        if _sk and _sk.model:
            active_model = _sk.model
            break
    if active_model:
        log.info(f"[chat_id={cid}] 스킬 모델 오버라이드: {active_model}")

    log.info(f"[chat_id={cid}] 입력: {user_msg[:200]}")

    # contextvar 세팅 (도구가 chat_id와 명시적 스킬을 알 수 있도록)
    chat_id_token = current_chat_id.set(cid)
    explicit_token = current_explicit_skill.set(explicit_skill)

    await context.bot.send_chat_action(chat_id=cid, action=ChatAction.TYPING)

    # 작업 완료까지 타이핑 인디케이터 유지 (4초마다 갱신, Telegram TTL=5초)
    typing_active = True
    async def _keep_typing():
        while typing_active:
            try:
                await context.bot.send_chat_action(chat_id=cid, action=ChatAction.TYPING)
            except Exception:
                pass
            await asyncio.sleep(4)
    typing_task = asyncio.create_task(_keep_typing())

    suffix = _load_thread_suffix(cid)        # SQLite에서 읽어 재시작 후에도 유지
    thread_id = f"chat-{cid}-{suffix}"

    # 즉시 피드백: 작업 시작 알림 (사용자가 봇이 살아있다는 걸 바로 인지)
    try:
        status_msg = await update.message.reply_text(
            "🔄 작업 시작…\n(복잡한 작업은 수십 초~수 분 걸릴 수 있습니다)"
        )
    except Exception:
        status_msg = None

    all_msgs: list = []   # try 블록 밖에서도 접근 가능하도록 초기화

    try:
        agent = get_agent(active_model)
        prev_count = 0
        try:
            snap = await agent.aget_state(
                {"configurable": {"thread_id": thread_id}}
            )
            prev_count = len(snap.values.get("messages", []) or [])
        except Exception:
            pass

        # 진행 상황 추적 + 텔레그램 메시지 throttled edit
        steps: list[str] = []
        last_edit_at = [time.time()]
        EDIT_THROTTLE = 1.5  # 초당 최대 ~0.7회 edit (텔레그램 rate limit 안전권)

        async def _refresh(force: bool = False) -> None:
            if status_msg is None:
                return
            now = time.time()
            if not force and now - last_edit_at[0] < EDIT_THROTTLE:
                return
            last_edit_at[0] = now
            text = "🔄 작업 중…\n" + "\n".join(steps[-8:])
            try:
                await status_msg.edit_text(text[:4000])
            except Exception:
                pass  # 동일 텍스트/rate limit 시 무시

        final_messages = None
        t0 = time.time()
        # NOTE: stream_mode 기본값은 "values"가 아닌 이벤트 스트림.
        # version="v2"는 안정화된 이벤트 스키마.
        async for event in agent.astream_events(
            {"messages": [{"role": "user", "content": user_msg}]},
            config={
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 30,
                "run_name": "telegram-msg",
                "metadata": {
                    "chat_id": str(cid),
                    "model": active_model or MODEL_NAME,
                    "msg_preview": user_msg[:100],
                },
                "tags": ["telegram", active_model or MODEL_NAME],
            },
            version="v2",
        ):
            kind = event.get("event", "")
            name = event.get("name", "")

            if kind == "on_tool_start":
                inp = event.get("data", {}).get("input", {})
                preview = json.dumps(inp, ensure_ascii=False)[:60] if inp else ""
                steps.append(f"🔧 {name}({preview})")
                await _refresh()
            elif kind == "on_tool_end":
                # 가장 최근의 같은 이름 step을 완료로 표시
                for i in range(len(steps) - 1, -1, -1):
                    if steps[i].startswith(f"🔧 {name}"):
                        steps[i] = f"✅ {name}"
                        break
                else:
                    steps.append(f"✅ {name}")
                await _refresh()
            elif kind == "on_chat_model_start":
                # 추론 시작 — 진행 표시 (마지막이 추론 중이면 중복 추가 안 함)
                if not steps or steps[-1] != "💭 추론 중…":
                    steps.append("💭 추론 중…")
                    await _refresh()
            elif kind == "on_chat_model_end":
                # 추론 끝 — 마지막 "추론 중..." 제거
                if steps and steps[-1] == "💭 추론 중…":
                    steps.pop()
            elif kind == "on_chain_end" and name == "LangGraph":
                # 그래프 전체 완료 — 최종 메시지 보관
                out = event.get("data", {}).get("output", {})
                if isinstance(out, dict):
                    final_messages = out.get("messages")

        elapsed = time.time() - t0
        log.info(f"[chat_id={cid}] 총 소요: {elapsed:.1f}s")

        # 최종 status 메시지 업데이트
        if status_msg is not None:
            try:
                await status_msg.edit_text(
                    f"✅ 완료 ({elapsed:.1f}s)\n" + "\n".join(steps[-8:])
                )
            except Exception:
                pass

        # 풀히스토리에서 이번 턴 신규 메시지 추출 (디버그 로그용)
        try:
            snap = await agent.aget_state(
                {"configurable": {"thread_id": thread_id}}
            )
            all_msgs = snap.values.get("messages", []) or []
        except Exception:
            all_msgs = final_messages or []
        new_messages = all_msgs[prev_count:]
        log.info(f"[chat_id={cid}] === ReAct 단계 ({len(new_messages)}개 신규) ===")
        for i, m in enumerate(new_messages, 1):
            role = m.__class__.__name__
            tcs = getattr(m, "tool_calls", None)
            content_preview = getattr(m, "content", "") or ""
            if isinstance(content_preview, str):
                content_preview = content_preview.replace("\n", " ")[:200]
            if tcs:
                for tc in tcs:
                    args_str = json.dumps(tc.get("args", {}), ensure_ascii=False)[:300]
                    log.info(f"  [{i}|{role}] 🔧 {tc['name']}({args_str})")
            elif role == "ToolMessage":
                tname = getattr(m, "name", "?")
                log.info(f"  [{i}|{role}] ↳ {tname} → {content_preview}")
            elif content_preview:
                log.info(f"  [{i}|{role}] 💬 {content_preview}")
        log.info(f"[chat_id={cid}] === 루프 종료 ===")

        # 최종 답변 추출 (final_messages 우선, 없으면 풀 state에서)
        msgs = final_messages or all_msgs
        if msgs:
            last = msgs[-1]
            content = getattr(last, "content", str(last))
            if not content:
                content = "(빈 응답)"
        else:
            content = "(응답 없음)"
    except ValueError as e:
        if "tool_calls that do not have a corresponding ToolMessage" in str(e):
            # 이전 세션에서 도구 호출이 완료되지 않아 체크포인터 상태가 오염됨.
            # thread_suffix 를 올려 새 스레드로 자동 복구 (SQLite에 저장 → 재시작 후에도 유지)
            new_suffix = suffix + 1
            _save_thread_suffix(cid, new_suffix)
            log.warning(
                f"[chat_id={cid}] 체크포인터 오염 감지(미완료 tool_call) "
                f"→ thread_suffix={new_suffix} 로 자동 복구"
            )
            content = (
                "⚠️ 이전 대화 기록이 손상되어 자동으로 초기화했습니다.\n"
                "메시지를 다시 한 번 보내주세요. (사실 메모리는 유지됩니다)"
            )
        else:
            log.exception("에이전트 실행 오류")
            content = _friendly_error(e)
            if status_msg is not None:
                try:
                    await status_msg.edit_text("❌ 오류 발생")
                except Exception:
                    pass
    except asyncio.CancelledError:
        log.info(f"[chat_id={cid}] 작업 취소됨")
        try:
            await update.message.reply_text("⛔ 작업이 중지되었습니다.")
        except Exception:
            pass
        return
    except Exception as e:
        log.exception("에이전트 실행 오류")
        content = _friendly_error(e)
        if status_msg is not None:
            try:
                await status_msg.edit_text("❌ 오류 발생")
            except Exception:
                pass
    finally:
        typing_active = False
        typing_task.cancel()
        current_chat_id.reset(chat_id_token)
        current_explicit_skill.reset(explicit_token)

    # <think>...</think> 태그 제거
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    # think 태그 제거 후 빈 응답 처리
    if not content:
        log.warning(f"[chat_id={cid}] ⚠️ 빈 응답: 모델이 생각 태그만 반환했거나 응답 없음")
        content = "⚠️ 응답을 생성하지 못했습니다. 다시 시도해주세요."

    # ── 도구 결과 직접 첨부 (LLM 요약·생략 방지 안전망) ─────────────────────────
    # qwen3 계열은 read_file 결과를 요약·생략하는 경향.
    # "도구 결과가 LLM 응답보다 500자 이상 길면" → LLM 응답을 서두로 두고 도구 결과를 덧붙임.
    # (LLM이 완전히 포함하면 도구 결과 ≈ content 길이 → 조건 불충족 → 중복 없음)
    if all_msgs:
        _appended = False

        # 1순위: 가장 최근 read_file 결과
        for _msg in reversed(all_msgs):
            if getattr(_msg, "name", None) == "read_file":
                _raw = getattr(_msg, "content", "") or ""
                if len(_raw) > 300:
                    # "파일: ...\n--- 내용 (N줄) ---\n" 헤더 제거
                    if "--- 내용" in _raw:
                        _sep = _raw.find("\n", _raw.find("--- 내용"))
                        _raw = _raw[_sep + 1:].strip() if _sep >= 0 else _raw
                    # 도구 결과가 LLM 응답보다 500자 이상 길면 직접 첨부
                    if _raw and len(_raw) > len(content) + 500:
                        log.info("[chat_id=%s] read_file 결과 직접 첨부 (%d자, LLM=%d자)",
                                 cid, len(_raw), len(content))
                        content = (content + "\n\n" + _raw).strip()
                        _appended = True
                break

        # 2순위: read_file 없거나 짧을 때 → 가장 최근 run_powershell stdout
        if not _appended:
            for _msg in reversed(all_msgs):
                if getattr(_msg, "name", None) == "run_powershell":
                    _raw = getattr(_msg, "content", "") or ""
                    if "[stdout]" in _raw:
                        _s = _raw.find("[stdout]") + len("[stdout]")
                        _e_candidates = [_raw.find(k) for k in ("[stderr]", "[exit_code]") if k in _raw]
                        _e = min(_e_candidates) if _e_candidates else len(_raw)
                        _stdout = _raw[_s:_e].strip()
                        if len(_stdout) > 200 and len(_stdout) > len(content) + 500:
                            log.info("[chat_id=%s] run_powershell stdout 직접 첨부 (%d자, LLM=%d자)",
                                     cid, len(_stdout), len(content))
                            content = (content + "\n\n" + _stdout).strip()
                    break

    # Telegram 메시지 4096자 제한 → 4000자 단위로 분할 (안전 전송)
    await _safe_reply(update, cid, content)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cid = update.effective_chat.id
    if not _authorized(cid):
        log.warning(f"비인증 chat_id={cid} 메시지 무시")
        return
    user_msg = (update.message.text or "").strip()
    if not user_msg:
        return

    # 작업 중지 명령 감지
    msg_lower = user_msg.lower()
    if any(kw in user_msg or kw in msg_lower for kw in _STOP_KEYWORDS):
        task = _active_tasks.get(cid)
        if task and not task.done():
            task.cancel()
            _active_tasks.pop(cid, None)
            await update.message.reply_text("⛔ 작업을 중지했습니다.")
        else:
            await update.message.reply_text("ℹ️ 현재 실행 중인 작업이 없습니다.")
        return

    # 실행 중인 태스크가 있을 때 → 중지 명령 외 모든 메시지 무시
    existing = _active_tasks.get(cid)
    if existing and not existing.done():
        return  # 조용히 무시 (중지 명령은 위에서 이미 처리됨)

    # 직접 디스패치 우선 시도 (스킬 키워드 감지 → LLM 없이 바로 실행)
    runner, skill_task = _parse_direct_skill(user_msg)
    if runner:
        log.info(f"[chat_id={cid}] 직접 디스패치: {runner.__name__} | {skill_task[:80]}")
        # 즉각 타이핑 인디케이터 (task 시작 전 지연 없이 바로 표시)
        try:
            await context.bot.send_chat_action(chat_id=cid, action=ChatAction.TYPING)
        except Exception:
            pass
        t = asyncio.create_task(_run_direct(runner, skill_task, cid, update, context))
        _active_tasks[cid] = t
        t.add_done_callback(lambda _t: _active_tasks.pop(cid, None))
        return

    # ── 스킬 포함 여부 확인 ──────────────────────────────────────────────────
    # 명시적 스킬([스킬:이름] / /skill 이름) 또는 키워드 자동매칭이 없으면 안내 후 종료
    # → LLM 추론 자체를 시작하지 않음 (직접 디스패치는 위에서 이미 체크됨)
    has_explicit = skill_loader.parse_explicit(user_msg)[0] is not None
    has_keyword  = bool(skill_registry.match_by_keyword(user_msg))
    if not (has_explicit or has_keyword):
        log.debug(f"[chat_id={cid}] 스킬 없는 메시지 → 안내 반환: {user_msg[:60]}")
        await update.message.reply_text(
            "🎯 스킬명을 포함한 작업에 특화되어 있습니다.\n"
            "📚 추론형식은 LLM 채널 이용바랍니다."
        )
        return

    # 스킬 포함 → LLM 에이전트 실행
    # 즉각 타이핑 인디케이터 (task 시작 전 지연 없이 바로 표시)
    try:
        await context.bot.send_chat_action(chat_id=cid, action=ChatAction.TYPING)
    except Exception:
        pass
    task = asyncio.create_task(_run_agent(cid, user_msg, update, context))
    _active_tasks[cid] = task
    task.add_done_callback(lambda t: _active_tasks.pop(cid, None))


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """텔레그램 이미지 메시지: 로컬에 저장 후 경로를 에이전트에 전달."""
    cid = update.effective_chat.id
    if not _authorized(cid):
        return
    # 가장 큰 해상도 사진 선택
    photo = update.message.photo[-1]
    tg_file = await context.bot.get_file(photo.file_id)
    img_dir = Path(__file__).parent / "img"
    img_dir.mkdir(exist_ok=True)
    local_path = img_dir / f"telegram_{photo.file_unique_id}.jpg"
    await tg_file.download_to_drive(str(local_path))
    caption = (update.message.caption or "").strip()
    log.info(f"[chat_id={cid}] 사진 저장: {local_path} caption='{caption[:80]}'")

    existing = _active_tasks.get(cid)
    if existing and not existing.done():
        return  # 작업 중 무시

    # 즉각 타이핑 인디케이터
    try:
        await context.bot.send_chat_action(chat_id=cid, action=ChatAction.TYPING)
    except Exception:
        pass

    # ── 이미지 직접 디스패치: caption에 키워드 → LLM 없이 바로 실행 ──
    caption_lower = caption.lower()
    img_runner = None
    for kw_list, runner in _IMAGE_DISPATCH:
        if any(kw.lower() in caption_lower for kw in kw_list):
            img_runner = runner
            break

    if img_runner:
        img_task = f"저장 경로: {local_path}"
        if caption:
            img_task += f"\n사용자 요청: {caption}"
        log.info(f"[chat_id={cid}] 이미지 직접 디스패치: {img_runner.__name__}")
        t = asyncio.create_task(_run_direct(img_runner, img_task, cid, update, context))
        _active_tasks[cid] = t
        t.add_done_callback(lambda _t: _active_tasks.pop(cid, None))
        return

    # 직접 디스패치 미해당 → LLM 에이전트 처리
    user_msg = f"[텔레그램 이미지 전송됨]\n저장 경로: {local_path}"
    if caption:
        user_msg += f"\n사용자 요청: {caption}"
    task = asyncio.create_task(_run_agent(cid, user_msg, update, context))
    _active_tasks[cid] = task
    task.add_done_callback(lambda t: _active_tasks.pop(cid, None))


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    err = context.error
    if isinstance(err, telegram.error.Conflict):
        # 동일 토큰으로 다른 인스턴스가 getUpdates 중 → 잠시 대기 후 재시도
        log.error(
            "❌ Conflict: 같은 봇 토큰으로 다른 인스턴스가 실행 중입니다! "
            "30초 대기 후 재시도합니다. 이전 프로세스를 먼저 종료하세요."
        )
        await asyncio.sleep(30)
    elif isinstance(err, (telegram.error.NetworkError, telegram.error.TimedOut)):
        # 일시적 네트워크 오류 — PTB가 자동 재시도하므로 WARNING으로만 기록
        log.warning(f"⚠️ Network 오류 (자동 재시도): {err.__class__.__name__}: {err}")
    else:
        log.exception("Unhandled error", exc_info=err)


# ==========================================
# 싱글 인스턴스 보호 (소켓 락)
# ==========================================
_LOCK_PORT = int(os.environ.get("AGENT_LOCK_PORT", "47823"))
_lock_sock: socket.socket | None = None


def _acquire_instance_lock() -> bool:
    """127.0.0.1:{AGENT_LOCK_PORT} 에 바인드해 단일 실행 보장.
    이미 다른 인스턴스가 실행 중이면 False 반환."""
    global _lock_sock
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
        s.bind(("127.0.0.1", _LOCK_PORT))
        s.listen(1)
        _lock_sock = s
        return True
    except OSError:
        return False


# ==========================================
# 메인
# ==========================================
def main() -> None:
    # ── 싱글 인스턴스 체크 ──────────────────────────────────────────
    if not _acquire_instance_lock():
        print(
            f"❌ 이미 Agent 봇 인스턴스가 실행 중입니다 (포트 {_LOCK_PORT} 점유됨).\n"
            "   이전 프로세스를 먼저 종료한 뒤 다시 시작하세요."
        )
        sys.exit(1)
    log.info(f"✅ 싱글 인스턴스 락 획득 (포트 {_LOCK_PORT})")

    # 메모리 DB 초기화 (memories 테이블 생성)
    init_memory_db()

    print(f"🚀 Telegram ReAct 에이전트 시작 (하이브리드 스킬 + 영구 메모리)")
    print(f"   LLM:  {MODEL_NAME} @ {LLM_BASE_URL}")
    print(f"   DB:   {MEMORY_DB_PATH}")
    print(f"   도구: {len(TOOLS)}개 "
          f"(번들 {len(BUNDLED_TOOLS)} + 브라우저 {len(BROWSER_TOOLS)} "
          f"+ 윈도우 {len(WINDOWS_TOOLS)} + 스킬 {len(SKILL_TOOLS)} "
          f"+ 메모리 {len(MEMORY_TOOLS)} + 스케줄 {len(SCHEDULER_TOOLS)} "
          f"+ 코딩 {len(CODING_TOOLS)} + 파일 {len(FILE_TOOLS)})")
    print(f"   스킬: {len(skill_registry.skills)}개 로드됨")
    for s in skill_registry.skills.values():
        print(f"         - {s.name}: {s.description}")
    if ALLOWED_CHAT_IDS:
        print(f"   허용 chat_id: {ALLOWED_CHAT_IDS}")
    else:
        print(f"   ⚠️ ALLOWED_CHAT_IDS 미설정 — 누구든 봇과 대화 가능")

    async def _post_init(_app):
        _state["bot"] = _app.bot
        file_tools.set_bot(_app.bot)   # send_document 도구에 봇 주입
        await init_agent()
        log.info("✅ ReAct 에이전트 + 체크포인터 + 스케줄러 초기화 완료")

    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .post_init(_post_init)
        .build()
    )

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("skills", cmd_skills))
    app.add_handler(CommandHandler("reload", cmd_reload))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(CommandHandler("tools", cmd_tools))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("schedules", cmd_schedules))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    # /skill <name> <text>  → 본문이 [스킬:name] text 로 변환되어 handle_text 로
    app.add_handler(
        MessageHandler(filters.Regex(r"^/skill\s+\S+"), handle_text)
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_error_handler(on_error)

    async def _post_shutdown(_app):
        shutdown_scheduler()
        await shutdown_browser()
        try:
            if _state["aio_conn"] is not None:
                await _state["aio_conn"].close()
        except Exception:
            pass
    app.post_shutdown = _post_shutdown

    print("✅ 봇 폴링 시작. Ctrl+C 로 종료.")
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
