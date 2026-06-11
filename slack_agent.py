"""
Slack 봇 ↔ LangGraph ReAct 에이전트 (하이브리드 스킬 + 영구 메모리)

기능:
- 스킬 시스템: skills/*.md 파일 정의, 3가지 트리거 방식
    ① 키워드 자동 매칭   - 메시지에 trigger 단어 있으면 본문 자동 주입
    ② load_skill 도구    - 모델이 직접 호출
    ③ 명시적 지정        - /skill <이름> ... 또는 [스킬:이름] ...
- 영구 메모리:
    ① 대화 히스토리      - SqliteSaver (channel_id별 영구 보존)
    ② 사실 메모리        - remember/recall/list_memories/forget 도구
- 도구 카테고리:
    브라우저 12 + 윈도우 7 + 스킬 3 + 메모리 4 = 총 26개
- Slack 특화:
    - Socket Mode (공개 URL 없이 동작)
    - 스레드 기반 대화 (thread_ts 추적)
    - 슬래시 커맨드: /start /help /skills /reload /memory /tools /reset
                     /schedules /cancel /skill

필요 패키지:
    pip install slack-bolt slack-sdk
환경변수 (.env):
    SLACK_BOT_TOKEN=xoxb-...   # Bot User OAuth Token
    SLACK_APP_TOKEN=xapp-...   # App-Level Token (connections:write scope)
    ALLOWED_CHANNEL_IDS=C01234,D05678   # 빈 값이면 전체 허용
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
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
from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler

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
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN_AGENT", "").strip()
SLACK_APP_TOKEN = os.environ.get("SLACK_APP_TOKEN_AGENT", "").strip()
#LLM_BASE_URL    = os.environ.get("LLM_BASE_URL", "http://192.168.0.201:11435/v1")
#MODEL_NAME      = os.environ.get("MODEL_NAME", "qwen3:14b")
#LLM_TIMEOUT     = int(os.environ.get("LLM_TIMEOUT", "300"))

LLM_BASE_URL    = "http://192.168.0.201:11435/v1"
MODEL_NAME      = "qwen3:14b"
LLM_TIMEOUT     = int(300)

MEMORY_DB_PATH  = Path(
    os.environ.get(
        "MEMORY_DB_PATH",
        str(Path(__file__).resolve().parent / "agent_memory.db"),
    )
)
# Slack channel/DM ID 는 문자열 (예: C01234ABCD, D09876WXYZ)
ALLOWED_CHANNEL_IDS: set[str] = {
    x.strip()
    for x in os.environ.get("ALLOWED_CHANNEL_IDS_AGENT", "").split(",")
    if x.strip()
}

# 스킬 전용 채널 — 등록된 스킬 키워드/명시적 스킬 지정이 없는 메시지는 무시
# .env 예: SKILL_ONLY_CHANNEL_IDS_AGENT=C0123AGENT,C0456OTHER
SKILL_ONLY_CHANNEL_IDS: set[str] = {
    x.strip()
    for x in os.environ.get("SKILL_ONLY_CHANNEL_IDS_AGENT", "").split(",")
    if x.strip()
}

# LLM 호출 시 messages 트리밍 상한
LLM_MAX_INPUT_TOKENS = int(os.environ.get("LLM_MAX_INPUT_TOKENS", "8000"))

# 로그 설정
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
LOG_FILE = Path(
    os.environ.get(
        "LOG_FILE",
        str(Path(__file__).resolve().parent / "agent_slack.log"),
    )
)

if not SLACK_BOT_TOKEN:
    print("❌ SLACK_BOT_TOKEN_AGENT 이 .env 에 설정되지 않았습니다.")
    sys.exit(1)

if not SLACK_APP_TOKEN:
    print("❌ SLACK_APP_TOKEN_AGENT 이 .env 에 설정되지 않았습니다.")
    sys.exit(1)


# ==========================================
# 로그 마스킹 필터 (channel_id 끝 4자리만 노출)
# ==========================================
class _ChannelIdMaskFilter(logging.Filter):
    """로그 메시지에서 Slack channel_id 를 끝 4자리만 남기고 마스킹.

    매칭 패턴:
      - 'channel_id=C01234ABCD' → 'channel_id=***ABCD'
      - 'slack-C01234ABCD-0'    → 'slack-***ABCD-0'  (thread_id)
    """

    def __init__(self, also_mask_bare: bool = True) -> None:
        super().__init__()
        self.also_mask_bare = also_mask_bare
        self._known: set[str] = set()
        for x in os.environ.get("ALLOWED_CHANNEL_IDS", "").split(","):
            x = x.strip()
            if x:
                self._known.add(x)

    @staticmethod
    def _mask(s: str) -> str:
        return f"***{s[-4:]}" if len(s) >= 4 else "***"

    def _sub(self, msg: str) -> str:
        def repl_id(m: re.Match) -> str:
            v = m.group(1)
            self._known.add(v)
            return f"channel_id={self._mask(v)}"

        def repl_thread(m: re.Match) -> str:
            v = m.group(1)
            self._known.add(v)
            return f"slack-{self._mask(v)}-{m.group(2)}"

        msg = re.sub(r"channel_id=([A-Z0-9]+)", repl_id, msg)
        msg = re.sub(r"slack-([A-Z0-9]+)-(\d+)", repl_thread, msg)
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
    """콘솔 + 회전 파일 핸들러로 로그 출력. channel_id는 자동 마스킹."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    formatter = logging.Formatter(fmt)
    mask_filter = _ChannelIdMaskFilter()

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
    logging.getLogger("slack_bolt").setLevel(logging.WARNING)
    logging.getLogger("slack_sdk").setLevel(logging.WARNING)
    return logging.getLogger("slack-agent")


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
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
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

_state: dict = {
    "agent":        None,
    "agents":       {},
    "checkpointer": None,
    "aio_conn":     None,
    "slack_client": None,   # AsyncWebClient — 스케줄러 콜백용
}

# channel_id별 실행 중인 태스크 추적
_active_tasks: dict[str, asyncio.Task] = {}

# 작업 중 상황보고 상태: {channel_id: {"steps": list[str], "report_count": int}}
_task_status: dict[str, dict] = {}

MAX_STATUS_REPORTS = 2

_STOP_KEYWORDS   = ["모든 작업 멈춰", "작업 멈춰", "모든 작업 stop", "작업 stop", "멈춰", "stop task"]
_STATUS_KEYWORDS = [
    "어떻게 되", "어떻게 돼", "어때", "어떻게 됐",
    "상황보고", "상황 보고", "상황 알려", "상황 좀",
    "진행상황", "진행 상황", "지금 뭐", "지금 어때",
    "얼마나 됐", "얼마나 남", "다 됐어", "다 됐나",
]


def _build_agent(model_name: str | None = None):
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
    _state["agent"] = _build_agent()
    start_scheduler(str(MEMORY_DB_PATH))
    set_fire_callback(scheduled_task_callback)


async def scheduled_task_callback(channel_id: str, task: str, label: str = "") -> None:
    """예약 시각에 스케줄러가 호출. task를 사용자 메시지처럼 에이전트에 전달."""
    log.info(f"⏰ 예약 발화 channel_id={channel_id} label='{label}' task='{task[:80]}'")
    client = _state.get("slack_client")

    chat_id_token   = current_chat_id.set(channel_id)
    explicit_token  = current_explicit_skill.set(None)
    try:
        if client is not None:
            label_str = f"[{label}] " if label else ""
            await client.chat_postMessage(
                channel=channel_id,
                text=f"⏰ 예약 작업 시작 {label_str}\n→ {task[:200]}",
            )

        thread_id = f"slack-{channel_id}-0"
        _sched_config = {
            "recursion_limit": 30,
            "run_name": "slack-scheduled",
            "metadata": {
                "channel_id": str(channel_id),
                "label": label,
                "model": MODEL_NAME,
            },
            "tags": ["slack", "scheduled", MODEL_NAME],
        }
        try:
            result = await get_agent().ainvoke(
                {"messages": [{"role": "user", "content": task}]},
                config={"configurable": {"thread_id": thread_id}, **_sched_config},
            )
        except ValueError as ve:
            if "tool_calls that do not have a corresponding ToolMessage" in str(ve):
                log.warning("⏰ 예약 작업: 체크포인터 오염 감지 → suffix=1 로 재시도")
                thread_id = f"slack-{channel_id}-1"
                result = await get_agent().ainvoke(
                    {"messages": [{"role": "user", "content": task}]},
                    config={"configurable": {"thread_id": thread_id}, **_sched_config},
                )
            else:
                raise

        last = result["messages"][-1]
        content = getattr(last, "content", "") or "(빈 응답)"

        if client is not None:
            for i in range(0, len(content), 3000):
                await client.chat_postMessage(
                    channel=channel_id, text=content[i:i + 3000]
                )
    except Exception as e:
        log.exception("예약 작업 실행 오류")
        if client is not None:
            await client.chat_postMessage(
                channel=channel_id, text=f"⚠️ 예약 작업 실패: {e}"
            )
    finally:
        current_chat_id.reset(chat_id_token)
        current_explicit_skill.reset(explicit_token)


# ==========================================
# thread_suffix 영속 저장/로드
# ==========================================
_THREAD_SUFFIX_KEY = "__thread_suffix__"


def _load_thread_suffix(channel_id: str) -> int:
    try:
        with sqlite3.connect(str(MEMORY_DB_PATH)) as c:
            row = c.execute(
                "SELECT value FROM memories WHERE chat_id=? AND key=?",
                (channel_id, _THREAD_SUFFIX_KEY),
            ).fetchone()
            return int(row[0]) if row else 0
    except Exception:
        return 0


def _save_thread_suffix(channel_id: str, suffix: int) -> None:
    try:
        now = int(time.time())
        with sqlite3.connect(str(MEMORY_DB_PATH)) as c:
            c.execute(
                """
                INSERT INTO memories(chat_id, key, value, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(chat_id, key) DO UPDATE SET
                    value=excluded.value, updated_at=excluded.updated_at
                """,
                (channel_id, _THREAD_SUFFIX_KEY, str(suffix), now, now),
            )
    except Exception as e:
        log.warning(f"thread_suffix 저장 실패: {e}")


def get_agent(model_name: str | None = None):
    if _state["agent"] is None:
        raise RuntimeError("agent 미초기화 — init_agent()를 먼저 호출하세요.")
    if not model_name or model_name == MODEL_NAME:
        return _state["agent"]
    if model_name not in _state["agents"]:
        log.info(f"🔀 스킬 모델 에이전트 생성: {model_name}")
        _state["agents"][model_name] = _build_agent(model_name)
    return _state["agents"][model_name]


# ==========================================
# 직접 디스패치 (스킬 키워드 → LLM 없이 바로 실행)
# ==========================================
_BASE_DIR   = str(Path(__file__).resolve().parent)
_PYTHON     = str(Path(__file__).resolve().parent / "venv" / "Scripts" / "python.exe")
_SUBPROC_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def _make_browser_local(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "-c",
         f"import asyncio\nfrom browser_use_local import run_browser_task\n"
         f"result = asyncio.run(run_browser_task({repr(task)}, headless=False))\nprint(result)"],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace", env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


def _make_browser_cloud(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "-c",
         f"import asyncio\nfrom browser_use_cloud import run_browser_task\n"
         f"result = asyncio.run(run_browser_task({repr(task)}))\nprint(result)"],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace", env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


def _make_code_graph(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "code_graph_local.py", "--task", task],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace", env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


def _make_gemma_agent(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "gemma_agent.py", "--task", task],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=300, encoding="utf-8", errors="replace", env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


def _make_computer_use(task: str) -> tuple[str, str]:
    import subprocess
    r = subprocess.run(
        [_PYTHON, "computer_use_graph.py", "--task", task],
        cwd=_BASE_DIR, capture_output=True, text=True,
        timeout=600, encoding="utf-8", errors="replace", env=_SUBPROC_ENV,
    )
    return r.stdout.strip(), r.stderr.strip()


# ── 공통 유틸 ─────────────────────────────────────────────────
def _extract_path_from_task(task: str, extensions: list | None = None) -> str | None:
    """task 텍스트에서 파일/폴더 경로 추출.
    우선순위:
      1. '저장 경로: <path>' 패턴 (handle_file_event가 생성)
      2. Windows 절대 경로 (드라이브 문자 포함)
    extensions: 허용 확장자 목록(None이면 무조건 반환)
    """
    m = re.search(r'저장 경로:\s*(.+?)(?:\n|$)', task)
    if m:
        p = m.group(1).strip()
        if extensions is None or any(p.lower().endswith(e) for e in extensions):
            return p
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


# ── 이미지 첨부 전용 디스패치 (_handle_file_event에서 사용) ────
# (trigger_keywords_list, runner_func)
_IMAGE_DISPATCH: list[tuple[list[str], callable]] = [
    (
        ["gemini_ocr", "이미지 마크다운", "이미지마크다운",
         "gemini ocr", "gemini 마크다운", "gemini pro", "이미지 텍스트"],
        _make_gemini_ocr,
    ),
    (["bill_ocr_hybrid"], _make_bill_ocr_hybrid),
    (["bill_ocr_test"],   _make_bill_ocr_test),
]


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


def _parse_direct_skill(msg: str) -> tuple[callable | None, str]:
    msg_stripped = msg.strip()
    for trigger, runner in DIRECT_DISPATCH:
        if msg_stripped.lower().startswith(trigger):
            task = msg_stripped[len(trigger):].strip()
            if not task:
                task = trigger
            return runner, task
    return None, msg_stripped


# ==========================================
# 인가 확인
# ==========================================
def _authorized(channel_id: str) -> bool:
    if not ALLOWED_CHANNEL_IDS:
        return True
    return channel_id in ALLOWED_CHANNEL_IDS


# ==========================================
# Slack 메시지 전송 헬퍼
# ==========================================
async def _slack_send(
    client,
    channel_id: str,
    text: str,
    thread_ts: str | None = None,
) -> str | None:
    """메시지 전송 후 ts(timestamp) 반환. thread_ts 지정 시 스레드에 답글."""
    try:
        result = await client.chat_postMessage(
            channel=channel_id,
            text=text,
            **({"thread_ts": thread_ts} if thread_ts else {}),
        )
        return result.get("ts")
    except Exception as e:
        log.warning(f"Slack 메시지 전송 실패: {e}")
        return None


async def _slack_update(
    client,
    channel_id: str,
    ts: str,
    text: str,
) -> None:
    """기존 메시지를 업데이트 (Telegram의 edit_text 대응)."""
    try:
        await client.chat_update(channel=channel_id, ts=ts, text=text)
    except Exception as e:
        log.warning(f"Slack 메시지 업데이트 실패: {e}")


# ==========================================
# 직접 디스패치 실행
# ==========================================
async def _run_direct(
    runner: callable,
    task: str,
    channel_id: str,
    thread_ts: str | None,
    client,
) -> None:
    """직접 디스패치 실행: LLM 없이 스크립트 직접 실행 → Slack 결과 전송."""
    status_ts = await _slack_send(client, channel_id, "🔄 실행 중…", thread_ts)

    try:
        stdout, stderr = await asyncio.to_thread(runner, task)

        if status_ts:
            await _slack_update(client, channel_id, status_ts, "✅ 완료")

        content = stdout or stderr or "(출력 없음)"
        if not stdout and stderr:
            content = f"⚠️ 오류:\n{stderr}"

    except asyncio.CancelledError:
        await _slack_send(client, channel_id, "⛔ 작업이 중지되었습니다.", thread_ts)
        return
    except Exception as e:
        log.exception("직접 디스패치 오류")
        content = f"⚠️ 실행 오류: {e}"

    for i in range(0, len(content), 3000):
        await _slack_send(client, channel_id, content[i:i + 3000], thread_ts)


# ==========================================
# 에이전트 실행 (Telegram _run_agent 대응)
# ==========================================
async def _run_agent(
    channel_id: str,
    user_msg: str,
    thread_ts: str | None,
    client,
) -> None:
    """에이전트 실행 + Slack 결과 전송. handle_message / handle_file_share 공용."""
    explicit_skill, remaining = skill_loader.parse_explicit(user_msg)
    if explicit_skill:
        log.info(f"[channel_id={channel_id}] 명시적 스킬: {explicit_skill.name}")
        user_msg = remaining or f"위 '{explicit_skill.name}' 스킬 절차를 시작해 주세요."

    keyword_matches = skill_registry.match_by_keyword(user_msg)
    if keyword_matches:
        log.info(f"[channel_id={channel_id}] 키워드 매칭 스킬: {[s.name for s in keyword_matches]}")

    active_model: str | None = None
    skill_candidates = ([explicit_skill] if explicit_skill else []) + keyword_matches
    for _sk in skill_candidates:
        if _sk and _sk.model:
            active_model = _sk.model
            break
    if active_model:
        log.info(f"[channel_id={channel_id}] 스킬 모델 오버라이드: {active_model}")

    log.info(f"[channel_id={channel_id}] 입력: {user_msg[:200]}")

    chat_id_token  = current_chat_id.set(channel_id)
    explicit_token = current_explicit_skill.set(explicit_skill)

    status_ts = await _slack_send(
        client, channel_id,
        "🔄 작업 시작…\n(복잡한 작업은 수십 초~수 분 걸릴 수 있습니다)",
        thread_ts,
    )

    suffix    = _load_thread_suffix(channel_id)
    lg_thread = f"slack-{channel_id}-{suffix}"

    steps: list[str] = []
    _task_status[channel_id] = {"steps": steps, "report_count": 0}
    last_edit_at = [time.time()]
    EDIT_THROTTLE = 2.0  # Slack rate limit 고려 (1초당 1회 업데이트 안전)

    async def _refresh(force: bool = False) -> None:
        if status_ts is None:
            return
        now = time.time()
        if not force and now - last_edit_at[0] < EDIT_THROTTLE:
            return
        last_edit_at[0] = now
        text = "🔄 작업 중…\n" + "\n".join(steps[-8:])
        await _slack_update(client, channel_id, status_ts, text[:3000])

    final_messages = None
    all_msgs: list = []   # try 블록 밖에서도 접근 가능하도록 초기화
    t0 = time.time()

    try:
        agent = get_agent(active_model)
        prev_count = 0
        try:
            snap = await agent.aget_state({"configurable": {"thread_id": lg_thread}})
            prev_count = len(snap.values.get("messages", []) or [])
        except Exception:
            pass

        async for event in agent.astream_events(
            {"messages": [{"role": "user", "content": user_msg}]},
            config={
                "configurable": {"thread_id": lg_thread},
                "recursion_limit": 30,
                "run_name": "slack-msg",
                "metadata": {
                    "channel_id": str(channel_id),
                    "model": active_model or MODEL_NAME,
                    "msg_preview": user_msg[:100],
                },
                "tags": ["slack", active_model or MODEL_NAME],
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
                for i in range(len(steps) - 1, -1, -1):
                    if steps[i].startswith(f"🔧 {name}"):
                        steps[i] = f"✅ {name}"
                        break
                else:
                    steps.append(f"✅ {name}")
                await _refresh()
            elif kind == "on_chat_model_start":
                if not steps or steps[-1] != "💭 추론 중…":
                    steps.append("💭 추론 중…")
                    await _refresh()
            elif kind == "on_chat_model_end":
                if steps and steps[-1] == "💭 추론 중…":
                    steps.pop()
            elif kind == "on_chain_end" and name == "LangGraph":
                out = event.get("data", {}).get("output", {})
                if isinstance(out, dict):
                    final_messages = out.get("messages")

        elapsed = time.time() - t0
        log.info(f"[channel_id={channel_id}] 총 소요: {elapsed:.1f}s")

        if status_ts is not None:
            await _slack_update(
                client, channel_id, status_ts,
                f"✅ 완료 ({elapsed:.1f}s)\n" + "\n".join(steps[-8:]),
            )

        # 풀히스토리 → 이번 턴 신규 메시지 추출 (로그용)
        try:
            snap = await agent.aget_state({"configurable": {"thread_id": lg_thread}})
            all_msgs = snap.values.get("messages", []) or []
        except Exception:
            all_msgs = final_messages or []
        new_messages = all_msgs[prev_count:]
        log.info(f"[channel_id={channel_id}] === ReAct 단계 ({len(new_messages)}개 신규) ===")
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
        log.info(f"[channel_id={channel_id}] === 루프 종료 ===")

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
            new_suffix = suffix + 1
            _save_thread_suffix(channel_id, new_suffix)
            log.warning(
                f"[channel_id={channel_id}] 체크포인터 오염 감지 → suffix={new_suffix} 로 복구"
            )
            content = (
                "⚠️ 이전 대화 기록이 손상되어 자동으로 초기화했습니다.\n"
                "메시지를 다시 한 번 보내주세요. (사실 메모리는 유지됩니다)"
            )
        else:
            log.exception("에이전트 실행 오류")
            content = f"⚠️ 에이전트 오류: {e}"
    except asyncio.CancelledError:
        log.info(f"[channel_id={channel_id}] 작업 취소됨")
        await _slack_send(client, channel_id, "⛔ 작업이 중지되었습니다.", thread_ts)
        return
    except Exception as e:
        log.exception("에이전트 실행 오류")
        content = f"⚠️ 에이전트 오류: {e}"
    finally:
        current_chat_id.reset(chat_id_token)
        current_explicit_skill.reset(explicit_token)
        _task_status.pop(channel_id, None)

    # <think>...</think> 태그 제거
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    if not content:
        log.warning(f"[channel_id={channel_id}] ⚠️ 빈 응답")
        content = "⚠️ 응답을 생성하지 못했습니다. 다시 시도해주세요."

    # ── 도구 결과 직접 첨부 (LLM 요약·생략 방지 안전망) ─────────────────────────
    if all_msgs:
        _appended = False
        for _msg in reversed(all_msgs):
            if getattr(_msg, "name", None) == "read_file":
                _raw = getattr(_msg, "content", "") or ""
                if len(_raw) > 300:
                    if "--- 내용" in _raw:
                        _sep = _raw.find("\n", _raw.find("--- 내용"))
                        _raw = _raw[_sep + 1:].strip() if _sep >= 0 else _raw
                    if _raw and len(_raw) > len(content) + 500:
                        log.info("[channel_id=%s] read_file 결과 직접 첨부 (%d자, LLM=%d자)",
                                 _mask_cid(channel_id), len(_raw), len(content))
                        content = (content + "\n\n" + _raw).strip()
                        _appended = True
                break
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
                            log.info("[channel_id=%s] run_powershell stdout 직접 첨부 (%d자, LLM=%d자)",
                                     _mask_cid(channel_id), len(_stdout), len(content))
                            content = (content + "\n\n" + _stdout).strip()
                    break

    # Slack 메시지 3000자 단위 분할
    for i in range(0, len(content), 3000):
        await _slack_send(client, channel_id, content[i:i + 3000], thread_ts)


# ==========================================
# Slack 앱 생성
# ==========================================
app = AsyncApp(token=SLACK_BOT_TOKEN)


# ==========================================
# 슬래시 커맨드 핸들러
# (Slack 앱 설정에서 각 커맨드를 등록해야 합니다)
# ==========================================
def _mask_cid(cid: str) -> str:
    """채널 ID 끝 4자리만 노출 (로그용)."""
    return f"***{cid[-4:]}" if len(cid) >= 4 else "***"


@app.command("/start")
async def cmd_start(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/start] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다. 허용된 채널에서 사용해주세요.")
        return
    msg = (
        f"🤖 LangGraph ReAct 에이전트\n"
        f"모델: {MODEL_NAME}\n"
        f"도구 {len(TOOLS)}개 (번들 {len(BUNDLED_TOOLS)} + 브라우저 {len(BROWSER_TOOLS)} "
        f"+ 윈도우 {len(WINDOWS_TOOLS)} + 스킬 {len(SKILL_TOOLS)} + 메모리 {len(MEMORY_TOOLS)} "
        f"+ 스케줄 {len(SCHEDULER_TOOLS)} + 코딩 {len(CODING_TOOLS)} + 파일 {len(FILE_TOOLS)})\n"
        f"스킬 {len(skill_registry.skills)}개 로드됨\n\n"
        f"자연어로 명령하면 모델이 알아서 도구를 선택합니다.\n\n"
        f"슬래시 커맨드:\n"
        f"/skills  /skill <이름> <내용>  /reload\n"
        f"/memory  /tools  /reset\n"
        f"/schedules  /cancel <job_id>"
    )
    await client.chat_postMessage(channel=channel_id, text=msg)


@app.command("/help")
async def cmd_help(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/help] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다. 허용된 채널에서 사용해주세요.")
        return
    msg = (
        "📋 *슬래시 커맨드 목록*\n\n"
        "🌐 *브라우저 / 웹 자동화*\n"
        "```"
        "키워드                      | 기능\n"
        "--------------------------- | --------------------\n"
        "browser_use_local           | 브라우저 자동화 (로컬)\n"
        "browser_use_cloud           | 브라우저 자동화 (클라우드)\n"
        "computer_use_graph          | 화면 마우스/키보드\n"
        "```\n"
        "💻 *코드 실행*\n"
        "```"
        "code_graph_local            | Python 코드 생성·실행\n"
        "```\n"
        "🛠 *슬래시 커맨드*\n"
        "`/start` `/help` `/skills` `/reload`\n"
        "`/memory` `/tools` `/reset`\n"
        "`/schedules` `/cancel <job_id>` `/skill <이름> <내용>`\n\n"
        "🛑 *작업 중지*\n"
        "• `작업 멈춰`\n"
        "• `모든 작업 멈춰`\n\n"
        "💬 *사용 예시*\n"
        "• `browser_use_local 네이버에서 날씨 검색해줘`\n"
        "• `code_graph_local 바탕화면 파일 목록 엑셀로 만들어줘`\n"
        "• 키워드 없으면 일반 AI 대화"
    )
    await client.chat_postMessage(channel=channel_id, text=msg)


@app.command("/skills")
async def cmd_skills(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/skills] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다. 허용된 채널에서 사용해주세요.")
        return
    text = "🧩 등록된 스킬:\n\n" + skill_registry.list_summary()
    text += "\n\n사용법: `/skill <이름> <요청내용>`\n예: `/skill 네이버주식분석 SK하이닉스`"
    await client.chat_postMessage(channel=channel_id, text=text[:3000])


@app.command("/reload")
async def cmd_reload(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/reload] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다.")
        return
    n = skill_registry.reload()
    await client.chat_postMessage(channel=channel_id, text=f"🔄 스킬 재로드: {n}개")


@app.command("/memory")
async def cmd_memory(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/memory] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다.")
        return
    with sqlite3.connect(str(MEMORY_DB_PATH)) as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT key, value FROM memories WHERE chat_id = ? ORDER BY updated_at DESC",
            (channel_id,),
        ).fetchall()
    if not rows:
        await client.chat_postMessage(channel=channel_id, text="📭 저장된 사실 메모리 없음")
        return
    lines = ["🧠 사실 메모리:"]
    for r in rows:
        v = r["value"]
        if len(v) > 100:
            v = v[:100] + "..."
        lines.append(f"• {r['key']}: {v}")
    await client.chat_postMessage(channel=channel_id, text="\n".join(lines)[:3000])


@app.command("/schedules")
async def cmd_schedules(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/schedules] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다.")
        return
    sch = scheduler_tools._runtime.get("scheduler")
    if sch is None:
        await client.chat_postMessage(channel=channel_id, text="⚠️ 스케줄러 미초기화")
        return
    jobs = [j for j in sch.get_jobs() if j.kwargs.get("chat_id") == channel_id]
    if not jobs:
        await client.chat_postMessage(channel=channel_id, text="📭 예약된 작업 없음")
        return
    lines = ["⏰ 예약 작업:"]
    for j in jobs:
        nxt   = j.next_run_time.isoformat() if j.next_run_time else "?"
        task  = (j.kwargs.get("task") or "")[:60]
        label = j.kwargs.get("label") or ""
        kind  = type(j.trigger).__name__.replace("Trigger", "")
        lines.append(f"• `{j.id}` [{kind}] 다음:{nxt} {label}\n  → {task}")
    await client.chat_postMessage(channel=channel_id, text="\n".join(lines)[:3000])


@app.command("/cancel")
async def cmd_cancel(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/cancel] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다.")
        return
    job_id = (body.get("text") or "").strip()
    if not job_id:
        await client.chat_postMessage(channel=channel_id, text="사용법: `/cancel <job_id>`")
        return
    sch = scheduler_tools._runtime.get("scheduler")
    if sch is None:
        await client.chat_postMessage(channel=channel_id, text="⚠️ 스케줄러 미초기화")
        return
    try:
        sch.remove_job(job_id)
        await client.chat_postMessage(channel=channel_id, text=f"🗑 취소: {job_id}")
    except Exception as e:
        await client.chat_postMessage(channel=channel_id, text=f"⚠️ 취소 실패: {e}")


@app.command("/reset")
async def cmd_reset(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/reset] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다.")
        return
    new_suffix = _load_thread_suffix(channel_id) + 1
    _save_thread_suffix(channel_id, new_suffix)
    await client.chat_postMessage(
        channel=channel_id,
        text=f"🧹 대화 히스토리 초기화 (thread_suffix={new_suffix}, 사실 메모리는 유지)",
    )


@app.command("/tools")
async def cmd_tools(ack, respond, body, client):
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/tools] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다.")
        return
    lines = ["🔧 도구 목록:"]
    for t in TOOLS:
        doc = (t.description or "").splitlines()[0]
        lines.append(f"• {t.name} — {doc}")
    msg = "\n".join(lines)
    for i in range(0, len(msg), 3000):
        await client.chat_postMessage(channel=channel_id, text=msg[i:i + 3000])


@app.command("/skill")
async def cmd_skill(ack, respond, body, client):
    """/skill <이름> <내용>  →  [스킬:이름] 내용 으로 변환해 에이전트에 전달."""
    await ack()
    channel_id = body.get("channel_id", "")
    log.info("[/skill] channel=%s", _mask_cid(channel_id))
    if not _authorized(channel_id):
        await respond("❌ 이 채널에서는 사용할 수 없습니다.")
        return
    text = (body.get("text") or "").strip()
    if not text:
        await client.chat_postMessage(
            channel=channel_id,
            text="사용법: `/skill <이름> <요청내용>`\n예: `/skill 네이버주식분석 SK하이닉스`",
        )
        return
    # "[스킬:이름] 내용" 형식으로 래핑
    parts = text.split(None, 1)
    skill_name = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    wrapped = f"[스킬:{skill_name}] {rest}".strip()

    # 직접 에이전트 호출 (스레드 없이 채널에 응답)
    task = asyncio.create_task(
        _run_agent(channel_id, wrapped, None, client)
    )
    _active_tasks[channel_id] = task
    task.add_done_callback(lambda t: _active_tasks.pop(channel_id, None))


# ==========================================
# 메시지 이벤트 핸들러
# ==========================================
def _extract_event_info(event: dict) -> tuple[str, str, str | None]:
    """이벤트에서 (channel_id, user_text, thread_ts) 추출.
    - 이미 스레드 내 메시지라면 thread_ts 유지 (스레드 내 대화 계속)
    - 새 메시지(스레드 없음)라면 None → 채널/DM에 직접 메시지 전송 (텔레그램 방식)
    """
    channel_id = event.get("channel", "")
    thread_ts  = event.get("thread_ts") or None   # 기존 스레드일 때만 유지
    text = (event.get("text") or "").strip()
    return channel_id, text, thread_ts


@app.event("app_mention")
async def handle_mention(event, client, say):
    """채널에서 봇이 @멘션된 경우."""
    channel_id, text, thread_ts = _extract_event_info(event)
    if not _authorized(channel_id):
        log.warning(f"비인증 channel_id={channel_id} 멘션 무시")
        return

    # 봇 멘션 태그(<@UXXXXXXXX>) 제거
    user_msg = re.sub(r"<@[A-Z0-9]+>", "", text).strip()
    if not user_msg:
        return

    await _dispatch_message(channel_id, user_msg, thread_ts, client)


@app.event("message")
async def handle_message(event, client):
    """DM 또는 허용된 채널 메시지 처리.

    - DM (채널 ID가 'D'로 시작): 모든 메시지 처리
    - 채널: ALLOWED_CHANNEL_IDS에 명시된 채널만 처리
      (ALLOWED_CHANNEL_IDS가 비어 있으면 채널 메시지 무시 — app_mention 이벤트 사용)
    - @멘션이 포함된 메시지는 app_mention 이벤트 핸들러가 처리하므로 여기서 무시
    - bot_id 있는 메시지와 파일 공유 외 서브타입 메시지 무시
    """
    # 봇 자신의 메시지 또는 서브타입 메시지(파일 공유 제외) 무시
    subtype = event.get("subtype", "")
    if event.get("bot_id"):
        return
    if subtype and subtype not in ("file_share",):
        return

    channel_id = event.get("channel", "")
    if not _authorized(channel_id):
        return

    # 파일 공유 (이미지 등) 처리
    if subtype == "file_share" or event.get("files"):
        await _handle_file_event(event, client)
        return

    text = (event.get("text") or "").strip()
    if not text:
        return

    # 채널 메시지 처리 여부 결정
    if not channel_id.startswith("D"):
        if not ALLOWED_CHANNEL_IDS:
            # 허용 채널 목록이 없으면 채널 메시지는 무시 (app_mention 이벤트로만 처리)
            return
        # @멘션이 포함된 메시지는 app_mention 이벤트 핸들러가 처리하므로 중복 방지
        if re.search(r"<@[A-Z0-9]+>", text):
            return

    thread_ts = event.get("thread_ts") or None   # 기존 스레드일 때만 유지
    await _dispatch_message(channel_id, text, thread_ts, client)


async def _handle_file_event(event: dict, client) -> None:
    """이미지/파일 공유 이벤트: 로컬 저장 후 에이전트에 경로 전달."""
    channel_id = event.get("channel", "")
    if not _authorized(channel_id):
        return

    thread_ts = event.get("thread_ts") or event.get("ts")
    caption   = (event.get("text") or "").strip()
    files     = event.get("files", [])

    saved_paths: list[str] = []
    img_dir = Path(__file__).parent / "img"
    img_dir.mkdir(exist_ok=True)

    for f in files:
        file_id   = f.get("id", "")
        mimetype  = f.get("mimetype", "")
        url_priv  = f.get("url_private_download") or f.get("url_private", "")
        name      = f.get("name", f"slack_{file_id}")

        if not url_priv:
            continue

        local_path = img_dir / f"slack_{file_id}_{name}"
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url_priv,
                    headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"},
                ) as resp:
                    if resp.status == 200:
                        with open(local_path, "wb") as fout:
                            fout.write(await resp.read())
                        saved_paths.append(str(local_path))
                        log.info(f"[channel_id={channel_id}] 파일 저장: {local_path}")
        except Exception as e:
            log.warning(f"파일 다운로드 실패 {file_id}: {e}")

    if not saved_paths:
        return

    # ── 이미지 직접 디스패치: caption에 키워드 → LLM 없이 바로 실행 ──
    caption_lower = caption.lower()
    img_runner = None
    for kw_list, runner in _IMAGE_DISPATCH:
        if any(kw.lower() in caption_lower for kw in kw_list):
            img_runner = runner
            break

    if img_runner:
        # 첫 번째 이미지 파일 경로 사용 (여러 장이면 첫 번째만)
        img_task = f"저장 경로: {saved_paths[0]}"
        if caption:
            img_task += f"\n사용자 요청: {caption}"
        log.info(f"[channel_id={channel_id}] 이미지 직접 디스패치: {img_runner.__name__}")
        existing = _active_tasks.get(channel_id)
        if existing and not existing.done():
            return
        t = asyncio.create_task(_run_direct(img_runner, img_task, channel_id, thread_ts, client))
        _active_tasks[channel_id] = t
        t.add_done_callback(lambda _t: _active_tasks.pop(channel_id, None))
        return

    user_msg = "[Slack 파일 전송됨]\n저장 경로:\n" + "\n".join(f"  {p}" for p in saved_paths)
    if caption:
        user_msg += f"\n사용자 요청: {caption}"

    await _dispatch_message(channel_id, user_msg, thread_ts, client)


async def _dispatch_message(
    channel_id: str,
    user_msg: str,
    thread_ts: str | None,
    client,
) -> None:
    """공통 메시지 디스패치 로직 (작업 중지/상황보고/직접디스패치/에이전트)."""
    # 작업 중지 명령 감지
    msg_lower = user_msg.lower()
    if any(kw in user_msg or kw in msg_lower for kw in _STOP_KEYWORDS):
        task = _active_tasks.get(channel_id)
        if task and not task.done():
            task.cancel()
            _active_tasks.pop(channel_id, None)
            await _slack_send(client, channel_id, "⛔ 작업을 중지했습니다.", thread_ts)
        else:
            await _slack_send(client, channel_id, "ℹ️ 현재 실행 중인 작업이 없습니다.", thread_ts)
        return

    # 실행 중인 태스크가 있을 때 상황보고 요청 처리
    existing = _active_tasks.get(channel_id)
    if existing and not existing.done():
        is_status_request = any(kw in user_msg for kw in _STATUS_KEYWORDS)
        if is_status_request:
            status = _task_status.get(channel_id, {})
            count  = status.get("report_count", 0)
            if count >= MAX_STATUS_REPORTS:
                await _slack_send(
                    client, channel_id,
                    f"🚫 상황보고는 작업 완료 전 최대 {MAX_STATUS_REPORTS}회까지만 가능합니다.\n"
                    "작업이 완료되면 결과를 알려드립니다.",
                    thread_ts,
                )
            else:
                steps = status.get("steps", [])
                status["report_count"] = count + 1
                remaining  = MAX_STATUS_REPORTS - (count + 1)
                steps_text = "\n".join(steps[-8:]) if steps else "(아직 시작 단계입니다)"
                await _slack_send(
                    client, channel_id,
                    f"📊 현재 진행상황 ({count + 1}/{MAX_STATUS_REPORTS}회):\n"
                    f"{steps_text}\n\n"
                    f"{'⚠️ 이후 상황보고는 불가합니다.' if remaining == 0 else f'(상황보고 {remaining}회 남음)'}",
                    thread_ts,
                )
        else:
            await _slack_send(
                client, channel_id,
                "⚠️ 이전 작업이 아직 실행 중입니다.\n'작업 멈춰' 라고 하면 중지할 수 있습니다.",
                thread_ts,
            )
        return

    # ── 스킬 전용 필터 (채널 + DM 모두 적용) ────────────────────────────────
    # 스킬 키워드 / 명시적 스킬 지정 / 직접 디스패치 키워드가 없으면
    # "스킬명 을 포함해주세요." 안내 메시지를 보내고 종료합니다.
    has_explicit = skill_loader.parse_explicit(user_msg)[0] is not None
    has_keyword  = bool(skill_registry.match_by_keyword(user_msg))
    has_direct   = _parse_direct_skill(user_msg)[0] is not None
    if not (has_explicit or has_keyword or has_direct):
        log.debug(
            "[channel_id=%s] 스킬 없는 메시지 → 안내: %s",
            _mask_cid(channel_id), user_msg[:60],
        )
        await _slack_send(client, channel_id, "스킬명 을 포함해주세요.", thread_ts)
        return
    # ─────────────────────────────────────────────────────────────────────────

    # 직접 디스패치 (스킬 키워드 → LLM 없이 바로 실행)
    runner, skill_task = _parse_direct_skill(user_msg)
    if runner:
        log.info(f"[channel_id={channel_id}] 직접 디스패치: {runner.__name__} | {skill_task[:80]}")
        t = asyncio.create_task(
            _run_direct(runner, skill_task, channel_id, thread_ts, client)
        )
        _active_tasks[channel_id] = t
        t.add_done_callback(lambda _t: _active_tasks.pop(channel_id, None))
        return

    # 일반 LLM 에이전트
    t = asyncio.create_task(_run_agent(channel_id, user_msg, thread_ts, client))
    _active_tasks[channel_id] = t
    t.add_done_callback(lambda _t: _active_tasks.pop(channel_id, None))


# ==========================================
# 메인
# ==========================================
async def _async_main() -> None:
    """비동기 메인: 에이전트 초기화 후 Socket Mode 핸들러 시작."""
    init_memory_db()
    await init_agent()

    # Slack client 를 스케줄러 콜백에서도 사용할 수 있도록 저장
    _state["slack_client"] = app.client
    # file_tools 에 봇 클라이언트 주입 (send_document 등)
    try:
        file_tools.set_bot(app.client)
    except Exception:
        pass

    log.info("✅ ReAct 에이전트 + 체크포인터 + 스케줄러 초기화 완료")

    handler = AsyncSocketModeHandler(app, SLACK_APP_TOKEN)
    try:
        await handler.start_async()
    finally:
        shutdown_scheduler()
        await shutdown_browser()
        await handler.close_async()
        try:
            if _state["aio_conn"] is not None:
                await _state["aio_conn"].close()
        except Exception:
            pass


def main() -> None:
    print("🚀 Slack ReAct 에이전트 시작 (하이브리드 스킬 + 영구 메모리)")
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
    if ALLOWED_CHANNEL_IDS:
        print(f"   허용 channel_id: {ALLOWED_CHANNEL_IDS}")
    else:
        print("   ⚠️ ALLOWED_CHANNEL_IDS 미설정 — 모든 채널/DM 에서 동작")
    print("✅ Socket Mode 시작. Ctrl+C 로 종료.")

    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
