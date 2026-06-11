"""
텔레그램 봇 동시 실행 런처 + 자동 재시작 워치독

봇 구성:
  1. Agent 봇    (telegram_agent.py)  — 빠른 모델 + 전체 도구
  2. LLM 봇      (bots/bot_llm.py)   — 추론 특화 모델 (gemma4:31b) + 순수 대화
  3. Voice 봇    (bots/bot_voice.py) — 음성 수신 + Whisper 변환 + 기록 알람

실행:
  python telegram_main_bots.py           # 3개 전체 실행
  python telegram_main_bots.py agent     # Agent 봇만
  python telegram_main_bots.py llm       # LLM 봇만
  python telegram_main_bots.py voice     # Voice 봇만
  python telegram_main_bots.py agent llm # 복수 선택

워치독:
  - 각 봇 프로세스를 10초마다 감시
  - 종료 감지 시 자동 재시작 (지수 백오프: 5s → 10s → 20s → 40s → 최대 60s)
  - 재시작 이력은 telegram_watchdog.log에 기록
  - _kill_previous()에 /T 플래그 적용 → 좀비 자식 프로세스 방지
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
PID_FILE = BASE_DIR / "main_bots.pid"
LOG_FILE = BASE_DIR / "telegram_watchdog.log"

# ── 워치독 설정 ──────────────────────────────────────────────────────────────
CHECK_INTERVAL   = 10   # 프로세스 체크 주기 (초)
RESTART_DELAY    = 5    # 재시작 전 기본 대기 (초)
MAX_RESTART_WAIT = 60   # 재시작 최대 대기 (초, 지수 백오프 상한)
TG_RECONNECT_WAIT = 3   # Telegram 서버가 이전 연결 해제할 시간 (재시작 후 추가 대기)
# ────────────────────────────────────────────────────────────────────────────

BOT_REGISTRY: dict[str, tuple[str, Path]] = {
    "agent": ("Agent 봇", BASE_DIR / "telegram_agent.py"),
    "llm":   ("LLM 봇",   BASE_DIR / "bots" / "bot_llm.py"),
    "voice": ("Voice 봇", BASE_DIR / "bots" / "bot_voice.py"),
}

_stopping = False


# ── 로그 설정 ─────────────────────────────────────────────────────────────────
def _setup_log() -> logging.Logger:
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logger = logging.getLogger("telegram-watchdog")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter(fmt))
    logger.addHandler(ch)
    try:
        fh = RotatingFileHandler(
            str(LOG_FILE), maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(logging.Formatter(fmt))
        logger.addHandler(fh)
    except Exception:
        pass
    return logger


log = _setup_log()


# ── PID 관리 ──────────────────────────────────────────────────────────────────
def _kill_previous() -> None:
    """PID 파일에 기록된 이전 프로세스 + 하위 트리 전체를 강제 종료.
    /T 플래그로 좀비 자식 프로세스(duplicate polling) 완전 제거.
    """
    if not PID_FILE.exists():
        return
    try:
        pids = [int(p) for p in PID_FILE.read_text().split() if p.strip().isdigit()]
        for pid in pids:
            # /T : 하위 프로세스 트리 전체 종료
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
            )
        if pids:
            log.info(f"이전 인스턴스 종료: {pids}")
            time.sleep(5)   # Telegram 서버가 이전 세션 해제할 시간 확보
    except Exception:
        pass
    PID_FILE.unlink(missing_ok=True)


def _update_pid_file(procs: dict[str, subprocess.Popen | None]) -> None:
    """현재 워치독 PID + 살아있는 자식 PID를 파일에 기록."""
    live = [str(os.getpid())]
    for p in procs.values():
        if p and p.poll() is None:
            live.append(str(p.pid))
    PID_FILE.write_text(" ".join(live))


# ── 봇 선택 / 실행 ────────────────────────────────────────────────────────────
def _select_bots(args: list[str]) -> list[tuple[str, str, Path]]:
    """(key, label, script) 목록 반환."""
    if not args:
        return [(k, v[0], v[1]) for k, v in BOT_REGISTRY.items()]
    selected = []
    for key in args:
        key = key.lower()
        if key not in BOT_REGISTRY:
            print(f"알 수 없는 봇: '{key}'  (사용 가능: {', '.join(BOT_REGISTRY)})")
            continue
        selected.append((key, BOT_REGISTRY[key][0], BOT_REGISTRY[key][1]))
    return selected


def _spawn(label: str, script: Path) -> subprocess.Popen | None:
    """봇 프로세스를 새로 시작하고 Popen 객체를 반환."""
    if not script.exists():
        log.warning(f"[{label}] 스크립트 없음: {script}")
        return None
    try:
        p = subprocess.Popen(
            [sys.executable, str(script)],
            cwd=str(BASE_DIR),
        )
        log.info(f"[{label}] 시작 (PID {p.pid})")
        return p
    except Exception as exc:
        log.error(f"[{label}] 시작 실패: {exc}")
        return None


# ── 메인 ──────────────────────────────────────────────────────────────────────
def main() -> None:
    global _stopping

    _kill_previous()
    PID_FILE.write_text(str(os.getpid()))

    bots_cfg = _select_bots(sys.argv[1:])
    if not bots_cfg:
        print("실행할 봇이 없습니다.")
        PID_FILE.unlink(missing_ok=True)
        sys.exit(1)

    # { key: Popen | None }
    procs: dict[str, subprocess.Popen | None] = {}
    # { key: (label, script, restart_count) }
    meta: dict[str, tuple[str, Path, int]] = {}

    for key, label, script in bots_cfg:
        p = _spawn(label, script)
        procs[key] = p
        meta[key] = (label, script, 0)

    _update_pid_file(procs)
    log.info(
        f"✅ 워치독 시작 — {len(procs)}개 봇 모니터링 중 "
        f"(체크: {CHECK_INTERVAL}s, 재시작 대기: {RESTART_DELAY}s~{MAX_RESTART_WAIT}s)"
    )
    print(f"\n모든 텔레그램 봇 실행 중. Ctrl+C 로 전체 종료.\n")

    # ── 시그널 핸들러 ─────────────────────────────────────────────────────────
    def _shutdown(sig: int, frame: object) -> None:
        global _stopping
        _stopping = True
        log.info("종료 신호 수신 — 모든 봇 종료 중...")
        for key, p in procs.items():
            label = meta[key][0]
            if p and p.poll() is None:
                p.terminate()
                log.info(f"  [{label}] 종료 요청")
        for key, p in procs.items():
            if p and p.poll() is None:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        PID_FILE.unlink(missing_ok=True)
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown)

    # ── 워치독 루프 ───────────────────────────────────────────────────────────
    while not _stopping:
        time.sleep(CHECK_INTERVAL)
        if _stopping:
            break

        pid_changed = False

        for key in list(procs.keys()):
            if _stopping:
                break

            p = procs[key]
            label, script, restart_count = meta[key]

            # 살아있으면 스킵
            if p and p.poll() is None:
                continue

            # ── 프로세스 종료 감지 ──────────────────────────────────────────
            exit_code = p.returncode if p else None

            # 지수 백오프: 5s → 10s → 20s → 40s → 60s(상한)
            wait_sec = min(MAX_RESTART_WAIT, RESTART_DELAY * (2 ** min(restart_count, 4)))

            log.warning(
                f"[{label}] ⚠️ 프로세스 종료 감지 "
                f"(종료코드={exit_code}, 누적 재시작={restart_count}회) "
                f"— {wait_sec}초 후 재시작"
            )

            # 대기 (1초씩 나눠서 _stopping 체크)
            for _ in range(int(wait_sec)):
                if _stopping:
                    break
                time.sleep(1)

            if _stopping:
                break

            # Telegram 봇 재시작 전 추가 대기 (이전 세션 해제 보장)
            if TG_RECONNECT_WAIT > 0:
                time.sleep(TG_RECONNECT_WAIT)

            new_p = _spawn(label, script)
            procs[key] = new_p
            meta[key] = (label, script, restart_count + 1)
            pid_changed = True

            if new_p:
                log.info(
                    f"[{label}] ✅ 재시작 완료 (PID {new_p.pid}, "
                    f"총 {restart_count + 1}회 재시작)"
                )
            else:
                log.error(f"[{label}] ❌ 재시작 실패 — 다음 체크 주기에 재시도")

        if pid_changed:
            _update_pid_file(procs)
    # ─────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    main()
