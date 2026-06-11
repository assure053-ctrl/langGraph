"""
3개 텔레그램 봇 동시 실행 런처

봇 구성:
  1. Agent 봇    (telegram_agent.py)  — 빠른 모델 + 전체 도구
  2. LLM 봇      (bots/bot_llm.py)   — 추론 특화 모델 (gemma4:31b) + 순수 대화
  3. Voice 봇    (bots/bot_voice.py) — 음성 수신 + Whisper 변환 + 기록 알람

실행:
  python main_bots.py           # 3개 전체 실행
  python main_bots.py agent     # Agent 봇만
  python main_bots.py llm       # LLM 봇만
  python main_bots.py voice     # Voice 봇만
  python main_bots.py agent llm # 복수 선택
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

# Windows cp949 출력 깨짐 방지
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
PID_FILE = BASE_DIR / "main_bots.pid"

BOT_REGISTRY: dict[str, tuple[str, Path]] = {
    "agent": ("Agent 봇", BASE_DIR / "telegram_agent.py"),
    "llm":   ("LLM 봇",   BASE_DIR / "bots" / "bot_llm.py"),
    "voice": ("Voice 봇", BASE_DIR / "bots" / "bot_voice.py"),
}


def _kill_previous() -> None:
    """PID 파일에 저장된 모든 이전 프로세스(부모+자식)를 종료한다."""
    if not PID_FILE.exists():
        return
    try:
        pids = [int(p) for p in PID_FILE.read_text().split() if p.strip().isdigit()]
        for pid in pids:
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        if pids:
            print(f"이전 인스턴스 종료: {pids}")
            import time; time.sleep(5)  # Telegram 서버가 이전 연결 해제할 시간 확보
    except Exception:
        pass
    PID_FILE.unlink(missing_ok=True)


def _select_bots(args: list[str]) -> list[tuple[str, Path]]:
    if not args:
        return list(BOT_REGISTRY.values())
    selected = []
    for key in args:
        key = key.lower()
        if key not in BOT_REGISTRY:
            print(f"알 수 없는 봇: '{key}'  (사용 가능: {', '.join(BOT_REGISTRY)})")
            continue
        selected.append(BOT_REGISTRY[key])
    return selected


def main() -> None:
    _kill_previous()

    # 현재 메인 PID 기록 (자식 PID는 Popen 후 추가)
    PID_FILE.write_text(str(os.getpid()))

    bots = _select_bots(sys.argv[1:])
    if not bots:
        print("실행할 봇이 없습니다.")
        PID_FILE.unlink(missing_ok=True)
        sys.exit(1)

    # subprocess.Popen 으로 직접 실행 (multiprocessing 래퍼 없음)
    procs: list[tuple[str, subprocess.Popen]] = []
    for name, script in bots:
        if not script.exists():
            print(f"스크립트 없음: {script} — 건너뜀")
            continue
        p = subprocess.Popen(
            [sys.executable, str(script)],
            cwd=str(BASE_DIR),
        )
        procs.append((name, p))
        # 자식 PID를 PID 파일에 추가 기록
        with open(PID_FILE, "a") as f:
            f.write(f" {p.pid}")
        print(f"[{name}] 시작 (PID {p.pid})")

    if not procs:
        PID_FILE.unlink(missing_ok=True)
        sys.exit(1)

    print("\n모든 봇 실행 중. Ctrl+C 로 전체 종료.\n")

    def _shutdown(sig: int, frame: object) -> None:
        print("\n종료 중...")
        for name, p in procs:
            p.terminate()
            print(f"  [{name}] 종료 요청")
        for _, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        PID_FILE.unlink(missing_ok=True)
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown)

    try:
        # 자식 프로세스가 모두 끝날 때까지 대기
        for name, p in procs:
            p.wait()
            print(f"[{name}] 종료됨")
    except KeyboardInterrupt:
        _shutdown(0, None)
    finally:
        PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
