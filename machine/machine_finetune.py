"""
Fine-tuning 파이프라인 (Windows에서 실행)
  1. 엑셀/텍스트 → JSONL 학습 데이터 변환
  2. 서버로 데이터 + 학습 스크립트 업로드 (SCP)
  3. 서버에서 LoRA 학습 실행 (SSH)
  4. 학습 완료 후 Ollama에 자동 등록
"""

import sys
import os
import json
import argparse
import subprocess
import pandas as pd

from machine_data_loader import detect_encoding, SUPPORTED_EXT
from machine_config import SERVER_HOST, SSH_USER, FINETUNE_HF_MODEL, MODEL_NAME

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SERVER_WORKDIR = "/tmp/finetune"
HF_MODEL       = FINETUNE_HF_MODEL
SEP = "-" * 66


def print_usage():
    lines = [
        "",
        "=" * 66,
        "  Fine-tuning 파이프라인",
        f"  서버: {SERVER_HOST}  |  HF 모델: {HF_MODEL}",
        "=" * 66,
        "",
        "  python machine_finetune.py --data <파일or폴더> [옵션]",
        "",
        "  --data        학습할 파일 또는 폴더 (필수)",
        "  --epochs      학습 반복 횟수 (기본: 3)",
        "  --sudo_pass   서버 sudo 비밀번호",
        "  --hf_token    HuggingFace 토큰 (Gemma 접근 필요 시)",
        "  --model       HuggingFace 모델 ID (기본: google/gemma-2-9b-it)",
        "",
        "  [예시]",
        "  python machine_finetune.py --data 회사자료.xlsx --sudo_pass 비밀번호",
        "  python machine_finetune.py --data . --epochs 5 --sudo_pass 비밀번호",
        "  python machine_finetune.py --data . --hf_token hf_xxxxx --sudo_pass 비밀번호",
        "",
        "=" * 66,
        "",
    ]
    print("\n".join(lines))


# ── 1. 데이터 → JSONL 변환 ──────────────────────────────────────────────────────
def file_to_chunks(path: str) -> list[str]:
    """파일을 텍스트 청크 리스트로 변환."""
    ext = os.path.splitext(path)[1].lower()
    chunks = []

    if ext in [".xlsx", ".xls", ".xlsm"]:
        df = pd.read_excel(path)
        # 전체 시트를 텍스트로
        header = "  ".join(str(c) for c in df.columns)
        chunks.append(f"[파일: {os.path.basename(path)}]\n{header}")
        for _, row in df.iterrows():
            line = "  ".join(str(v) for v in row.values)
            chunks.append(line)
    else:
        enc = detect_encoding(path)
        with open(path, "r", encoding=enc, errors="replace") as f:
            text = f.read()
        # 500자 단위로 청크 분리
        size = 500
        for i in range(0, len(text), size):
            chunk = text[i:i + size].strip()
            if chunk:
                chunks.append(chunk)

    return chunks


def make_jsonl(data_path: str, out_path: str) -> int:
    """데이터를 학습용 JSONL로 변환 (instruction 포맷)."""
    if os.path.isfile(data_path):
        files = [data_path]
    elif os.path.isdir(data_path):
        files = [os.path.join(data_path, f) for f in sorted(os.listdir(data_path))
                 if os.path.splitext(f)[1].lower() in SUPPORTED_EXT]
    else:
        raise FileNotFoundError(f"경로를 찾을 수 없습니다: {data_path}")

    records = []
    for fpath in files:
        chunks = file_to_chunks(fpath)
        fname  = os.path.basename(fpath)
        # 청크 쌍으로 문맥 학습 (앞 청크 → 뒤 청크 예측)
        for i in range(len(chunks) - 1):
            rec = {
                "text": (
                    f"<start_of_turn>user\n"
                    f"다음 내용에 이어지는 내용을 완성해줘:\n{chunks[i]}\n"
                    f"<end_of_turn>\n"
                    f"<start_of_turn>model\n"
                    f"{chunks[i+1]}\n"
                    f"<end_of_turn>"
                )
            }
            records.append(rec)
        # 파일 전체 요약 학습
        full_text = "\n".join(chunks[:20])  # 앞 20청크
        records.append({
            "text": (
                f"<start_of_turn>user\n"
                f"{fname} 파일의 내용을 요약해줘.\n"
                f"<end_of_turn>\n"
                f"<start_of_turn>model\n"
                f"{full_text}\n"
                f"<end_of_turn>"
            )
        })

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return len(records)


# ── 2. 서버로 파일 업로드 ────────────────────────────────────────────────────────
SUDO_PASS = ""   # main()에서 채워짐


def ssh(cmd: str, capture=False, use_sudo=False):
    if use_sudo and SUDO_PASS:
        cmd = f"echo '{SUDO_PASS}' | sudo -S {cmd}"
    elif use_sudo:
        cmd = f"sudo {cmd}"
    full = f'ssh {SSH_USER}@{SERVER_HOST} "{cmd}"'
    if capture:
        return subprocess.check_output(full, shell=True, text=True).strip()
    subprocess.run(full, shell=True, check=True)


def scp(local: str, remote: str):
    subprocess.run(
        f"scp {local} {SSH_USER}@{SERVER_HOST}:{remote}",
        shell=True, check=True
    )


def upload(jsonl_path: str):
    print(f"  서버 디렉토리 생성: {SERVER_WORKDIR}")
    ssh(f"mkdir -p {SERVER_WORKDIR}")           # /tmp 는 sudo 불필요
    print(f"  학습 데이터 업로드: {jsonl_path}")
    scp(jsonl_path, f"{SERVER_WORKDIR}/train.jsonl")
    print("  학습 스크립트 업로드: server_train.py")
    script = os.path.join(os.path.dirname(__file__), "server_train.py")
    scp(script, f"{SERVER_WORKDIR}/server_train.py")


# ── 3. 서버에서 학습 실행 ────────────────────────────────────────────────────────
# 서버에 이미 있는 vllm 이미지 사용 (aarch64 + CUDA 지원 확인됨)
DOCKER_IMAGE = "vllm/vllm-openai:latest"


def run_ssh_live(cmd: str):
    proc = subprocess.Popen(
        f'ssh {SSH_USER}@{SERVER_HOST} "{cmd}"',
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    return proc.returncode


def run_ssh_capture(cmd: str) -> str:
    result = subprocess.run(
        f'ssh {SSH_USER}@{SERVER_HOST} "{cmd}"',
        shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout.strip()


def show_log():
    """실행 중인 학습 컨테이너 로그를 실시간으로 출력합니다."""
    # 학습 컨테이너 찾기 (run_train.sh 실행 중인 컨테이너)
    cid = run_ssh_capture(
        "docker ps --filter 'ancestor=vllm/vllm-openai:latest' "
        "--format '{{.ID}} {{.Status}}' 2>/dev/null | head -1"
    )
    if not cid:
        # 종료된 경우 train.log 확인
        print("실행 중인 학습 컨테이너 없음. train.log 확인 중...")
        run_ssh_live(f"cat {SERVER_WORKDIR}/train.log 2>/dev/null || echo '로그 없음'")
        return

    container_id = cid.split()[0]
    print(f"학습 컨테이너: {container_id}  ({' '.join(cid.split()[1:])})")
    print(f"로그 출력 중... (중단: Ctrl+C)\n{'-'*66}")
    run_ssh_live(f"docker logs -f {container_id} 2>&1")


def write_run_script(epochs: int, hf_token: str, model: str) -> str:
    """따옴표 충돌 없이 서버에서 실행할 쉘 스크립트를 로컬에 생성합니다."""
    script_path = os.path.join(os.path.dirname(__file__), "run_train.sh")
    content = f"""#!/bin/bash
set -e
echo "[Docker] 학습 패키지 설치 중..."
pip install -q --root-user-action=ignore peft trl accelerate bitsandbytes datasets transformers
echo "[Docker] 학습 시작..."
python3 /workspace/server_train.py \\
  --data    /workspace/train.jsonl \\
  --model   {model} \\
  --output  /workspace/output \\
  --epochs  {epochs} \\
  --hf_token {hf_token}
"""
    with open(script_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    return script_path


def run_training(epochs: int, hf_token: str, model: str):
    print(f"\n[3/3] 서버에서 Docker로 학습 실행...")
    print(f"  이미지: {DOCKER_IMAGE}")
    print(SEP)

    # 로컬에 run_train.sh 생성 후 서버로 업로드
    script_local = write_run_script(epochs, hf_token, model)
    scp(script_local, f"{SERVER_WORKDIR}/run_train.sh")
    ssh(f"chmod +x {SERVER_WORKDIR}/run_train.sh")

    log_file = f"{SERVER_WORKDIR}/train.log"

    # HF 모델 캐시 디렉토리 (컨테이너 재시작 시 재다운로드 방지)
    HF_CACHE = "/tmp/hf_cache"
    ssh(f"mkdir -p {HF_CACHE}")

    # nohup으로 백그라운드 실행 (SSH 끊겨도 학습 계속)
    docker_cmd = (
        f"nohup docker run --rm --gpus all "
        f"--entrypoint bash "
        f"-v {SERVER_WORKDIR}:/workspace "
        f"-v {HF_CACHE}:/root/.cache/huggingface "
        f"{DOCKER_IMAGE} "
        f"/workspace/run_train.sh "
        f"> {log_file} 2>&1 &"
        f"echo $!"
    )

    pid = run_ssh_capture(docker_cmd)
    print(f"  학습 프로세스 시작 (PID: {pid})")
    print(f"  로그 파일: {log_file}")
    print()
    print("  진행 상황 확인 방법:")
    print(f"    python machine_finetune.py --log")
    print(f"    또는 SSH: tail -f {log_file}")


# ── 메인 ────────────────────────────────────────────────────────────────────────
def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) == 1:
        print_usage()
        sys.exit(0)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data",       default=None)
    parser.add_argument("--epochs",     type=int, default=3)
    parser.add_argument("--sudo_pass",  default="")
    parser.add_argument("--hf_token",   default="")
    parser.add_argument("--model",      default=HF_MODEL)
    parser.add_argument("--log",        action="store_true", help="학습 로그 실시간 확인")
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args()

    if args.help:
        print_usage()
        sys.exit(0)

    # 로그 확인 모드
    if args.log:
        show_log()
        sys.exit(0)

    if args.data is None:
        print_usage()
        sys.exit(0)

    # sudo 비밀번호 전역 설정
    global SUDO_PASS
    SUDO_PASS = args.sudo_pass

    # ── 1. JSONL 변환 ──────────────────────────────────────────────────────────
    # 이미 messages 포맷 JSONL 파일이면 변환 건너뛰고 그대로 사용
    if os.path.isfile(args.data) and args.data.lower().endswith(".jsonl"):
        jsonl_path = os.path.abspath(args.data)
        with open(jsonl_path, "r", encoding="utf-8") as f:
            count = sum(1 for _ in f)
        print(f"[1/3] 기존 JSONL 사용: {jsonl_path}")
        print(f"  학습 샘플 {count:,}건")
    else:
        print(f"[1/3] 학습 데이터 변환 중: {args.data}")
        jsonl_path = os.path.join(os.path.dirname(os.path.abspath(args.data))
                                  if os.path.isfile(args.data)
                                  else os.path.abspath(args.data),
                                  "train.jsonl")
        count = make_jsonl(args.data, jsonl_path)
        print(f"  학습 샘플 {count:,}건 → {jsonl_path}")

    # ── 2. 서버 업로드 ─────────────────────────────────────────────────────────
    print(f"\n[2/3] 서버({SERVER_HOST})로 업로드 중...")
    upload(jsonl_path)
    print("  업로드 완료")

    # ── 3. 학습 실행 ───────────────────────────────────────────────────────────
    print(f"\n[3/3] 서버에서 학습 실행")
    print(f"  모델: {args.model}  |  에포크: {args.epochs}")
    print(f"  학습 완료 후 Ollama에 'company-gemma' 로 자동 등록됩니다.")
    run_training(args.epochs, args.hf_token, args.model)

    print(SEP)
    print("Fine-tuning 완료!")
    print(f"서버에서 테스트:")
    print(f"  ollama run company-gemma")
    print(f"")
    print(f"machine_config.py 현재 설정:")
    print(f"  MODEL_NAME      = \"{MODEL_NAME}\"   ← LangGraph 추론 모델")
    print(f"  FINETUNE_HF_MODEL = \"{HF_MODEL}\"  ← 학습에 사용된 모델")
    print(f"")
    print(f"학습된 모델을 LangGraph에서 바로 사용하려면 machine_config.py 에서:")
    print(f"  MODEL_NAME = \"company-gemma\"  으로 변경")


if __name__ == "__main__":
    main()
