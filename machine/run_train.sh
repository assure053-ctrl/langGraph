#!/bin/bash
set -e
echo "[Docker] 학습 패키지 설치 중..."
pip install -q --root-user-action=ignore peft trl accelerate bitsandbytes datasets transformers
echo "[Docker] 학습 시작..."
# 기존 output 디렉토리 삭제 (이전 LoRA 어댑터 잔존 방지)
rm -rf /workspace/output
python3 /workspace/server_train.py \
  --data    /workspace/train.jsonl \
  --model   google/gemma-4-31B-it \
  --output  /workspace/output \
  --epochs  5 \
  --hf_token "${HF_TOKEN}"  # 민감정보: 실제 토큰은 환경변수 HF_TOKEN 으로 설정
