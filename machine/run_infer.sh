#!/bin/bash
set -e
pip install -q --root-user-action=ignore peft transformers accelerate bitsandbytes
python3 /workspace/server_infer.py \
  --base   google/gemma-4-31B-it \
  --lora   /workspace/output/lora \
  --token  "${HF_TOKEN}" \  # 민감정보: 실제 토큰은 환경변수 HF_TOKEN 으로 설정
  --prompts_file /workspace/prompts.txt
