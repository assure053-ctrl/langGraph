#!/bin/bash
# 학습된 LoRA를 GGUF로 변환만 수행 (재학습 없음)
set -e

LLAMACPP=/llamacpp
pip install -q --root-user-action=ignore -r $LLAMACPP/requirements.txt

mkdir -p /workspace/output/gguf

BASE=/root/.cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots/fcf2302760ae9c6e528a8dbba9dd636e56848237

echo "[변환] LoRA → GGUF 변환 시작..."
python3 $LLAMACPP/convert_lora_to_gguf.py /workspace/output/lora \
  --base $BASE \
  --outfile /workspace/output/gguf/lora.gguf

echo "[완료] /workspace/output/gguf/lora.gguf"
ls -la /workspace/output/gguf/
