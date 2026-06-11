"""
서버에서 실행되는 LoRA 학습 스크립트
NVIDIA NGC PyTorch 컨테이너 안에서 실행됨 (aarch64 호환)
"""

import argparse
import os
import sys


def check_gpu():
    import torch
    print(f"[GPU] torch: {torch.__version__}")
    print(f"[GPU] CUDA 사용 가능: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("[오류] CUDA를 사용할 수 없습니다.")
        sys.exit(1)
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        mem  = torch.cuda.get_device_properties(i).total_memory // (1024**3)
        print(f"[GPU] {i}: {name}  |  VRAM: {mem}GB")


def install_deps():
    import subprocess
    pkgs = ["peft", "trl", "accelerate", "bitsandbytes", "datasets", "transformers"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)


def train(data_path, model_name, output_dir, epochs, hf_token):
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer, SFTConfig
    import torch

    print(f"\n[학습] 토크나이저 로딩: {model_name}")
    tok_kwargs = {"token": hf_token} if hf_token else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # device_map 없이 4-bit 로드 → bitsandbytes가 직접 VRAM에 올림 (CPU RAM 부족 문제 회피)
    print(f"[학습] 모델 로딩 (4-bit NF4)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        **tok_kwargs,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # SFT 가이드: 지식 암기를 위해 모든 핵심 모듈에 LoRA 적용
    # "all-linear" = PEFT가 자동으로 q,k,v,o,gate,up,down 다 잡음 (Gemma4 호환)
    lora_config = LoraConfig(
        r=32,                          # rank 증가 (16 → 32) 지식 흡수율 향상
        lora_alpha=64,                 # alpha 비례 증가
        target_modules="all-linear",
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=data_path, split="train")
    print(f"[학습] 학습 데이터: {len(dataset)}건")

    # SFT 가이드: 지식 암기 → epochs 5, learning rate 안정적, batch 작게
    # messages 포맷 자동 인식 (dataset_text_field 제거)
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,            # 2e-4 → 1e-4 (기존 지식 보존 + 새 지식 습득 균형)
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        report_to="none",
        max_length=1024,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("[학습] 학습 시작...")
    trainer.train()

    lora_out = os.path.join(output_dir, "lora")
    model.save_pretrained(lora_out)
    tokenizer.save_pretrained(lora_out)
    print(f"[완료] LoRA 가중치 저장: {lora_out}")

    # GGUF 변환 후 Ollama 등록
    convert_and_register(lora_out, model_name, output_dir, tokenizer, tok_kwargs)


def convert_and_register(lora_out, base_model, output_dir, tokenizer, tok_kwargs):
    """베이스 모델 병합 없이 LoRA 어댑터만 GGUF로 변환해 Ollama에 ADAPTER 로 붙임 (메모리 절약)."""
    import subprocess
    print("\n[변환] LoRA 어댑터 → GGUF 변환 (병합 없이)")
    gguf_out = os.path.join(output_dir, "gguf")
    os.makedirs(gguf_out, exist_ok=True)

    # llama.cpp 설치
    llamacpp = "/tmp/llama.cpp"
    if not os.path.exists(llamacpp):
        print("[변환] llama.cpp 설치 중...")
        subprocess.run(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp {llamacpp}", shell=True, check=True)
        subprocess.run(f"pip install -q -r {llamacpp}/requirements.txt", shell=True, check=True)

    lora_gguf = os.path.join(gguf_out, "lora.gguf")
    subprocess.run(
        f"python3 {llamacpp}/convert_lora_to_gguf.py {lora_out} "
        f"--base {base_model} --outfile {lora_gguf}",
        shell=True, check=True
    )
    print(f"[변환] LoRA GGUF 생성: {lora_gguf}")

    # Ollama 등록: 기존 gemma4:31b 위에 LoRA 어댑터만 붙임
    modelfile_path = os.path.join(output_dir, "Modelfile")
    with open(modelfile_path, "w") as f:
        f.write("FROM gemma4:31b\n")
        f.write(f"ADAPTER {lora_gguf}\n")
        f.write('SYSTEM "당신은 회사 데이터를 학습한 AI 어시스턴트입니다."\n')
    subprocess.run(["ollama", "create", "company-gemma", "-f", modelfile_path], check=True)
    print("[완료] Ollama 모델 등록: company-gemma")
    print("[완료] 테스트: ollama run company-gemma")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      required=True)
    parser.add_argument("--model",     default="google/gemma-2-9b-it")
    parser.add_argument("--output",    default="/tmp/finetune_output")
    parser.add_argument("--epochs",    type=int, default=3)
    parser.add_argument("--hf_token",  default="")
    args = parser.parse_args()

    print("[준비] 의존성 설치 중...")
    install_deps()

    check_gpu()

    os.makedirs(args.output, exist_ok=True)
    train(args.data, args.model, args.output, args.epochs, args.hf_token)
