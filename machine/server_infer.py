"""
학습된 LoRA를 PEFT로 직접 로드해서 추론
여러 질문을 한 번 로딩으로 답변 (검증용)
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",  default="google/gemma-4-31B-it")
    parser.add_argument("--lora",  default="/workspace/output/lora")
    parser.add_argument("--token", default="")
    parser.add_argument("--prompts_file", default="/workspace/prompts.txt",
                        help="줄 단위 질문 파일")
    args = parser.parse_args()

    tok_kwargs = {"token": args.token} if args.token else {}

    print(f"[추론] 토크나이저 로딩...")
    tokenizer = AutoTokenizer.from_pretrained(args.base, **tok_kwargs)

    print(f"[추론] 베이스 모델 로딩 (4-bit)...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        **tok_kwargs,
    )

    print(f"[추론] LoRA 어댑터 적용: {args.lora}")
    model = PeftModel.from_pretrained(model, args.lora)
    model.eval()

    # 여러 질문 읽기
    with open(args.prompts_file, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]

    print(f"\n[추론] 질문 {len(prompts)}개 처리 시작\n")
    print("=" * 70)

    for i, prompt in enumerate(prompts, 1):
        print(f"\n[Q{i}] {prompt}")
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=400,
                do_sample=False,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        print(f"[A{i}] {response.strip()}")
        print("-" * 70)


if __name__ == "__main__":
    main()
