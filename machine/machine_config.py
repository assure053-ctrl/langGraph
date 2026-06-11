SERVER_HOST     = "192.168.0.201"
OLLAMA_PORT     = 11435                  # ollama-gpu 컨테이너 (gemma4 있는 곳)
OLLAMA_BASE_URL = f"http://{SERVER_HOST}:{OLLAMA_PORT}"
MODEL_NAME      = "gemma4:31b"
MAX_DOC_CHARS   = 60000
SSH_USER        = "cngone1"

# Fine-tuning 에 사용할 HuggingFace 모델
# Gemma 계열은 HF 토큰 필요 → 아래 중 선택
# 토큰 없이 사용 가능:
#   "Qwen/Qwen2.5-7B-Instruct"    7B  (빠름)
#   "Qwen/Qwen2.5-32B-Instruct"   32B (균형)
#   "Qwen/Qwen2.5-72B-Instruct"   72B (121GB VRAM으로 가능)
# 토큰 필요:
#   "google/gemma-2-9b-it"        9B
#   "google/gemma-3-27b-it"       27B
FINETUNE_HF_MODEL = "google/gemma-4-31B-it"   # Ollama gemma4:31b 와 동일 모델
