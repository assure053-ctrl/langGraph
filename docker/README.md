# vllm-gpu Docker 구성

GB10 (120GB unified memory) 서버에서 vLLM 3개 인스턴스 + LiteLLM Proxy를 한 번에 실행.

## 사전 준비

1. 모델 다운로드 (사용자 홈 디렉토리 기준):
   ```bash
   mkdir -p ~/models
   hf download Qwen/Qwen3-8B-AWQ            --local-dir ~/models/qwen3-8b-awq
   hf download Qwen/Qwen3-32B-AWQ           --local-dir ~/models/qwen3-32b-awq
   hf download Qwen/Qwen2.5-VL-32B-Instruct-AWQ --local-dir ~/models/qwen2.5-vl-32b-awq
   ```

2. NVIDIA Container Toolkit 설치 (이미 ollama-gpu 컨테이너 쓰셨다면 설치되어 있음):
   ```bash
   nvidia-smi              # 호스트에서 확인
   docker run --rm --gpus all ubuntu nvidia-smi   # 컨테이너에서 확인
   ```

3. 기존 ollama-gpu 컨테이너 중지 (메모리 충돌 방지):
   ```bash
   docker ps | grep ollama
   docker stop <ollama_container>
   ```

## 실행

이 docker 폴더를 서버에 복사한 뒤:

```bash
cd ~/docker            # 이 파일들이 있는 디렉토리
docker compose up -d
```

## 모니터링

```bash
# 전체 상태
docker compose ps

# 모델 로딩 진행상황 (큰 모델은 첫 로드 30~60초)
docker compose logs -f vllm-agent

# 모든 서비스 healthy 인지
docker compose ps | grep healthy
```

## 동작 확인

```bash
# 각 vLLM 서버 응답
curl http://localhost:8001/v1/models   # fast
curl http://localhost:8002/v1/models   # agent
curl http://localhost:8003/v1/models   # vision

# LiteLLM Proxy를 통한 라우팅
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "agent",
    "messages": [{"role":"user","content":"안녕"}],
    "max_tokens": 50
  }'
```

## LangGraph 측 .env 변경

PC쪽 `.env`:
```env
LLM_BASE_URL=http://192.168.0.201:4000/v1
MODEL_NAME=agent
```

봇 재시작:
```bash
python telegram_agent.py
```

## 트러블슈팅

### `vllm/vllm-openai:latest` 이미지가 ARM64 안 됨

GB10은 ARM64이라 일부 vLLM 이미지가 호환 안 될 수 있음. 그럴 때:

```yaml
# docker-compose.yml 에서 image 라인 교체
image: nvcr.io/nvidia/vllm:25.04-py3
# 또는 ARM64 빌드된 다른 태그
```

### GPU 메모리 부족

`gpu-memory-utilization` 값을 줄이세요. 현재 설정 합계: 0.15 + 0.35 + 0.40 = 0.90 (90%).

### Tool calling 안 됨

vLLM 명령에 `--enable-auto-tool-choice --tool-call-parser hermes` 가 있는지 확인.
Qwen3 모델은 hermes 파서가 맞고, 다른 모델은 다를 수 있음.

### LiteLLM 폴백 동작 확인

```bash
# agent 강제 중단
docker stop vllm-agent

# 그래도 응답 와야 함 (fast로 폴백)
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"agent","messages":[{"role":"user","content":"test"}]}'

# 복구
docker start vllm-agent
```

## 종료

```bash
docker compose down
```
