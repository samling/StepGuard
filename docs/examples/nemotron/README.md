# Example System-1 deployment with Nemotron and vLLM

This example runs one replica of NVIDIA Nemotron 3.5 Decision 8B NVFP4 with vLLM. See the [System-1 setup](../../../README.md#enable-a-system-1-decision-server) for the general configuration.

## Start the server

```bash
docker run -d \
  --name nemotron-decision-8b \
  --restart unless-stopped \
  --gpus all \
  --shm-size=2g \
  --network host \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  vllm/vllm-openai:nemotron-3.5-decision-8b \
  nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --host 0.0.0.0 \
  --port 8815 \
  --max-model-len 32768 \
  --max-num-batched-tokens 32768 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.12
```

## Connect StepGuard

If StepGuard runs on the same host, use these settings in `config.yaml` for the command above.

```yaml
system_one:
  url: "http://127.0.0.1:8815"
  model: "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
```

## Observed GPU memory use

On a single NVIDIA Blackwell GPU, the mixed NVFP4/FP8/BF16 weights used about 6.7 GiB. Total GPU memory use settled at about 8.2 GiB with 0 GiB of KV cache. These measurements apply to this example configuration.
