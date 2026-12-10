#!/usr/bin/env bash
export PATH="/usr/local/cuda/bin:/workspace/envs/sglang/bin:$PATH"
export MAX_JOBS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /workspace/envs/sglang/bin/python -m sglang.launch_server \
  --model-path /workspace/models/Qwen4-35B-A3B-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --tp-size 1 \
  --ple-offload-embedding \
  --context-length 1048576 \
  --max-total-tokens 1048576 \
  --max-running-requests 64 \
  --enable-linear-replayssm-spec \
  --linear-attn-verify-backend triton \
  --mem-fraction-static 0.88 \
  --kv-cache-dtype fp8_e4m3 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --disable-flashinfer-autotune \
  --disable-prefill-cuda-graph \
  --cuda-graph-bs-decode 1 2 4 8 16 32 64 \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /workspace/models/DFlash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --host 127.0.0.1 \
  --port 18800
