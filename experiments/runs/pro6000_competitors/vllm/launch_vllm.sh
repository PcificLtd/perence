#!/usr/bin/env bash
export PATH="/usr/local/cuda/bin:/workspace/envs/vllm/bin:$PATH"
export MAX_JOBS=4
exec /workspace/envs/vllm/bin/vllm serve /workspace/models/Qwen4-35B-A3B-NVFP4 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --max-model-len 1048576 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --disable-flashinfer-autotune \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --host 127.0.0.1 \
  --port 18700
