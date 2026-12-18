# NemoChunk-Nano-PB6000

Native Rust and pure Blackwell `sm_120a` CUDA inference engine for **NemoChonk 5 Nano (`NemoChonk-Nano-5-NVFP4`)** on a single **96 GB NVIDIA RTX PRO 6000 Blackwell** GPU (built and tested on the Server Edition).

## Highlights

- **100% Pure `sm_120a` Blackwell Kernels** (zero register spills, zero NVCC warnings, zero Python on the LLM serving path):
  - `mma.sync.m16n8k16` W4A16 Blackwell Tensor Core GEMM with 4-way Split-K across dense and linear-attention projections
  - CUDA Graph capture for `C=1` decode and multi-token verification (`dense <= 2048` and `sparse > 2048` paths)
  - GPU-side MoE expert grouper and grouped W1/W2 kernels across 512 routed experts
  - FP32 Gated DeltaProduct (GDP) recurrent state (fused 32-layer verify kernel) plus dynamically scaled FP8 Lightning Indexer, GPU 3-pass radix Top-2048, and split-KV MQA up to `1,048,576` tokens
  - Direct exact FP8 LM head with FP32 accumulation and exact full-vocabulary FP32 parallel sampler across all `262,144` Tekken tokens (supporting `T=0.0` and Mistral's official `temperature=1.0, top_p=1.0, min_p=0.005`)
  - Lossless native 3-token Multi-Token Prediction (MTP) with true Leviathan stochastic rejection sampling at `T=1.0` and zero-recompute FP32 GDP rollback
  - True continuous batching (`B=1..64`), 128-token chunked prefill interleaving, and vision-aware tenant-scoped prefix caching with persistent MTP KV snapshots
- **Multimodal Pixtral 30L Vision Encoder** natively spliced into batched Tensor Core prefill (`image_url` data URIs and HTTPS URLs) with a 32-image LRU embedding cache
- **OpenAI-Compatible HTTP and Native WebSockets:**
  - `POST /v1/responses` and `GET /v1/responses` (HTTP SSE and RFC 6455 WebSocket, `previous_response_id`, tool calling, reasoning replay, vision inputs)
  - `POST /v1/chat/completions` (SSE streaming and non-streaming, `reasoning_effort` `none`/`low`/`high`/`max`, tool calls, `response_format`, `stop`, `temperature`/`top_p`/`min_p`)
  - `POST /v1/completions`, `GET /v1/models`, `GET /health`, `GET /metrics`, `DELETE /v1/cache/run/{id}`
  - `GET /v1/realtime` and `GET /v1/ws` (RFC 6455 OpenAI Realtime WebSocket with incremental typing and mid-stream `response.cancel`)

## One-Command Quickstart (RTX PRO 6000)

Downloads `PCIFIC/NemoChonk-Nano-5-NVFP4` from Hugging Face, compiles `--release --features cuda`, and launches the server on port `8000`:

```bash
./crates/NemoChunk-Nano-PB6000/scripts/quickstart-pro6000.sh
```

Or build and run manually:

```bash
cd crates/NemoChunk-Nano-PB6000
cargo build --release --features cuda
./target/release/nemochunk-nano-pb6000 \
  --host 0.0.0.0 --port 8000 \
  --ncbin /path/to/nemochonk_nano_95b_nvfp4.ncbin \
  --tekken /path/to/tekken.json \
  --context 1m --slots 64
```
