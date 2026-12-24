# Qwen4 on one H100 SXM

This engine runs Qwen4-35B-A3B and DFlash2 (a small model that drafts several tokens for Qwen4 to check) on a single H100 SXM. It uses FP8 (eight-bit floating point) for large matrix products and for the attention cache (the keys and values stored for previously read tokens). The router (which selects experts), normalization and recurrent state (the running memory of earlier tokens) keep higher precision.

## Build and pack

Run these commands from the repository root on Linux. Set `CUDA_HOME` if CUDA (NVIDIA's development toolkit) is installed outside `/usr/local/cuda`. The build targets `sm_90a` (Hopper instructions) and checks the compiled code for register spills (temporary values moved out of fast processor storage).

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo build --release --locked -p perence-h100 --features hopper --bins
```

Use the original high-precision checkpoint (the model files before quantization) in `qwen/` and the matching draft in `dflash/`. The tested revisions were [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) and [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8). Allow about 79 GB of additional disk space for `qwen.h8`, which includes a roughly 41 GB word lookup table that stays on the host.

```sh
target/release/h100-pack qwen dflash qwen.h8
target/release/h100-pack --verify qwen.h8
target/release/h100-pack --audit qwen dflash qwen.h8
```

The packer converts the large matrices directly from the source files and stores one scale per output row. Verification checks the packed file's integrity. The audit compares it with both source directories and reports how much rounding changed the weights.

## Run and check

```sh
target/release/perence-h100 qwen.h8 qwen --port 18000
```

The server listens on the local machine at `http://127.0.0.1:18000/v1/chat/completions` and identifies the model as `Qwen4-35B-A3B-FP8`. It accepts up to 64 active requests by default, sharing a pool of 1,048,576 token positions. Use `--kv-dtype bf16` to store attention history with BF16 (16-bit floating point), `--draft 0` for a comparison without drafting, or `--timings` for detailed measurements.

While the server is writing replies, it reads a long incoming prompt in small chunks to keep those replies moving. `--active-chunk 64` limits each shared step to 64 prompt tokens (pieces of text). In the mixed million-token test that helped existing requests finish sooner but more than doubled the time to the first event for new arrivals. The default keeps room for those arrivals.

Send `Cache-Control: no-store` to bypass prompt reuse for a request. Saving reusable prefixes (the common opening tokens of related requests) across restarts is off by default. To enable it, set both `--resume-dir` and `--resume-key` to an owner-only directory and a separate owner-only file containing 32 random bytes. Stop with Ctrl+C or a normal termination signal to let the engine finish the encrypted save.

Stop the server before running the device tests so the tests have the card to themselves. The first command runs the CUDA checks and saves compiler logs, disassembly (the instructions that run on the card) and measurements in a new directory. The next two runs exercise both cache precisions using the same weight file.

```sh
python3 -B crates/perence-a100/scripts/check_cuda.py h100-checks --hopper --image qwen.h8
export H100_CHECKPOINT="$PWD"
cargo test --release --locked -p perence-h100 --features hopper --test batches -- --test-threads=1
PERENCE_TEST_CACHE=bf16 cargo test --release --locked -p perence-h100 --features hopper --test batches -- --test-threads=1
```

The shared server tests use the H100 when `H100_CHECKPOINT` is set. They cover direct and drafted answers, live streaming, image requests, prompt reuse, mixed traffic and disconnects during both prompt reading and generation. Run them one at a time on the same card.

```sh
cargo build --release --locked -p perence-h100 --features hopper --example h100-eval
PYTHONPATH=crates/perence-a100/tests python3 -B -m unittest -v test_live isolation_stress test_timing test_inference
```
