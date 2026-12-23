# Qwen4 on one A100

This target serves Qwen4-35B-A3B and its DFlash2 draft model on a single A100 SXM4 80 GB. A draft is a guess at several next tokens (pieces of text). The main model checks the guesses before sending any to the client. The server binds to this machine only by default.

## Build and pack

Run from the workspace root on Linux with Rust, a C++17 compiler, NVIDIA's driver and CUDA (NVIDIA's GPU toolkit) 12.8. Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`. The build generates native `sm_80` instructions for Ampere and checks both the compiler report and the actual machine code for spills (values moved out of registers into local memory).

```sh
export RUSTFLAGS='-C target-cpu=native'
cargo build --release --locked -p perence-a100 --features ampere --bins
target/release/a100-pack /workspace/qwen /workspace/dflash /workspace/qwen.a8
target/release/a100-pack --verify /workspace/qwen.a8
target/release/a100-pack --audit /workspace/qwen /workspace/dflash /workspace/qwen.a8
target/release/perence-a100 /workspace/qwen.a8 /workspace/qwen
```

Use the original Qwen/Qwen4-35B-A3B checkpoint (saved model weights) at `c93e56b88723044caa5fb44d752795e41f7a0cc8` and RadixArk/Qwen4-35B-A3B-Dflash2 at `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`. Packing needs a fresh output path and about 79 GB of free space in addition to the source files. Verification checks the packed image, and the audit reads the source tensors again to measure conversion error. Keep model files outside the source tree.

The engine rounds each selected weight row and each input vector to signed INT8 (eight-bit integers) using its own scale. Products sum in INT32 (32-bit integers). The router, sensitive mixing operations and attention history use BF16 (16-bit floating point), and recurrent updates keep higher precision. No four-bit model is needed. About 37.76 GB of frequently used weights move to the card. A 40.96 GB table of word fragments stays on the host, so a cold disk or too little host memory can slow requests considerably.

## Serving

```sh
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Cache-Control: no-store' \
  -d '{"model":"Qwen4-35B-A3B-INT8","messages":[{"role":"user","content":"Why does ice float in water?"}],"temperature":0,"max_completion_tokens":1024,"reasoning_effort":"low","stream":true}'
```

Use an authenticated gateway before accepting external traffic. The engine uses caller and run information to scope reusable work. It does not authenticate those values. Send `Cache-Control: no-store` for private requests and avoid assigning unrelated users the same anonymous scope. Disconnecting stops further work at cancellation checks. An operation already submitted to the card may finish first.

The default `--capacity 1048576` is the shared token budget for all active and retained conversations. `--slots 64` limits concurrent requests and `--prefixes 12` limits saved prompts. Memory grows with usage, so startup allocation is only a lower bound. `--chunk 8192` limits prompt work per pass. During live generation the engine fits smaller prompt fragments beside ongoing replies. `--active-chunk` sets a fixed limit for that work.

`--draft 0` turns off speculation. A positive value up to seven fixes the maximum number of guesses. Without a flag, the engine checks three or seven guesses according to recent acceptance for greedy generation (always choosing the highest score) and allows seven for random sampling. Fewer fit near a request boundary. `--shortlist 0` disables the draft vocabulary filter. `--no-graphs` disables reuse of recorded GPU operations. Use `--timings` for per-pass measurements. Keep that setting fixed when comparing speeds.

## Check the result

Run these commands from the workspace root, with the packed image at `/workspace/qwen.a8`. Stop other GPU jobs first. The native tests (checks that execute on the card) use fresh paths for their output.

```sh
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
export A100_CHECKPOINT=/workspace
export A100_RGB_REFERENCE="$(mktemp -d)/pixels"
cargo test --release --locked -p perence-a100 --features ampere --lib -- --test-threads=1
cargo test --release --locked -p perence-a100 --features ampere --test resize generate_vision_reference
python3 -B crates/perence-a100/scripts/check_cuda.py /tmp/ampere-results --image /workspace/qwen.a8 --rgb "$A100_RGB_REFERENCE"
python3 -B crates/perence-a100/tests/test_inference.py
python3 -B crates/perence-a100/tests/test_live.py
python3 -B crates/perence-a100/tests/isolation_stress.py
python3 -B crates/perence-a100/tests/test_timing.py
```

`scripts/record.py OUT -- COMMAND ...` records card power, clocks, temperature, driver and host activity alongside a command. Each invocation needs its own output directory. Run the unmodified sector workloads as a historical reproduction only. Several reuse stock sentences. Compare them separately from PCIFIC Bench, Scenario Bench and the diverse requests below.

Use the Python `tiktoken` package and the original tokenizer (the file that maps text to token IDs). The large document comes from source files and depends on their exact contents. Run the example from the A100 revision. The benchmark reads source files as input. Restore the earlier grammar file only in the temporary folder to reproduce the measured prompts.

```sh
suite=$(mktemp -d)
git archive HEAD 'crates/qwen4-*' crates/perence-a100/scripts/natural.py | tar -xf - -C "$suite"
grammar=crates/qwen4-server/src/json_grammar.rs
git show 5049886c82cdb32a1e3884f014a854ad532eae21:"$grammar" > "$suite/$grammar"
script="$suite/crates/perence-a100/scripts/natural.py"
python3 -B "$script" --port 8000 --tokenizer /workspace/qwen --groups spec --budget 8192 --out "$suite/direct.jsonl"
python3 -B "$script" --port 8000 --tokenizer /workspace/qwen --budget 8192 --reference "$suite/direct.jsonl" --out "$suite/natural.jsonl"
```

Start a fresh server with `--draft 0` before the first measurement and restart with default settings before the second. The first run records normal generation. The second compares verified drafts against it, measures mixed traffic, and asks for hidden codes in documents up to 1,000,053 tokens long. A run that reaches its reply limit counts as incomplete.
