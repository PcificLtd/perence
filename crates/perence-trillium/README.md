# Gemma 4 on one Trillium chip

This server runs Google's dense Gemma 4 31B instruction model on a single v6e TPU (Google's tensor processor). Its Pallas kernels (small programs for the chip) handle matrix multiplication, attention and updates to conversation history. The server checks for exactly one v6e before loading the model.

## Run it

Use a `v6e-1` worker with the `ct6e-standard-1t` machine type and a single chip arranged as `1x1`. Run these commands from `crates/perence-trillium` with Python 3.12, a C compiler and OpenMP (CPU parallelism) installed. The tested machine has enough host memory to keep the packed files in `/dev/shm` (a memory backed directory). The original weights need about 63 GB of disk and the packed directory needs another 34 GB of storage.

```sh
python3.12 -m venv "$HOME/slim"
. "$HOME/slim/bin/activate"
python -m pip install -r requirements.txt
cc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC -std=c11 -o trillium/ranking.so ranking.c
export W="$HOME/original" A="$HOME/assistant" P=/dev/shm/gemma-fp8
hf download google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --include '*.json' '*.safetensors' '*.jinja' --local-dir "$W"
hf download google/gemma-4-31B-it-assistant --revision 627c5ec1458b9086b841a91e0512fd31fd2fbbf1 --include '*.json' '*.safetensors' --local-dir "$A"
python -m trillium.weights "$W" "$P" --workers 16 --with-head
```

The packer needs a new output directory. It checks the architecture and every source matrix before publishing `manifest.json`. The manifest contains SHA-256 digests (checksums of the exact file bytes). Keep the original directory for the tokenizer (the text to token converter), chat template and image weights.

```sh
export LIBTPU_INIT_ARGS=--xla_tpu_scoped_vmem_limit_kib=98304
export JAX_COMPILATION_CACHE_DIR="$HOME/jax-cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=10
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -u -m trillium.server "$W" "$P" --compact --local 3072 --full 8192 \
    --context 262144 --assistant "$A" --draft 6 --chunk 128 --prefill 1024 \
    --preload --workers 9
```

`--preload` builds prompt, generation, attention and prediction programs before opening the port. Use `--compile-only` in its place to populate the private compilation directory and exit. Omitting both flags makes the port available earlier and leaves compilation on the first request for each new shape (combination of array sizes). Keep the cache writable only by the service owner. Run one server or device test at a time.

```sh
curl -sS http://127.0.0.1:8000/health
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"google/gemma-4-31B-it","messages":[{"role":"user","content":"Why does a bicycle wheel keep turning when I stop pedalling?"}],"temperature":0,"max_completion_tokens":512,"stream":true}'
```

The server listens only on the local machine. Use `/v1/models` to inspect the model and `/debug/ecu` to read aggregate activity and memory use. The chat endpoint supports streaming, embedded images, functions and structured replies. A requested schema (the rules for a structured reply) goes into the same model prompt for all paths. There is no grammar filter, output repair or automatic retry. Validate a reply before using it. Set `reasoning_effort` to `none` or `low` to turn Gemma thinking off and `medium` or `high` to turn it on. The completion limit includes reasoning. The sampler selects from the top 64 candidates as in the original model's generation settings.

## Where the model lives

The converter stores each output row of a dense matrix as E4M3 FP8 (eight bits with four exponent bits and three fraction bits) and a separate scale. Each row of the input to a dense layer gets its own scale at runtime. Norms (operations that balance the size of the values) use 32-bit arithmetic. Attention uses the model's 50 sliding layers, which look back up to 1,024 positions, and 10 global layers, which can read the full history. Image patches stay together for attention within each image.

`--compact` keeps the original BF16 (16-bit brain floating point) vocabulary table on the host. The chip ranks the vocabulary in FP8, then the host scores the best 128 candidates again against their original rows. The shortlist can miss a candidate. Without the flag the full BF16 table lives on the device. Use lower memory settings such as `--local 1536 --full 4096` in that case and omit the assistant. The supplied C library speeds up the second scoring pass on AMD Genoa. A JAX implementation (the numerical framework used by the server) is available if the library is absent.

The optional Google assistant proposes several tokens (pieces of text) together. The 31B model chooses each actual output token, stopping at the first disagreement or end marker. Rejected positions are released in both attention pools. Different batch sizes can change the order of floating point additions and change text. Omit `--assistant` for direct generation. The assistant requires `--compact`.

The KV cache (attention keys and values saved for reuse) defaults to FP8 with a BF16 scale for each head and token. `--cache bf16 --local 1536 --full 4096` doubles the bytes per value and halves the on-chip rows. `--local` and `--full` are shared row budgets on the chip. `--context` limits the total global rows, including pinned host memory (memory the operating system keeps available for transfers). Older pages move through the chip in order. Their attention results are combined using running maxima and sums, so the server can use the entire context without storing a full matrix of scores. The maximum of 262,144 positions includes the prompt and reply. Sharing the pools limits simultaneous long conversations.

The scheduler admits new work while other replies are in progress. `--prefill` controls the maximum number of prompt positions to process when no short step is waiting. `--chunk` sets the smaller budget used alongside live generation. A single image can exceed that budget because it needs all its patches together. Under memory pressure a request can resume by replaying its history. `/health` counts such interruptions.

## Privacy

Without a tenant header the server does not reuse completed requests by default. A trusted gateway can set `X-Perence-Tenant-Id`, `X-Perence-Run-Id` and `X-Perence-Cache-Key` to isolate shared prefixes (the common beginning of two requests). Only set `--local-cache` when all callers without a tenant belong to one trusted group. This is the setting used for single-user benchmark replays. Header values are not authentication.

Use `"store":false`, `Cache-Control: no-store` or `X-Perence-Zdr: true` to bypass reuse and retention. Image requests bypass reuse as well. `DELETE /v1/cache/run/{run}` requires the tenant header. It clears retained entries for that tenant and run, and prevents replies already in progress from being retained. Disconnects remove a request from future steps. A device operation already in progress can finish. Release makes storage reusable and does not securely erase physical memory. The server logs counts and timings. Benchmark artifacts can contain prompts and responses.

## Check correctness

The CPU tests use tiny random models to compare the implementation with Transformers (the model reference library). Use a separate Python 3.12 environment for these tests. They do not need the 31B weights or a cloud connection.

```sh
sed -e '/^libtpu==/d' -e 's/^jax\[tpu\]/jax/' requirements.txt | python -m pip install -r /dev/stdin
python -m pip install pytest==9.2.0 torch==2.16.0 torchvision==0.29.2
python -m pytest -q
```

For the complete quality run, install PyArrow 27.0.0 (the dataset reader) on the machine preparing cases and MLX-LM 0.32.2 (Apple's language model library) on the reference Mac. Fetch the public test splits before switching that machine to offline mode. Use the same source weights on both machines and copy the case file unchanged.

```sh
HF_HUB_OFFLINE=0 python -m trillium.quality cases "$W" cases.jsonl --all-items
python -m trillium.quality reference "$W" cases.jsonl original.jsonl
python -m trillium.quality device "$W" "$P" cases.jsonl trial.jsonl --compact --local 3072 --full 8192 --assistant "$A" --draft 6 --concurrency 16
python -m trillium.quality compare original.jsonl trial.jsonl
```

The comparison rejects missing items, duplicates and mismatched prompts or settings. Review the writing answers separately.

## Benchmark the server

With the server running, open a second shell in the repository root. Use the same Python environment and set `W` to the original model directory. The natural-language client counts the chat template in each prompt. The longer run below leaves enough space for replies to finish.

```sh
python crates/perence-a100/scripts/natural.py --port 8000 --tokenizer "$W" \
    --model google/gemma-4-31B-it --seed 20270419 --groups single concurrency mixed \
    --budget 8192 --out natural.jsonl
```

For [PCIFIC Bench](../../benchmarks/pcific-bench/README.md), pass `--model google/gemma-4-31B-it` and use `--gpu v6e` for the sector tests. The optional `--prose-file` takes plain ASCII text (basic English characters) without digits. Use at least 1,048,576 bytes for the longest v6e sector. Use `--coding-file` to supply the source text for the coding session. Keep inputs, sampling and output limits identical when comparing runs. Report how many replies finished alongside the output rate.

For kernel timings, stop the server and run `python -m trillium.measure "$P" new-results --rows 1 8 32 64 128 512 1024 --repeat 12 --queue 16` from `crates/perence-trillium`. Add `--sweep` to search tile sizes and `--dump` for compiler output. A kernel timing excludes scheduling, text conversion and the network.
