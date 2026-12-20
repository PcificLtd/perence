# Tuning document_up on DGX Spark

Run from the Perence checkout on a GB10 with CUDA 13.0.88, Rust 2024 and
the Perence-Nemotron checkout next to it. Use an idle GPU. The last argument
must be a new directory.

```sh
engine=../Perence-Nemotron/crates/perence-nemotron
cargo build --release -p perence-asm
rustc -O --edition 2024 "$engine/tests/gb10/document_up.rs" -o target/document-up-check
nvcc -O3 -arch=sm_121a --cubin "$engine/kernels/decode.cu" -o target/decode.cubin
target/release/perence-asm tune "$engine/kernels/document_up.ptx" \
  target/decode.cubin ./target/document-up-check target/up-run
```

An existing reference cubin with the same kernel and ABI can replace the
nvcc build. The tuner runs ptxas and checks a fingerprint of its output.
The register map, branch displacement and file offsets belong to that exact
build. A changed binary needs a fresh inspection before editing it.

The search varies load order and issue spacing. Single keeps the compiler's
registers. Double fetches two sets of operands into separate registers.
Paired interleaves those fetches. Pipeline overlaps the next fetch with the
previous multiply and executes the final multiply after the loop. Four
more schedules test cache hints on the 128-bit weight loads. That makes
27 candidates for this kernel.

The runner checks packed values, scales and padding at seven synthetic input
sizes. It labels the first input CUDA and the second PTX even when both are
SASS variants. Read the first line of each log for the actual inputs.
The oracle run compares CUDA with ptxas. Each candidate then competes against
ptxas on identical data, with an independent process per comparison.

Lower ratios are better. Columns correspond to 256, 1024, 2048 and 4096 tokens.
The three fastest at 4096 get three fresh runs each with 80 samples per
kernel at 4096, up from eight during screening. The middle run reverses
the module order. The tuner prints ratios as candidate time divided by
ptxas time for every candidate and confirmation. To replace ptxas the
median time ratio must be below 0.99 at 4096 and at most 1.03 at every
smaller timed size. The selected kernel faces CUDA again before the tuner
writes `winner.cubin` and its disassembly `winner.sass`. No runtime files
are replaced.
