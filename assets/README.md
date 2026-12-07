# Perence Logo Assets

All logo files are hand-written geometric SVG (no external image editors or raster traces) so they scale cleanly from a 16 px favicon to a README header. Rendered PNG preview sheets live in [`previews/`](previews/).

## Concepts

### 1. Prism (`perence-prism-*.svg`)
- **Files:** `perence-prism-dark.svg`, `perence-prism-light.svg`, `perence-prism-icon.svg`
- **Preview:** [`previews/perence-prism.png`](previews/perence-prism.png)
- **Idea:** A bold chamfered **P** split by a forward emerald wedge (`#10B981` / `#34D399`). The overlapping facet represents speculative verification splitting one verification pass into multiple accepted tokens, using only four simple geometric shapes for high contrast at `32px`.

### 2. Lanes (`perence-lanes-*.svg`)
- **Files:** `perence-lanes-dark.svg`, `perence-lanes-light.svg`, `perence-lanes-icon.svg`
- **Preview:** [`previews/perence-lanes.png`](previews/perence-lanes.png)
- **Idea:** A rounded ribbon **P** paired with a parallel amber-orange fast-lane bar (`#F59E0B`). Directly reflects Perence's two-lane interactive scheduler and continuous batching slots running side-by-side without blocking each other, with warm amber nodding to Rust.

### 3. Monolith (`perence-monolith-*.svg`, default in README)
- **Files:** `perence-monolith-dark.svg`, `perence-monolith-light.svg`, `perence-monolith-icon.svg`
- **Preview:** [`previews/perence-monolith.png`](previews/perence-monolith.png)
- **Idea:** A `4x4` silicon tile matrix forming a crisp geometric **P**, with one leading tile highlighted in electric cyan (`#38BDF8`). The `4x4` grid nods to 4-bit NVFP4 quantization blocks and Blackwell Tensor Core tiles, while the highlighted leading tile represents DFlash2 speculative block drafting. Because every tile snaps to an integer grid, the icon remains razor sharp at `32px` and `16px`.

## Swapping the README Logo

In the root `README.md`, replace `monolith` with `prism` or `lanes` in the `<picture>` header block (one word swap across the dark/light `src` paths).

## Startup ASCII Banner

`qwen4_live_server` prints a 4-line pure-ASCII banner on startup mirroring the Monolith `4x4` mark:

```text
  [#][#][#][ ]   PERENCE v0.1.0
  [#][ ][ ][+]   Native Rust + CUDA Inference Engine
  [#][#][#][ ]   Qwen4-35B-A3B-NVFP4 + DFlash2 (Blackwell sm_120a / sm_121a)
  [#][ ][ ][ ]   MIT License | https://github.com/PcificLtd/perence
```
