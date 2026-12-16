# zenresize — Project Notes for Claude

## Architecture

### Resize Pipelines

Two resize APIs with different pipeline architectures:

**Fullframe `Resizer` wrapper:** `src/resize.rs`
- Caches a `StreamingResize` and resets it for each resize call.
- Feeds input rows and drains output rows through that shared engine.
- Uses the same working format and axis order as the streaming API.

**Streaming `StreamingResize` (F32 V-first, integer H-first):** `src/streaming.rs`
- Row-at-a-time: push input rows, pull output rows
- F32 pipeline: `push_row` caches rows; output runs V-filter → H-filter → composite → unpremul.
- Integer pipelines: `push_row` H-filters into an `out_width * ch` i16 ring row; output V-filters to signed i16, then encodes.
- Ring buffer is `v_weights.max_taps + 2` slots; F32 rows are `in_width * ch + h_padding` wide and integer rows are `out_width * ch` wide.
- F32 H-filter runs once per output row; integer H-filter runs once per input row.
- Three internal paths (selected automatically in `new_inner()`):
  - **F32**: f32 arithmetic with an f16 row cache, linearization and premultiplication. Used for compositing, 3ch, f32 I/O, u16 I/O.
  - **I16Srgb**: u8 → `filter_h_u8_to_i16` → i16 ring → `filter_v_row_i16` → fused u8 output. For sRGB 4ch without linearization. ~2× faster.
  - **I16Linear**: i12 → `filter_h_i16_i16` → i16 ring → `filter_v_row_i16` → `linear_i12_to_srgb_u8`. For Rgbx 4ch with linearization, no premul.

### SIMD Kernels

Located in `src/simd/`:
- `x86.rs` — AVX2+FMA kernels via archmage `X64V3Token`
- `scalar.rs` — Portable fallback
- `wide_kernels.rs` — Portable SIMD via `magetypes` generic types (`#[magetypes(neon, wasm128)]`)
- `neon.rs`, `wasm128.rs` — Token wrappers calling `_impl_neon`/`_impl_wasm128` from wide_kernels
- `mod.rs` — Dispatch via `archmage::incant!`

### Compositing / Blending

Blend math lives in `~/work/zen/zenblend/` (MIT OR Apache-2.0). zenresize re-exports
`BlendMode` from zenblend and delegates all blend operations to it. Both `StreamingResize`
and `Resizer` expose a `with_blend_mode()` builder. The `pretty-safe` feature replaces
bounds-checked indexing with `get_unchecked` in SIMD kernels where bounds are proven by
prior guards — the default build is `#![forbid(unsafe_code)]`.

**H-filter `filter_h_4ch` (f32 path):** AVX2 256-bit, 8 taps per iteration with 4 accumulators. Uses `vpermps` for weight broadcasting — loads 8 weights at once, permutes to create per-tap lane broadcasts. SSE 128-bit remainder for 0-7 leftover taps.

**H-filter `filter_h_u8_4ch` (i16 path):** AVX2 256-bit using `madd_epi16` for paired tap accumulation with pre-expanded weight tables.

**V-filter `filter_v_row_f32`:** AVX2 256-bit, row-major accumulation with 4x8-float ILP blocks.

### Weight Tables

`src/weights.rs`:
- `F32WeightTable` — flat layout, `max_taps` zero-padded per output pixel
- `I16WeightTable` — flat layout + pre-expanded 4ch weights for `madd_epi16`
- `weights_padded(out_x)` returns `max_taps` elements (zero-padded)
- `weights(out_x)` returns only actual (non-zero) taps

### Safe Indexing

`src/proven.rs` — `idx()`, `idx_mut()`, `sub()` with debug_assert bounds checks. When `pretty-safe` feature is on, these use `get_unchecked`.

### Golden Tests

`tests/golden_outputs.rs` — Exact-match checksums for all paths. Stored in `test_outputs/` (gitignored). Must regenerate after any change to FMA accumulation order or numerical behavior in f32/4ch kernels.

### Alpha (un)premultiply tiers are bit-identical — by construction, and tested

`tests/alpha_f32_exact.rs` asserts every tier of `premultiply_alpha_row` /
`unpremultiply_alpha_row` equals the scalar body bit-for-bit, over denormals,
the exact `1/1024` threshold, ±0, ±inf and out-of-range alpha. Two rules keep
that true: (1) unpremultiply is one IEEE `1.0 / a` then one `c * inv_a` — no
reciprocal approximation, no FMA, no `c / a`; (2) the threshold branch is a
**select over the original lanes** (`vbslq_f32` / `_mm_blendv_ps`), never a
masked multiplier — `c * (inv & mask)` zeroes below-threshold RGB and turns
±inf into NaN. The x86-64 kernel did exactly that until 4a60578 and the test
was red on every x86-64 CI lane; on an aarch64 host that only shows up in CI.

Two more x86-64 kernels had the same disease, masked behind that failure
(`cargo test` stops at the first failing test binary, so anything after
`alpha_f32_exact` alphabetically was never reached): `filter_h_4ch_to_f16`
fused four 8-tap accumulators (1 f16 ULP off `tests/f16_hfilter_exact.rs`,
fixed in e02ef6c) and `unpremultiply_u8_row_v3` used `_mm_rcp_ps` + Newton +
`+0.5` (one below the integer formula on some pairs,
`tests/unpremul_u8_exhaustive.rs`, fixed in 8935e5e). Rule: an exactness
test written for one tier binds every tier; when adding one, run it on x86
too. Only the f32 H/V convolutions may fuse — they are pinned by per-path
golden checksums, not by cross-tier exactness tests.

**Rosetta on the M4 Pro exposes SSE4.2 but no AVX2/FMA**, so
`cargo test --target x86_64-apple-darwin` runs the x86 build on the scalar
tier only — it compiles the V3 kernels but does not execute them. The
x86-64 CI lanes are the only place the AVX2 bodies run from this machine.

## Build Rules

**NEVER compile with `-Ctarget-cpu=native` except for diagnostics (e.g., `cargo asm`).** We will never deploy "native" binaries. All production and benchmark builds must use dynamic dispatch via `incant!`/`arcane`/`rite`. Performance must be verified on every token tier using `dangerously_disable_token_process_wide(true)` — not just the highest tier the machine supports. Use `testable_dispatch` feature in dev-dependencies if needed to override compile-time feature guarantees.

## TODO

### Compositing composability [DONE]
Blend math extracted into `~/work/zen/zenblend/` (MIT OR Apache-2.0).
zenresize and zenpipe both delegate to zenblend for all blend operations.
`BlendMode` enum re-exported from zenresize, `with_blend_mode()` builder on both
`StreamingResize` and `Resizer`. SrcOver has AVX2+FMA SIMD kernel (2 pixels/iter).
Remaining: per-row i16→f32→composite→u8 in i16 paths (avoids full f32 pipeline).

### zenblend blend modes + mask pipeline [DONE]
**Phase 1:** 9 new separable blend modes: LinearBurn, LinearDodge, VividLight,
LinearLight, PinLight, HardMix, Divide, Subtract, Plus. Total: 31 modes.
Plus operates on premultiplied values directly (SVG/CSS semantics).

**Phase 2:** `mask_row_rgb` (RGB×mask, alpha untouched) and `lerp_row`
(per-pixel interpolation between two rows). Full SIMD: AVX2+FMA (2 px/iter),
wide f32x4 (NEON/WASM128), scalar.

**Phase 3:** `LinearGradientMask` and `RadialGradientMask` implementing MaskSource.
No new dependencies. Pure math with MaskFill hints for uniform-row optimization.

**Phase 4:** `StreamingResize::with_mask()` builder. Pipeline: resize → mask
→ composite → unpremultiply. Mask before composite so rounded corners + white
background → JPEG gets white corners (not transparent-over-black). Forces f32
path when mask present. Re-exports MaskSource, MaskFill, RoundedRectMask,
LinearGradientMask, RadialGradientMask from zenblend.
Issue #3 asks for an i16 mask path to avoid that f32 fallback. **Measured over a
9-point 64²→4K ladder on both architectures, 2026-08-29 — and they disagree in
SIGN, so #3 is a target-aware design decision, not a yes/no.**

- **aarch64 (M4 Pro, two runs, `benchmarks/mask_e2e_ladder_aarch64_2026-08-29.meta`):
  don't build it.** i16 wins only at ≤128×128 and by ≤4% (≤2.2 µs — that is the
  whole f32 fallback, so it bounds the possible win); 256²–1440×1080 is a wash
  (every CI straddles zero); at 4K the f32 path is 15-16% faster downscaling and
  28-30% faster upscaling, so moving masked resizes onto I16Srgb would cost
  +12.7 ms on a masked 4K→1080p.
- **x86-64 (CI `macos-26-intel`, i7-8700B, AVX2 confirmed executing,
  `benchmarks/mask_e2e_ladder_x86_2026-08-29.meta`): it pays, a lot.** The f32
  fallback costs +5% to +22% at nearly every size and **+44% on a masked
  1080p→4K upscale** (56.7 → 81.9 ms). Only 1024²'s CI crosses zero.

So an unconditional i16 mask path wins 5-45% on x86 and regresses aarch64 masked
4K by 15-30%; skipping it leaves 5-45% on the floor for every x86 deployment.
Either way it also costs precision (u8-premultiplied double rounding vs f32's
single rounding). Pick a target-aware policy — don't build it unconditionally,
and don't drop it because of the aarch64 number alone.

The earlier 3-point run (`mask_e2e_aarch64_2026-08-27.meta`) reported 800×600 as
the one i16-favouring size (+8%); **that does not reproduce** — it is a wash in
both ladder runs (CV 25-26% on the contended one). Its two large anchors do
reproduce. Still open: x86, where the "~2× faster" i16 figure below comes from
and where the answer may invert. Rosetta cannot answer it (SSE4.2 only, no
AVX2/FMA — the V3 kernels compile but never execute), so
`.github/workflows/bench-mask.yml` runs the same ladder on `ubuntu-latest` /
`macos-26-intel` on `workflow_dispatch`, with an `ubuntu-24.04-arm` control leg
that must reproduce the sign of the M4 Pro result before the x64 numbers are
trusted. Run it, don't guess — `gh workflow run "Bench (mask ladder)"`. Its
output lives only in that run's step summary and `mask-ladder-*` artifacts, so
whoever runs it must commit the numbers as
`benchmarks/mask_e2e_ladder_x86_<YYYY-MM-DD>.{meta,log}` (header per
`benchmarks/README.md`) or they are lost when the run is garbage-collected.

**If x86 says build it**, the implementation shape (verified against
`src/streaming.rs` on 2026-08-29): apply the mask to the *premultiplied* u8 row
in `produce_next_i16_srgb`, at the two points immediately before
`simd::unpremultiply_u8_row` — the direct row (~line 2560, output row `out_y`)
and the paired row (~line 2590, output row **`out_y + 1`**, not `out_y`; the
paired arm is a different output row and needs its own mask row). Use a 16.16
fixed-point multiply, `(v * mq + 32768) >> 16` with `mq = round(m * 65536)`,
mirroring `zenblend::apply_mask_spans`' span validation locally —
`spans_cover_row` is private in zenblend and that repo must not be touched.
I16Linear keeps the f32 fallback (i12, no alpha — nothing to modulate).
Precision tests can reach an f32 reference on the identical config by calling
the private `switch_to_f32_path()` from `streaming.rs`'s `mod tests`. Note this
costs precision: u8-premultiplied double rounding vs the f32 path's single
rounding. The existing `mask_forces_f32_path` test pins today's behaviour and
would have to be updated; `mask_only_corner_pixels_transparent` and
`mask_plus_background_white_corners` are the correctness gates the new path must
keep passing (all three are identity-scale 20×20, so add a downscaling case).

**Phase 5:** `zenpipe::sources::MaskTransformSource` for standalone no-resize masking.
Requires RGBAF32_LINEAR_PREMUL upstream.

### Native AVX-512 for remaining hot-path kernels
`filter_v_row_i16` has a native AVX-512 kernel (32 i16/iter). Still delegating to AVX2:
- `filter_h_u8_to_i16` — H-filter for sRGB i16 path
- `filter_h_i16_i16` — H-filter for linear i16 path
- `filter_v_row_f16` / `filter_h_row_f32_to_f16` — f32 path

## aarch64 / NEON (2026-07-28 sweep)

**This section is aarch64-specific — on x86-64 I16Srgb IS faster at every size
(see `benchmarks/mask_e2e_ladder_x86_2026-08-29.meta`). Don't generalize either
way.**

**I16Srgb is NOT faster than F32 end-to-end on Apple M4 Pro above ~256×256**
(2026-08-29, `cargo bench --bench mask_e2e`, RGBA8_SRGB `.srgb()`, Lanczos, two
runs; `benchmarks/mask_e2e_ladder_aarch64_2026-08-29.meta`): I16Srgb no-mask
81.8 ms vs F32-with-mask 69.1 ms at 4K→1080p, 80.4 vs 56.7 ms at 1080p→4K.
I16Srgb is ahead only at ≤128×128 (by ≤4%), and 256²–1440×1080 is a wash.
Both i16 kernels are NEON (`filter_h_u8_to_i16_neon`, `filter_v_row_i16_neon`),
so this is not a missing-kernel artefact. Don't assume the x86 "i16 ≈ 2× faster"
ratio here.

**Open question, now with both halves measured — worth its own issue.**
`new_inner()` picks I16Srgb for sRGB 4ch at every size on every target. The
2026-08-29 ladders say that is right on x86 at every size, and wrong on aarch64
above ~2 MP (F32 is 15-30% faster there). In the mask bench `no_mask` is plain
I16Srgb and `rounded_mask` is plain F32 plus a mask that costs ~0 on the f32
path, so those columns are close to a straight I16Srgb-vs-F32 comparison of the
whole resize — i.e. this is about default path selection generally, not just
masks. Needs a target-aware threshold rather than a flat switch, and it is a
behaviour change beyond issue #3's mask scope.

**NEON is BASELINE on aarch64.** `#[target_feature(enable="neon")]` is a no-op,
so the "scalar" tier is autovectorized too. A 1.00x NEON-vs-forced-scalar
result therefore means "LLVM already did it", NOT "the SIMD path is missing".
Hand-written intrinsics only pay where the portable form *structurally* cannot
vectorize. Two proven cases, and one proven non-case:

- **PAYS — runtime-variable divisor.** `unpremultiply_u8_row` divides by the
  pixel's own alpha; there is no SIMD integer divide, so it sat at 1.00x /
  2.4 GiB/s while `premultiply_u8_row` (divisor = the constant 255, which LLVM
  turns into a multiply-shift) ran at 14.5 GiB/s. `vld4q_u8` + f32 divide:
  **2.7x**.
- **PAYS — interleaved layout.** `unpremultiply_alpha_row`: `vld4q_f32`
  deinterleaves RGBA so alpha is already a vector. **1.22x**.
- **DOES NOT PAY — `premultiply_alpha_row`.** A `vld4q_f32` version was written
  and measured at 1.00x both before and after; it was reverted. Don't re-attempt
  it; the function carries a comment saying so.

A portable f32-divide rewrite of `unpremultiply_u8_row` inside `wide_kernels`
was tried FIRST and was **worse** (4.1us vs 3.0us): marshalling one pixel at a
time through a vector costs more than the integer divides it removes. The win
came from `vld4q`, i.e. from the deinterleave, not from the divide.

### benches/kernel_tiers.rs — read this before trusting a kernel number

End-to-end resize numbers (1.56x sRGB / 4.29x linear) **cannot** show a kernel
that is slower than its own scalar fallback. `benches/kernel_tiers.rs` compares
each kernel against its forced-scalar tier; `simd::__bench_kernels` is the
`#[doc(hidden)]` forwarder module that lets it reach `pub(crate)` kernels (25
covered — it was 6, and the 19 added were the H/V convolutions that actually
dominate a resize).

Two traps, both hit during that sweep:

1. **In-place kernels must build their buffer in `with_input`, not in the timed
   body.** A 30 KB clone dominates a sub-microsecond kernel. With the clone
   timed, `premultiply_alpha_row` looked like a 0.92x regression (CI [-4.3%,
   -2.8%]) — it is actually 1.00x. That false regression was reported in a
   commit message before it was caught.
2. **Only the IN-RUN paired ratio is trustworthy.** Absolute timings on this
   machine drift up to 2x between runs (the same unchanged code measured 551ns
   and 1.2us). Never claim a cross-run absolute speedup; quote the ratio and its
   CI from a single run, and reproduce it.

### H kernels over-read; callers must pad

The 4-channel H filters loop to `weights.max_taps` and rely on zero-padded
weights, so they read up to `groups4 * 16` elements past the row end. This is a
CONTRACT, not a bug — `streaming.rs` allocates `in_row_len + h_padding_i16` and
zeroes the pad. Any new caller (or bench) must do the same or it will panic.

### filter_h_row_f32_to_f16 was scalar [FIXED]

Its convolution ran fully scalar — a `/` and a `%` per output element — while
its sibling `filter_h_4ch` vectorized over the RGBA pixel, so the NEON tier did
strictly more work than its own scalar fallback (0.94x). Now vectorized the same
way: **4.55x**. For `channels == 4` this is exact, because a flat chunk of 4 IS
one output pixel; other channel counts still take the original path.

## Investigation Notes

### i16 accuracy gap [FIXED]

Historical H-first/V-first investigation. Current `Resizer` delegates to
`StreamingResize`; `tests/magic_paths.rs` checks exact API agreement.
Intermediate clamping removed from all i16 kernels. Max diff 52→1.
**Measured max diff (u8 output):**
- sRGB-i16 path: 2-6 (downscale), 25 (upscale)
- linear-i16 path: 6-43 (downscale), 49-52 (heavy downscale/upscale)
- f32 path: 1 (near-identical)

**Root cause:** Intermediate clamping after the first filter step. Lanczos ringing pushes intermediates outside [0, 4095] (linear) or [0, 255] (sRGB). Clamping these destroys overshoot information the second filter step needs to cancel ringing. H-first and V-first clamp at different structural positions, yielding divergent results. The f32 path doesn't clamp intermediates, so it's unaffected (max diff 1).

**Fix options (in order of increasing correctness):**
1. **Don't clamp intermediates** — remove `.clamp(0, 4095)` / `.clamp(0, 255)` after the first filter step. Store full i16 range. Ringing values like [-200, 4300] (i12) or [-50, 300] (u8) fit in i16. Only clamp at final output. Reduces diff from 43-52 to ±1-2 (rounding only). Cheapest change. For sRGB path: intermediate changes from u8 to i16 (doubles memory); AVX2 kernel changes `packus_epi16` (unsigned sat) to `packs_epi32` (signed i16 sat). For linear path: just remove the `.clamp(0, 4095)`.
2. **i32 intermediate, single rounding** — accumulate first filter step into i32, store in ring buffer as i32. Second filter reads i32, accumulates in i64 or i32, rounds once at output. H-first and V-first become **bit-identical** (integer arithmetic is associative, single rounding point). Ring buffer cost: 4K Lanczos3 goes from 225KB (u8) to 900KB (i32). Still tiny vs fullframe's 31MB.
3. **f32 everywhere** — already implemented, max diff 1. But slower than i16 for 4ch.

## Known Bugs

- Fixed in PR 23: `next_output_row_premul_linear_f32` and
  `next_output_row_over` bypassed the output mask. Both now apply it before
  external compositing. `just mask-output-test` checks all premultiplied
  channels and external-composite parity across runtime token tiers, using
  a full-row pattern independent of mask-span behavior.

- Published zenblend 0.1.3 expands partial mask spans into mask-buffer
  positions that `RoundedRectMask::mask_spans` leaves unwritten. On x86-64,
  `just mask-span-probe` reproduces transparent pixels where identical
  full-row coverage is opaque (17×17, radius 5.5, first at (5, 0)).
  PR 24 carries a temporary dependency patch for this issue, but also
  introduces a separate low-alpha straight-color regression. See
  [the PR 24 investigation](docs/pr24-review.md).

- Fixed in the stacked integer-sharpening change: `I16WeightTable::new`
  previously ignored `lobe_ratio_goal`. Both builders now share adjustment
  math; integer regression and pixel-path tests cover sharpen 12 and 15.
  Ratios >= `1 - 16384/32766` select f32, reserving a Q14 step for
  largest-remainder correction as well as avoiding unrepresentable coefficients.

- Fixed in the stacked Magic path-coverage change: integer output clamped
  alpha before unpremultiplication when negative lobes pushed it above 255.
  Direct and paired rows now divide by the signed filtered alpha. The
  varying-alpha dense oracle in `tests/magic_paths.rs` reproduces the bug.

- The initial signed-alpha correction added a separate repair traversal. The
  fused encoder in `src/simd/output.rs` converts signed intermediate values
  directly to straight-alpha bytes with AVX2/NEON/WASM dispatch and exact
  scalar division. `benches/alpha_output.rs` compares preallocated end-to-end
  resizes against a frozen executable, including opaque and RGBX controls.

## zenpixels 0.6 integration

The 0.6 migration changes the format/orientation dependency cohort only; numerical kernels and tests remain unchanged. The root manifest pins zenpixels `15c63d81`. Default library/integration tests and the no-default library tests pass on ARM64; the 24 generated golden files are byte-identical to the 0.5 parent `2186dfee`. Public API snapshots correct two stale alias entries absent from both revisions of the source re-export list and reflect current rustdoc trait reporting.

### Known Bugs: existing SIMD deprecations

Strict ARM64 library Clippy reports 102 deprecated magetypes calls in unchanged SIMD sources at both `2186dfee` and the 0.6 candidate. The diagnostics are identical; this migration does not suppress them or claim a clean strict lint run.
