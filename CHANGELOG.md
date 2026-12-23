# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenresize/latest?style=flat-square)](https://github.com/imazen/zenresize/releases)

## [Unreleased]

### QUEUED BREAKING CHANGES

- Replace `ConfigError(pub &'static str)` and `&'static str` validation errors on `ResizeConfig::validate` with a structured `#[non_exhaustive]` error enum.
- Evaluate bounding `Background: Send` where appropriate.

## [0.5.0] - 2026-12-22

### Breaking Changes

- **`zenpixels` 0.6 carrier-native `Resizer` API with uniform `Option<&dyn Pulse>`:** `Resizer::resize(&mut self, input: PixelView<'_>, pulse: Option<&dyn Pulse>) -> Result<PixelBuf, At<ResizeError>>` and `Resizer::resize_into(&mut self, input: PixelView<'_>, output: PixelViewMut<'_>, pulse: Option<&dyn Pulse>) -> Result<(), At<ResizeError>>` replace the panicking u8-only `Resizer::resize(&[u8])` / `resize_into(&[u8], &mut [u8])` methods. The primary carrier methods handle all native sample types (`u8`, `u16`, `f32`) and cross-depth conversions (`u8 <-> u16 <-> f32`), strided and multi-band `PixelBuf`s, padding, compositing, masking, post-filters, and 1×-RAM orientation while preserving `HdrMetadata`, `ColorOrigin`, and `Orientation` with paced `<= 20 ms` cooperative cancellation and exact progress reporting.
- **Uniform `Option<&dyn Pulse>` on `ConvertedResize`:** Upgraded `ConvertedResize::resize` and `ConvertedResize::resize_into` from bare `&dyn Stop` to `Option<&dyn Pulse>` (matching `Resizer`, `zencodec`, and `zenfilters`), reporting exact completed output rows while preserving strip-level cancellation.
- **Collapsed raw-slice combinators on `Resizer`:** Removed all 12 panicking cross-type slice combinators (`resize_u8_to_f32[_into]`, `resize_f32_to_u8[_into]`, `resize_u8_to_u16[_into]`, `resize_u16_to_u8[_into]`, `resize_u16_to_f32[_into]`, `resize_f32_to_u16[_into]`) in favor of `Resizer::resize` / `Resizer::resize_into`. Renamed the u8-only slice helpers to `resize_u8` / `resize_u8_into` alongside `resize_u16` / `resize_u16_into` and `resize_f32` / `resize_f32_into`.
- **Dropped `imgref` and `rgb` from production `[dependencies]`:** Removed legacy `resize_3ch`, `resize_4ch`, and `resize_gray8` (replaced by `zenresize::resize` / `zenresize::resize_to_fit` taking `PixelView` and returning `Result<PixelBuf, At<ResizeError>>`).
- **Removed internal / experimental surface:** Removed `resize_hfirst_streaming`, `resize_hfirst_streaming_f32`, `Element`, and dead internal `working` module. Removed `TransferCurve`, `Bt709`, `Hlg`, `NoTransfer`, `Pq`, and `Srgb` from the crate root (now `#[doc(hidden)]` under `transfer`; configure `Transfer` on `ResizeConfig`'s `PixelFormat` or use `zenpixels-convert` instead).

### Added

- **One-shot `zenpixels` helpers & builder convenience:** `zenresize::resize(PixelView, out_w, out_h, Filter, Option<&dyn Pulse>)`, `zenresize::resize_to_fit(PixelView, max_w, max_h, Filter, Option<&dyn Pulse>)`, `ResizeConfig::from_view(&PixelView, out_w, out_h)`, and `ResizeError` (including `ResizeError::Stopped(StopReason)` and `impl AsStopReason`).
- **Unconditional `how-far` re-exports:** `Pulse`, `NoPulse`, `Stop`, `StopOnly`, `StopReason`, `Unstoppable`, and `AsStopReason` at crate root.
- **Root `zenpixels` carrier re-exports:** `PixelBuf`, `PixelView`, `PixelViewMut`, `BufferError`, `ColorOrigin`, `HdrMetadata`.
- **`Resizer` parity with `StreamingResize`:** `Resizer::with_orientation`, `Resizer::orientation`, and `Resizer::with_mask`; `StreamingResize::with_orientation` and `Resizer::with_orientation` now accept `impl Into<OrientOutput>` (pass `zenpixels::Orientation` directly without `.into()`), plus `From<OrientOutput> for Orientation`.
- **Optional `convert` feature (`#48`, `#61`):** `ConvertedResize` (both `resize_into` and allocating `resize -> Result<PixelBuf, At<ConvertResizeError>>`), `ConvertResizeLimits`, and `ConvertResizeError` for bounded-strip `zenpixels` view conversion (including `f16` and cross-gamut routes) with pre-allocation pixel/memory/tap budgets and cooperative `how-far` cancellation.
- **Native 2-channel `GrayAlpha` resampling (`#53`):** `GRAYA8`, `GRAYA16`, `GRAYAF32`, and `GRAYAF16` (via `convert`) with premultiplied linear-light filtering.
- **1×-RAM tiled post-resize orientation for `U8`, `U16`, and `F32` (`#62`):** `with_orientation` across all 8 EXIF `OrientOutput` transforms using 32-row L1-tiled SIMD transpose kernels (AVX2, NEON, WASM SIMD128, and cache-tiled scalar fallback).
- **`StreamingResize::try_with_batch_hint` and `next_output_row_f32_into`** for fallible batched streaming and caller-owned `f32` row drains.
- **Unconditional `core::error::Error` impls** on `ConfigError`, `CompositeError`, `StreamingError`, and `ResizeError` in `no_std` builds.

### Fixed

- Use zenblend 0.2.0 for compositing. Bare-metal builds now use the same dependency as hosted builds without a CI override.
- Check the README examples with the optional conversion API enabled.

- Apply `post_sharpen` and `post_blur_sigma` uniformly across `U8`, `U16`, and `F32` outputs (including strided/multi-band views and oriented dimensions).
- Honor `OrientOutput` in caller-owned `u8` row drains (`StreamingResize::next_output_row_into`) (`#43`).
- Route straight-alpha `RGBA8_SRGB` on `StreamingPath::F32` through fused `produce_next_f32_composited` + `unpremul_and_encode_u8` across all orientations and padded `Identity` (`#62`).
- Guard `StreamingResize` orientation finalization on full row capture after `reset()`, retain `orient_strip` capacity across `reset()`, and return `crop_y_end` from `initial_input_rows_needed()` for non-row-local orientations (`#62`).
- Align `switch_to_f32_path()` `v_cache` rows to `RGB_F16_ROW_ALIGN` (`16`) and populate x86 `rgb_upscale` / `rgb_downscale` state (`#62`).
- Support bare-metal `no_std` targets (`thumbv7em-none-eabihf`) in `src/math.rs` via `libm` fallbacks (`#60`).
- Isolate SIMD tier permutation tests from parallel test threads (`#59`).

### Performance

- Vectorize packed `RGB8` horizontal and vertical filtering with scalar-exact rounding, whole-vector row alignment, exact 2× horizontal specialization, and AVX-512 repeated-phase downscale batching (`#44`, `#47`, `#50`, `#52`).
- Bypass premultiplication/unpremultiplication on opaque `RGBA8` rows (`#51`).
- Accelerate linear-light and Q14 horizontal `RGBA8` kernels on AArch64 NEON (`#54`, `#55`).
- Store half-rounded `f32` ring-buffer rows on `wasm32` to avoid repeated per-tap software `f16` decode (`#56`).
- Migrate resize SIMD dispatch tuning to `attune` (`#46`).

## [0.4.0] - 2026-12-09

### Breaking changes

- **Upgraded `zenpixels` to `0.6.0`** (`>=0.6.0, <0.7.0`, replacing `0.2.x`):
  - `ResizeConfig::{input, output}` now use `zenpixels::PixelFormat` (replacing `PixelDescriptor`). `ResizeConfigBuilder::{format, input, output}` and `resize_4ch` accept `impl Into<PixelFormat>` (so both `PixelFormat` and `Copy` `ParametricFormat` work directly).
  - `SolidBackground::{from_srgb_u8, from_linear, transparent, white, black}` now accept `impl AsRef<PixelFormat>`.
  - Renamed `ResizeConfig::input_channel_type()` / `output_channel_type()` to `input_sample_type()` / `output_sample_type()` returning `SampleType`, and updated `effective_input_transfer()` / `effective_output_transfer()` to return `Transfer` (`Bt601` / `Smpte240` share the BT.709 curve; `Hlg(HlgMode::Scene)` is supported; `ColorSpace::RgbCustom` handled via `PixelFormat::transfer`).
  - Renamed `OrientOutput::is_row_local()` to `keeps_row_index()` to match `zenpixels::Orientation::keeps_row_index()`.
  - Updated re-exports to `AlphaMode`, `ChannelOrder`, `ColorSpace`, `HlgMode`, `Orientation`, `ParametricColor`, `ParametricFormat`, `PixelFormat`, `Primaries`, `SampleLayout`, `SampleType`, `SignalRange`, `Transfer`.
  - `ResizeConfig::validate()` now validates `PixelFormat::validate()`, full bit packing, full signal range, supported sample types/channel orders/transfers, and rejects ICC/Oklab/Perceptual/`Hlg(Display(_))` formats.
- **Upgraded `linear-srgb` to `0.7.1`** (`features = ["transfer"]`):
  - Migrated to supported `linear_srgb::{default, target_features, precise}` APIs (dropping removed `tokens::*`, `tf::*`, and `*_f64_eval` aliases).
  - Portable extended signed sRGB lanes with fused single-pass exceptional mask and batched extended fallback; direct `f64`-rounded PQ `u8`/`u16` encoders.
- `resize_hfirst_streaming` and `resize_hfirst_streaming_f32` now return `Result<Vec<u8>, &'static str>` instead of `Vec<u8>`. They previously panicked on adversarial inputs; they now validate and surface errors.

### Fixed

- Apply output masks in `next_output_row_premul_linear_f32` and `next_output_row_over` before caller-side compositing (#21).

- Preserve overshooting filtered alpha during integer unpremultiplication in direct and paired output rows, using fused AVX2/NEON/WASM and exact scalar conversion.

- Honor lobe-ratio controls in integer weight tables; use f32 for extreme sharpening ratios.

### Added

- Opt-in clean-room `MagicKernelSharp` (2013) and `MagicKernelSharp2021` filters; independent formula and image-oracle tests, with Mitchell response comparison.

### Dependency compatibility

- Replace deprecated transfer and SIMD constructor calls with their supported equivalents. Scalar sRGB tails retain the existing f64-evaluated arithmetic through the pinned linear-srgb compatibility functions.

- Admit archmage/magetypes 0.9.31-beta.1 in the current-main tool graph while retaining compatible stable requirements (`adb8709a`). Strict library lint and all 224 library tests pass.

### Changed

- Upgrade `archmage` and `magetypes` to `0.9.33`.
- Batch eight independent signed-i12 sRGB lookups with the original exact clamping and lookup formula (`98fcc245`).
- Expose adjacent-lane parallelism in signed vertical filtering; NEON shares the vectorizable portable loop.
- Keep four-channel scalar float accumulators and short AVX2 float vertical rows in registers; reuse AVX2 integer vertical weights across 32 components while preserving arithmetic order (`9e3abeb7`, `5775d299`, `f1e29e8a`).
- Accept the archmage and magetypes 0.9.31 stable release.
- **`Cargo.lock` refreshed within the existing requirements — third-party crates only.** 74 registry packages moved (notably `palette 0.7.6 -> 0.7.7`, `pic-scale 0.7.9 -> 0.7.11`, `pic-scale-safe 0.1.10 -> 0.1.12`, `fast_image_resize 6.0.0 -> 6.1.0`, `imgref 1.12.2 -> 1.12.3`, `anyhow 1.0.102 -> 1.0.104`, `libc 0.2.186 -> 0.2.189`). No manifest requirement changed and no zen-family dependency moved — `archmage`, `magetypes`, `linear-srgb`, `zenpixels`, `zenblend`, `zenbench`, `whereat` are byte-identical in the lock, deliberately, because their requirements are governed separately. Verified green on aarch64 against all three CI test configurations (default / `--no-default-features --lib` / `--features pretty-safe`) plus `clippy --all-targets -D warnings` and `fmt --check`; every test count and result is identical to the pre-update baseline (367 tests, 0 failures). `palette 0.7.7` replaces its `fast-srgb8` backend with the new `palette_math` crate, which makes it a live risk for `tests/vs_palette.rs` — that suite is the oracle comparison for our sRGB transfer path, and all 25 of its cases still pass unchanged, as do `golden_outputs` (21), `dispatch_tiers` (3), `alpha_f32_exact` (3), `f16_hfilter_exact` (2) and `unpremul_u8_exhaustive` (3).
- **`zenpixels` requirement now spans the published minor and the next one**: `">=0.2.10, <0.4.0"` (was `"0.2.10"`). For a `0.x` crate Cargo treats the minor as the major, so the plain requirement meant `^0.2.10` = `>=0.2.10, <0.3.0` and a `zenpixels 0.3.0` release would have been invisible until this manifest was hand-edited. The floor is unchanged and nothing newer is published, so resolution is identical — `cargo metadata --all-features` still resolves exactly one `zenpixels 0.2.16`. Widening every consumer uniformly is what prevents two copies of a `0.x` crate coexisting in one graph with non-unifying types. The standing current-plus-next rule is documented in the zencodec repo's `CLAUDE.md`.

### Fixed
- **A padded `StreamingResize` with an output orientation misplaced its padding (#25).** Two bugs, both in `src/streaming.rs`:
  - With an orientation other than Identity or FlipH, rows are captured into the orientation buffer eagerly after each pushed row. Bottom padding was taken whenever no content row could be produced yet, which is usually the case for the first pushes, so all of the unoriented raster's vertical padding landed above the content. `capture_one_orient_row` now takes bottom padding only after the last content row.
  - Padded FlipH flipped its reusable padding template in place, so with uneven left/right margins, the previous row's content showed through in the padding columns from the second content row on. It now produces each row into a copy of the template, via `produce_content_row_to_output_buf`, and flips the copy.

  Outputs change only for padded resizes with a non-identity orientation: uneven margins for FlipH, any vertical margin for the others. `tests/orientation_padding.rs` checks the eight orientations against this crate's own unoriented output turned by the EXIF definitions, on a downscale and on a same-size pass.
- **Pushes to `main` now cancel their superseded CI runs.** `ci.yml` keyed its concurrency group on `${{ github.head_ref || github.run_id }}`. `github.head_ref` is populated only for `pull_request` events, so on a push it was empty and the group fell through to `github.run_id` — unique per run, so no two pushes ever shared a group and `cancel-in-progress` could never fire. Every push started a full matrix that ran to completion even when several commits landed seconds apart. Now keyed on `${{ github.ref }}`, which is set for both event types (`refs/heads/main` on push, `refs/pull/N/merge` on a PR), so PR cancellation is unchanged and consecutive pushes supersede each other.

### Added
- Development tooling only, for a native Confirm of the RGB f32 H-filter candidate; the library is unchanged. `tools/resize-bench` now:
  - runs a predeclared 15 processes × 100 fixed rounds plan (workload v3; margin 1 %, confidence 0.95, baseline-only so the family is 50), with 86400 s and 3600 s per-group safety caps (902a00e1);
  - builds its harness from zenbench `98c25fe8`, staged from a verified git archive, and checks that the lock differs from the crates.io 0.1.11 resolution only in zenbench's source and checksum, and that every compiled source matches its staged export (d86c97a3);
  - records archmage's X64V3/V4/V4x availability in every process record, kept apart from the source-inferred filter tier (3fb19392);
  - `confirm --scope-cpus/--pin` runs in a system cpuset scope with zenbench's measured-thread pin, under an external `/proc` placement receipt that fails the attempt if the observed masks contradict the request (4ec9876b).

  `benches/profile_coz.rs` gains an `rgb3` mode (synthetic rows, 3-channel f32 workload only), the justfile a `coz-build` recipe, and `tools/coz-profile/stage.sh` builds source-exact baseline/post arms that share one harness and differ only in `src/` (a01ab178).
- Development tooling only; the library is unchanged. `benches/profile_coz.rs` is a coz causal-profiling harness whose `coz` dev-dependency is Linux-only (d3f67c21), run with `just coz-run <new-profile.jsonl> [rounds]`. The recipe builds with line tables and takes the executable from Cargo's JSON artifact message, never a `deps/` glob (77f7f92a). `tools/hfilter-parity` is an old-vs-new differential of the RGB f32 H-filter at kernel level and through whole resizes, under every dispatch tier (e286b52e). `tools/resize-bench` is a native zenbench Confirm comparison of whole public resizes, with frozen inputs (including a native 12 MP photo), parity before and after timing, and declared acceptance rules (4d40a934). Validation record: `benchmarks/hfilter_parity_2026-10-18.md`.
- Split README: `README.md` (GitHub, full badges + benchmarks) and a generated
  `README.crates.md` (crates.io, CI badge only) via `readme = "README.crates.md"`;
  `benchmarks/README.md` documents the fair-comparison methodology and pinned-commit
  reproduction. Crosslink footer refreshed (fixes the stale `heic` link, adds the
  current zen* crates).
- `benches/mask_e2e.rs` extended from 3 points to a 9-point 64²→4K size ladder,
  locating the `with_mask()` f32-fallback crossover for #3: on aarch64 I16Srgb is
  ahead only at ≤128×128 (≤4%), 256²–1440×1080 is a wash, and F32 is 15-30%
  faster at 4K — so an i16 mask path would be a regression there. Two runs plus
  the write-up in `benchmarks/mask_e2e_ladder_aarch64_2026-08-29.meta` (195264a).
  x86-64 is unmeasured and may invert the answer, so
  `.github/workflows/bench-mask.yml` runs the same ladder on x64 runners on
  `workflow_dispatch`, with an aarch64 control leg; `benchmarks/README.md`'s
  record index refreshed from 3 entries to all 7 (6a51f38). Implementation shape
  and the gating mask tests recorded in `CLAUDE.md` (f9723e1, 32c47d5).
  The x86-64 leg then ran and **inverted the conclusion**: on an AVX2 Coffee Lake
  runner the f32 fallback costs +5%..+22% at nearly every size and +44% on a
  masked 1080p→4K upscale, so #3 is a target-aware decision rather than a
  yes/no (`benchmarks/mask_e2e_ladder_x86_2026-08-29.meta`).
  No library behaviour change — bench, CI and docs only.
- Versioned public-API surface snapshot at `docs/public-api/zenresize.txt`, regenerated on every `cargo test` by `tests/public_api_doc.rs` (`ZEN_API_DOC=check` verifies in the CI clippy job, `=off` skips); `justfile` recipes `fmt` / `api-doc` / `api-doc-check`. Dev-only — not part of the published package (include-whitelist already excludes it).

### Changed
- Exclude `tests/` (405 KB of weights fixtures) and `benches/` from published package tarball; local targets unaffected (declarations kept, `benches/` dir present → `cargo bench`/`cargo test` work as before).

### Fixed
- x86-64 `unpremultiply_alpha_row` (the AVX2 tier) now leaves a pixel whose
  alpha is at or below the `1/1024` threshold untouched, like the scalar, NEON
  and wasm128 tiers. It previously AND-masked the reciprocal, multiplying such
  RGB lanes by 0 (zeroing them, and turning ±inf into NaN); the cross-tier
  bit-identity test `tests/alpha_f32_exact.rs` failed on every x86-64 CI lane.
- x86-64 `filter_h_row_f32_to_f16` (the f16-intermediate H filter used by the
  fullframe `Resizer`) now accumulates each output pixel non-fused, one actual
  tap at a time, so it is bit-identical to the scalar formulation and to the
  NEON/wasm128 kernel (`tests/f16_hfilter_exact.rs`). The previous fused
  four-accumulator form differed from them by 1 f16 ULP on some elements.
- x86-64 `unpremultiply_u8_row` now computes exactly the integer formula
  `min(255, (c*255 + a/2) / a)` of the scalar and NEON tiers (an IEEE divide on
  exactly-representable operands), verified over the whole 256x256 domain by
  `tests/unpremul_u8_exhaustive.rs`. The previous `_mm_rcp_ps` + Newton-step
  approximation with `+0.5` truncation was one below the reference on some
  pairs (e.g. c=1, a=2 gave 127 instead of 128).
- `ResizeConfig::validate()` now bounds the full **padded** canvas: the
  `max_output_pixels` cap applies to `total_output_width * total_output_height`
  (not just `out_width * out_height`), and the canvas byte size
  (`pixels * channels * elem_size`) must fit `usize` on the target. Previously a
  1×1 resize padded to 2^31 × 2^31 passed validation and the allocating
  `Resizer::resize*()` methods computed `total_output_height as usize *
  total_output_row_len` unchecked — a wrapped, undersized allocation followed by
  an out-of-bounds row copy (on 64-bit too, not only i686/wasm32). Those nine
  allocation sites now use a checked multiply (#10, part 3; parts 1–2 shipped
  via `try_new` and `max_output_pixels`).
- The allocating `Resizer::resize()` / `resize_into()` (and every `resize_*`
  type and cross-format variant) now honor canvas padding (`.padding()` /
  `.padding_color()`): the output buffer is sized to the full padded canvas
  (`total_output_height() * total_output_row_len()`) and rows are assembled at
  total dims, matching `StreamingResize`. Previously the buffer was sized at the
  inner resize dims (`out_height * output_row_len()`), so a padded config
  panicked with an out-of-bounds row copy. Post-resize sharpen/blur now run over
  the full canvas. No behavior change when padding is unset (`total_output_*`
  equals the inner dims). Regression test: `tests/allocating_padding.rs`.
- Bound weight-table allocation in `ResizeConfig::validate()` so adversarial
  `in_size`/`out_size` ratios cannot trigger multi-GB allocations from a
  few-byte container header. Cap is ~256 MB worth of f32 entries per axis.
- Reject NaN, infinity, and out-of-range numeric resize-config fields:
  `post_sharpen`, `post_blur_sigma`, `kernel_width_scale`, `LobeRatio::Exact`,
  `LobeRatio::SharpenPercent`. Previously these flowed into weight
  computation and produced NaN-poisoned outputs or infinite loops.
- `StreamingResize::push_row` and `push_row_u16` now require `row.len() >=
  source_row_len` strictly. The prior `min(stride, source_row_len)` check
  let any `in_stride` smaller than the row length (e.g., `in_stride=1`)
  bypass the check and panic on the subsequent slice.
- `StreamingResize::push_rows` uses checked arithmetic throughout to avoid
  panicking on adversarial `stride`/`count` combinations.
- `resize_hfirst_streaming` and `_f32` now run `validate()` and use checked
  arithmetic for all buffer allocations. Tap-reference buffers are
  heap-allocated, removing the prior 128-tap stack ceiling that would
  panic on large downscale ratios.

## [0.3.1] - 2026-04-23

### Added
- `FitMode` enum + `fit_dims()` / `fit_cover_source_crop()` free functions —
  aspect-ratio constraint solver so callers don't re-import `zenlayout` just
  for fit/within/cover math. Ported from zenlayout's `fit_inside` /
  `proportional` / `crop_to_aspect` including the snap-to-target rounding
  logic; brute-force parity verified (`tests/vs_zenlayout.rs`, ~6.25M cases
  per mode, bit-identical output) (fcb7c54).
- `ResizeConfigBuilder::fit(mode, max_w, max_h)` — shorthand that sets
  `out_width`/`out_height` (and, for `FitMode::Cover`, a center-anchored
  source region) in one call (fcb7c54).
- `From<zenpixels::Orientation> for OrientOutput` — variant-wise 1:1
  conversion so callers holding a `zenpixels::Orientation` can feed it
  straight to `StreamingResize::with_orientation(...)` without manual
  matching (fcb7c54).
- Re-export `zenpixels::Orientation` at `zenresize::Orientation` for
  convenience (fcb7c54).

## [0.3.0] - 2026-04-17

### Changed
- **BREAKING:** Remove `zenlayout` dependency and `layout` feature; all layout/execute functions removed (6d8330a)
- **BREAKING:** Remove `SolidBackground::from_canvas_color` method (6d8330a)
- **BREAKING:** Remove `zenresize::layout` module (6d8330a)
- Switch Cargo.toml from `exclude` to `include` whitelist (81c44b1)

### Added
- Fused decode+premultiply and unpremultiply+encode passes for reduced memory traffic (96e6d34)

### Fixed
- Remove redundant import, fix doc comment continuation, clippy cleanup (c8f5376)

## [0.2.2] - 2026-04-08

### Fixed
- Remove unsound `uninit_vec` in `alloc_output` (0e98f68)
- Strip target-specific dev-deps on Windows ARM64 CI (7f45f45)

## [0.2.1] - 2026-04-06

Initial published release on crates.io.
