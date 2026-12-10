# alvr-slice-stream

Low-latency parallel sliced and split-eye video streaming core for [ALVR](https://github.com/alvr-org/ALVR).

`alvr-slice-stream` enables pipelined frame encoding, parallel per-slice network transmission without head-of-line blocking, concurrent multi-instance hardware decoding, and seam-free overlap-feathered compositing. It is designed to mount as an optional, feature-gated Git submodule inside ALVR so that stock ALVR builds remain 100% MIT-licensed and unaffected when disabled.

## Architecture Overview

Instead of encoding, transmitting, and decoding an entire stereo VR frame as a single monolithic bitstream, `alvr-slice-stream` partitions each frame into `N` (`1..=8`) independent slices (e.g., 2-eye split, full-frame horizontal strips, per-eye horizontal strips, or 2D tile grids) that execute in parallel across GPU encoder sessions, independent UDP/TCP substreams, and concurrent client hardware decoders:

- **Layout Planner (`layout`)**: Computes deterministic slice descriptors with even 4:2:0 chroma origins, macroblock alignment (`16`/`32`/`64` px), hardware dimension clamping, and symmetric interior-only overlap bands (never crossing outer frame edges or the stereo center seam).
- **Bitrate Distributor (`bitrate`)**: Allocates total bitrate across slices strictly from post-FFR pixel area (avoiding duplicate foveation weighting) with optional EMA complexity adaptation, per-slice minimum bitrate floor, and reconfigure hysteresis.
- **Per-Slice IDR Controller (`idr`)**: Tracks independent per-slice recovery requests (`slice_mask: u32`) and per-slice cooldown timers so single-slice packet loss recovers without forcing a global IDR burst across healthy slices.
- **Wire Protocol (`protocol`)**: Forward-compatible JSON capability/layout negotiation (`ext_str`), per-slice video packet headers on dedicated stream IDs (`16..=23`), slice telemetry on stream ID `15`, and compact 20-byte little-endian `"SLCE"` control messages.
- **Multi-Decoder Frame Assembler (`assembler`)**: Generic `timestamp_ns`-aligned sliding-window `SliceFrameAssembler<T>` enforcing strict anti-deadlock `AImageReader` / `AHardwareBuffer` slot bounds, out-of-order handling, duplicate replacement, timeout eviction, and `StrictAtomic` / `PartialCarryover` presentation policies.
- **UV Remapping, Feathering & Color Defense (`uv_math` + `shaders/`)**: Pre-crop `BothEyesSbs` stereo-seam clamping before `crop-rect` mapping into padded decoder buffers, partition-of-unity smoothstep overlap feathering (`staging_slice_fragment.glsl` outputs `vec4(color * w, w)` with `GL_ONE, GL_ONE` directly into ALVR's `GL_SRGB8_ALPHA8` / `GL_RGBA8` / `GL_RGBA16F` staging pipeline to prevent double-gamma against `stream.wgsl`'s `ENABLE_SRGB_CORRECTION`), and 3-layer BT.709 color-space enforcement (mitigating `<720p` Adreno BT.601 decode shifts).
- **VSync Pacer (`pacer`)**: Pure-Rust `SliceVsyncPacer` state machine aligning server frame submission to display VSync with low-jitter wakeup margins and dynamic frame-time budgeting.
- **Server C++ Multi-Encoder Pool (`cpp/include/slice_encoder_pool.hpp`, `cpp/server/`)**: Win32 D3D11 (NVENC/AMF/VPL/SW) and Linux Vulkan/VAAPI parallel multi-slice encoder pool with zero-double-copy direct slice input textures and asynchronous per-slice NAL delivery.
- **Causal Latency Telemetry (`telemetry`)**: Eight-stage per-frame timestamping, per-timestamp server encode aggregation, `excess_rx_spread_us` tail-slice congestion detection with configurable `urgent_bitrate_update` fast-backoff cooldown (`250 ms` default), and CSV/event formatting for reproducible A/B benchmarking.
- **Experimental nonlinear foveated encoding**: Applies the per-axis tangent sampling curve with peripheral filtering before video encoding. The client inverts that mapping using the center transmitted with each frame.

## License & Upstream Attribution

This repository is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [`LICENSE`](LICENSE) for the full license text.

### Acknowledgements & Provenance

`alvr-slice-stream` is inspired by and adapts selected algorithms and architectural patterns from the [WiVRn](https://github.com/WiVRn/WiVRn) project (GPL-3.0-or-later, upstream snapshot `protocol_revision = 2`, `monado-rev: 8b259763fdd23c46592fd4cdd30b4eea997d4b70`). We gratefully acknowledge the WiVRn authors, including Guillaume Meunier, Patrick Nicolas, galister, and contributors.

Every file adapted or ported from WiVRn preserves the original author copyright notices, carries `SPDX-License-Identifier: GPL-3.0-or-later`, and documents its upstream provenance per GPLv3 §5(a):

- **Components adapted/ported from WiVRn**:
  - Macroblock alignment, hardware extent clamping, and weighted bitrate splitting (`crates/alvr_slice_stream/src/layout.rs`, `crates/alvr_slice_stream/src/bitrate.rs` — adapted from `server/encoder/encoder_settings.cpp`, Copyright (C) 2022 Guillaume Meunier, Patrick Nicolas).
  - Per-stream IDR recovery state machine and cooldown/non-ref handling (`crates/alvr_slice_stream/src/idr.rs` — adapted from `server/encoder/idr_handler.cpp`, Copyright (C) 2025 Patrick Nicolas).
  - Multi-decoder rolling-buffer common-frame synchronization pattern (`crates/alvr_slice_stream/src/assembler.rs` — adapted from `client/scenes/stream.cpp`, Copyright (C) 2022 Guillaume Meunier, Patrick Nicolas).
  - Nonlinear foveation curve and peripheral sampling filter (`crates/alvr_slice_stream/src/foveation.rs`, `shaders/nonlinear_foveation.*`), adapted from `server/compositor/foveation.cpp` and `server/compositor/shaders/foveation.comp`.
- **Original `alvr-slice-stream` components (GPL-3.0-or-later)**:
  - Generalized N-slice strip/tile layout planning with symmetric interior overlap bands (`layout.rs`).
  - ALVR-compatible `ext_str` capability/layout negotiation, per-slice stream IDs `15`/`16..=23`, and `"SLCE"` `slice_mask` partial IDR protocol (`protocol.rs`).
  - Anti-deadlock bounded-window `SliceFrameAssembler<T>` with `StrictAtomic`/`PartialCarryover` policies (`assembler.rs`).
  - Pre-crop `BothEyesSbs` stereo-seam + `crop-rect` UV remapping, partition-of-unity overlap feathering (`color * w` additive blending into ALVR's `GL_SRGB8_ALPHA8` / `GL_RGBA8` / `GL_RGBA16F` staging FBO), and BT.601-to-BT.709 color defense (`uv_math.rs`, `shaders/staging_slice_vertex.glsl`, `shaders/staging_slice_fragment.glsl`).
  - Causal staged latency telemetry and `excess_rx_spread_us` congestion adjustment (`telemetry.rs`).
  - C11 FFI boundary (`crates/alvr_slice_stream/src/c_api.rs`, `cpp/include/alvr_slice_stream_capi.h`).

## Dependencies, Build & Exported Interfaces

### Dependencies

- **Rust toolchain**: Rust `1.85+` (Edition `2024`, Cargo `resolver = "3"`).
- **Crate dependencies**: Runtime dependencies are `serde` and `serde_json` only (`bincode 2.x` is a dev-dependency for wire-compatibility tests). No Monado, OpenXR, Vulkan-Hpp, or Boost dependencies.

### Standalone Build, Test & Compliance Checks

```bash
# Run all unit & integration tests (including C ABI exports)
cargo test --all-features

# Run strict Clippy lint checks
cargo clippy --all-targets --all-features -- -D warnings

# Run license, SPDX header, and identifier compliance gate (PowerShell 7 or Bash)
pwsh -File scripts/verify_compliance.ps1
bash scripts/verify_compliance.sh
```

Regenerate the nonlinear encoder shaders from the module root with the Windows SDK's `fxc` and Khronos `glslangValidator`:

```sh
fxc /nologo /T ps_5_0 /E main /O3 /Fo shaders/nonlinear_foveation.cso shaders/nonlinear_foveation.hlsl
glslangValidator -V --target-env vulkan1.0 -Os --spirv-val -o shaders/nonlinear_foveation.spv shaders/nonlinear_foveation.comp
```


### Exported Interfaces

- **Rust crate (`alvr_slice_stream`)**:
  - Crate path: `crates/alvr_slice_stream`
  - Features: `default = []`, `c-api = []`
  - Key public modules and types:
    - `layout`: `SlicePlanner`, `SlicePlanRequest`, `SliceDescriptor`, `SliceLayoutMode`, `SliceEyeTarget`, `SliceColorSpace`, `SliceRect`, `MAX_SLICES`
    - `bitrate`: `BitrateDistributor`, `BitrateConfig`, `SliceBitrateAllocation`
    - `idr`: `SliceIdrController`, `SliceIdrConfig`, `IdrReason`, `active_mask_for_count`
    - `protocol`: `SliceClientCapabilities`, `SliceStreamConfig`, `SliceVideoPacketHeader`, `SliceControlMessage`, `VIDEO_SLICE_TELEMETRY_STREAM_ID` (`15`), `VIDEO_SLICE_STREAM_ID_BASE` (`16`)
    - `assembler`: `SliceFrameAssembler<T>`, `AssemblerConfig`, `AssembledFrame<T>`, `PushOutcome`
    - `uv_math`: `compute_slice_uv_params`, `evaluate_feather_weight`, `composite_weighted_slices`, `bt601_to_bt709_matrix`, `StagingFboFormat`
    - `pacer`: `SliceVsyncPacer`, `PacerConfig`, `PacerDecision`
    - `telemetry`: `SliceClientFrameMetrics`, `ServerFrameEncodeAccumulator`, `SliceFrameTelemetry`, `SliceTelemetryJoiner`, `SliceCongestionDetector`, `TelemetryConfig`
    - `c_api` (behind `feature = "c-api"`): C11 FFI implementations matching `cpp/include/alvr_slice_stream_capi.h`
- **C11 ABI header**: `cpp/include/alvr_slice_stream_capi.h` — fixed-layout C structs (`AlvrSliceRectC`, `AlvrSliceDescriptorC`, `AlvrSliceConfigC`, `AlvrSlicePlanRequestC`, `AlvrSliceBitrateUpdateC`), Rust C-ABI exports (`alvr_slice_plan_layout`, `alvr_slice_distribute_bitrate`, `alvr_slice_active_mask`), and ALVR server FFI seam declarations (`RequestSliceIDR`, `SetSliceVideoConfigNals`, `VideoSendSlice`).
- **GLES 3.00 Client Shaders**: `shaders/staging_slice_vertex.glsl` and `shaders/staging_slice_fragment.glsl` — multi-slice `samplerExternalOES` compositing with pre-crop stereo-seam + `crop-rect` UV clamping, partition-of-unity overlap feathering (`color * w` with `GL_ONE, GL_ONE` into ALVR's `GL_SRGB8_ALPHA8` / `GL_RGBA8` / `GL_RGBA16F` staging FBO), `FIX_LIMITED_RANGE`, and `mat3` BT.601-to-BT.709 color-matrix correction.

## ALVR Submodule Integration

Mount this repository (`alvr-modules`, hosting `alvr_slice_stream`, its `cpp/server/` multi-encoder pool, and its `shaders/`) as a required Git submodule outside ALVR's default workspace members:

```bash
git submodule update --init alvr-modules
```

The `alvr-modules` submodule is required for streamer, server, and client builds. Their `slice-stream-gpl` Cargo feature is enabled by default, so the matching `xtask` build/package commands need no separate flag. Distributed binaries must include the module's license and corresponding source.

Windows release packages omit the FFmpeg software encoder because the prebuilt FFmpeg bundle has no pinned corresponding source; hardware encoder backends remain enabled.

## GPLv3 Compliance Notice for Combined Binaries

- **Default streamer, server, and client builds**: These include `alvr-slice-stream` and are governed as a combined work by the GNU General Public License v3.0 or later (`GPL-3.0-or-later`) under GPLv3 §§5–6.
- **Distribution Obligations**: Anyone who distributes or conveys these binaries MUST include this license notice, a verbatim copy of [`LICENSE`](LICENSE) (GNU GPL v3.0), and make the Corresponding Source for the entire combined work available under GPLv3 terms.
