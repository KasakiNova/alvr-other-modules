// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

//! Standalone low-latency parallel sliced/split-eye video streaming core for ALVR.
//!
//! This crate is licensed under `GPL-3.0-or-later` and is designed to be mounted as an
//! optional Git submodule (`alvr-modules`) gated behind ALVR's
//! `slice-stream-gpl` Cargo feature. It provides:
//! - Deterministic multi-slice geometry planning with even chroma origins, symmetric
//!   interior overlap bands, and codec macroblock alignment ([`layout`]).
//! - Post-FFR pixel-area bitrate distribution with optional EMA complexity adaptation and
//!   reconfigure hysteresis ([`bitrate`]).
//! - Independent per-slice `slice_mask` partial IDR scheduling and rate limiting ([`idr`]).
//! - Forward-compatible wire types and `"SLCE"` control messages ([`protocol`]).
//! - Anti-deadlock `timestamp_ns`-aligned sliding-window frame assembly ([`assembler`]).
//! - Pre-crop stereo-seam UV remapping, partition-of-unity overlap feathering, and
//!   color-space helpers mirroring the GLES 3.00 staging shaders ([`uv_math`]).
//! - Clock-domain-safe staged latency telemetry and congestion-adjusted network accounting
//!   ([`telemetry`]).
//! - Optional C11 ABI exports enabled with Cargo feature `c-api` ([`c_api`]).

pub mod assembler;
pub mod bitrate;
#[cfg(feature = "c-api")]
pub mod c_api;
pub mod foveation;
pub mod idr;
pub mod layout;
pub mod pacer;
pub mod protocol;
pub mod telemetry;
pub mod uv_math;

pub use assembler::{
    AssembledFrame, AssemblerConfig, AssemblerError, AssemblerEvent, AssemblerStats, PushOutcome,
    SliceFrameAssembler,
};
pub use bitrate::{BitrateConfig, BitrateDistributor, SliceBitrateAllocation};
pub use idr::{IdrReason, SliceIdrConfig, SliceIdrController, active_mask_for_count};
pub use layout::{
    MAX_SLICES, SliceColorSpace, SliceDescriptor, SliceEyeTarget, SliceLayoutMode, SlicePlanError,
    SlicePlanRequest, SlicePlanner, SliceRect, align_up,
};
pub use pacer::{
    DEFAULT_PACER_BASE_MARGIN_US, DEFAULT_PACER_DAMPING_DIVISOR, DEFAULT_PACER_DEADBAND_US,
    DEFAULT_PACER_LATE_BACKOFF_US, DEFAULT_PACER_MAX_MARGIN_RATIO, DEFAULT_PACER_MAX_SLEW_US,
    DEFAULT_PACER_MIN_MARGIN_US, DEFAULT_PACER_MIN_WARMUP_SAMPLES, DEFAULT_PACER_WINDOW_SIZE,
    SliceVsyncPacer, VsyncPacerConfig, VsyncPacerDecision, VsyncPacerSample, VsyncPacerStats,
};
pub use protocol::{
    SLICE_CONTROL_MAGIC, SLICE_PROTOCOL_VERSION, SliceAssemblyPolicy, SliceClientCapabilities,
    SliceControlMessage, SliceControlOpcode, SliceDecoderInitExt, SliceFrameMeta,
    SliceIdrRequestReason, SliceProtocolError, SliceStreamConfig, SliceVideoPacketHeader,
    VIDEO_SLICE_STREAM_ID_BASE, VIDEO_SLICE_TELEMETRY_STREAM_ID,
};
pub use telemetry::{
    ClientFrameTimestampsNs, DEFAULT_CONGESTION_SPIKE_FRAMES, DEFAULT_CONGESTION_SPIKE_THRESHOLD_US,
    DEFAULT_CONGESTION_SPREAD_WEIGHT, DEFAULT_URGENT_BITRATE_COOLDOWN_US,
    ServerFrameEncodeAccumulator, ServerFrameEncodeRecord, SliceClientFrameMetrics,
    SliceCongestionDetector, SliceFrameTelemetry, SliceTelemetryJoiner, TelemetryConfig,
    decode_client_frame_index,
};
pub use uv_math::{
    BufferExtent, ColorStandard, CropRect, EyeHalf, SliceUvParams, StagingFboFormat,
    bt601_to_bt709_matrix, composite_weighted_slices, compute_slice_uv_params,
    evaluate_feather_weight, linear_to_srgb, sample_uv, srgb_to_linear,
};
