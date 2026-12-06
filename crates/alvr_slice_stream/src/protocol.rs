// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

use crate::layout::{MAX_SLICES, SliceColorSpace, SliceDescriptor, SliceRect};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Dedicated client-to-server ALVR stream ID for per-frame slice telemetry.
/// Audited against ALVR 21.0.0-dev17 (`0..=5` in use, `6..=14` reserved).
pub const VIDEO_SLICE_TELEMETRY_STREAM_ID: u16 = 15;

/// Base server-to-client ALVR stream ID for sliced video streams (`16 + slice_id`).
/// Supports up to `MAX_SLICES` (8) concurrent slice streams (`16..=23`) with zero conflicts.
pub const VIDEO_SLICE_STREAM_ID_BASE: u16 = 16;

/// 4-byte wire magic prefix for `ClientControlPacket::ReservedBuffer` slice control messages.
pub const SLICE_CONTROL_MAGIC: [u8; 4] = *b"SLCE";

/// Negotiated capability & config protocol version.
pub const SLICE_PROTOCOL_VERSION: u16 = 1;

/// Wire version byte inside `SliceControlMessage`.
pub const SLICE_CONTROL_WIRE_VERSION: u8 = 1;

/// Fixed deterministic byte length of an encoded `SliceControlMessage`.
pub const SLICE_CONTROL_MESSAGE_LEN: usize = 20;

/// Supported layout capability bitflags advertised in `SliceClientCapabilities::supported_layouts`.
pub const LAYOUT_FLAG_SPLIT_EYE: u32 = 1 << 0;
pub const LAYOUT_FLAG_HORIZONTAL_STRIPS: u32 = 1 << 1;
pub const LAYOUT_FLAG_VERTICAL_STRIPS: u32 = 1 << 2;
pub const LAYOUT_FLAG_TILE_GRID_2D: u32 = 1 << 3;

/// Per-packet header flag bits for `SliceVideoPacketHeader::flags`.
pub const FLAG_IS_IDR: u8 = 1 << 0;
pub const FLAG_HAS_FRAME_META: u8 = 1 << 1;
pub const FLAG_HAS_TILE_OVERRIDE: u8 = 1 << 2;
pub const FLAG_FULL_RANGE: u8 = 1 << 3;

fn default_protocol_version() -> u16 {
    SLICE_PROTOCOL_VERSION
}

fn default_stream_id_base() -> u16 {
    VIDEO_SLICE_STREAM_ID_BASE
}

fn default_color_space() -> SliceColorSpace {
    SliceColorSpace::Bt709Full
}

/// Client-side slicing capabilities serialized into `VideoStreamingCapabilities.ext_str`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SliceClientCapabilities {
    pub protocol_version: u16,
    pub max_concurrent_decoders: u8,
    pub max_concurrent_av1_decoders: u8,
    pub max_slices: u8,
    pub supported_layouts: u32,
    pub supports_overlap_feathering: bool,
    pub supports_per_slice_idr: bool,
    pub supports_crop_rect: bool,
}

impl Default for SliceClientCapabilities {
    fn default() -> Self {
        Self {
            protocol_version: SLICE_PROTOCOL_VERSION,
            max_concurrent_decoders: 2,
            max_concurrent_av1_decoders: 0,
            max_slices: MAX_SLICES as u8,
            supported_layouts: LAYOUT_FLAG_SPLIT_EYE | LAYOUT_FLAG_HORIZONTAL_STRIPS,
            supports_overlap_feathering: true,
            supports_per_slice_idr: true,
            supports_crop_rect: true,
        }
    }
}

/// Frame-assembler behavior when a render deadline expires with an incomplete slice set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SliceAssemblyPolicy {
    /// Never mix slices from different `timestamp_ns`; re-project the previous complete frame.
    #[default]
    StrictAtomic,
    /// After consecutive missed frames during IDR recovery, allow updating only healthy slices.
    PartialCarryover,
}

/// Negotiated slice streaming configuration serialized into `ClientNegotiatedStreamingConfig.ext_str`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SliceStreamConfig {
    #[serde(default = "default_protocol_version")]
    pub protocol_version: u16,
    #[serde(default = "default_stream_id_base")]
    pub stream_id_base: u16,
    pub slice_count: u8,
    #[serde(default = "default_color_space")]
    pub color_space: SliceColorSpace,
    pub feather_px: u16,
    pub assembly_policy: SliceAssemblyPolicy,
    pub slices: Vec<SliceDescriptor>,
}

impl Default for SliceStreamConfig {
    fn default() -> Self {
        Self {
            protocol_version: SLICE_PROTOCOL_VERSION,
            stream_id_base: VIDEO_SLICE_STREAM_ID_BASE,
            slice_count: 0,
            color_space: SliceColorSpace::Bt709Full,
            feather_px: 12,
            assembly_policy: SliceAssemblyPolicy::StrictAtomic,
            slices: Vec::new(),
        }
    }
}

impl SliceStreamConfig {
    /// Returns the dedicated ALVR stream ID for `slice_id`, or `None` if out of range.
    #[must_use]
    pub fn stream_id_for_slice(&self, slice_id: u8) -> Option<u16> {
        if slice_id < self.slice_count {
            self.stream_id_base.checked_add(u16::from(slice_id))
        } else {
            None
        }
    }

    /// Validates protocol version, slice count bounds, and descriptor consistency.
    pub fn validate(&self) -> Result<(), SliceProtocolError> {
        if self.protocol_version != SLICE_PROTOCOL_VERSION {
            return Err(SliceProtocolError::UnsupportedVersion(
                self.protocol_version,
            ));
        }
        let count = usize::from(self.slice_count);
        if count == 0 || count > MAX_SLICES {
            return Err(SliceProtocolError::InvalidSliceCount(self.slice_count));
        }
        if self.slices.len() != count {
            return Err(SliceProtocolError::DescriptorCountMismatch {
                expected: self.slice_count,
                actual: self.slices.len(),
            });
        }
        if self.stream_id_base.checked_add(u16::from(self.slice_count)).is_none() {
            return Err(SliceProtocolError::StreamIdOverflow);
        }
        Ok(())
    }
}

/// Forward-compatible JSON envelope for `VideoStreamingCapabilities.ext_str`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SliceCapabilitiesExtEnvelope {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice_stream: Option<SliceClientCapabilities>,
}

impl SliceCapabilitiesExtEnvelope {
    /// Parses `ext_str`, treating empty or legacy `"{}"` payloads as `slice_stream: None`.
    pub fn from_ext_str(ext_str: &str) -> Result<Self, serde_json::Error> {
        if ext_str.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(ext_str)
    }

    pub fn to_ext_str(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

/// Forward-compatible JSON envelope for `ClientNegotiatedStreamingConfig.ext_str`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SliceNegotiatedExtEnvelope {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice_stream: Option<SliceStreamConfig>,
}

impl SliceNegotiatedExtEnvelope {
    /// Parses `ext_str`, treating empty or legacy `"{}"` payloads as `slice_stream: None`.
    pub fn from_ext_str(ext_str: &str) -> Result<Self, serde_json::Error> {
        if ext_str.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(ext_str)
    }

    pub fn to_ext_str(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

/// Per-slice decoder initialization metadata serialized into `DecoderInitializationConfig.ext_str`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SliceDecoderInitExt {
    pub slice_id: u8,
    pub encoded_width: u32,
    pub encoded_height: u32,
    #[serde(default = "default_color_space")]
    pub color_space: SliceColorSpace,
}

impl Default for SliceDecoderInitExt {
    fn default() -> Self {
        Self {
            slice_id: 0,
            encoded_width: 0,
            encoded_height: 0,
            color_space: SliceColorSpace::Bt709Full,
        }
    }
}

impl SliceDecoderInitExt {
    pub fn from_ext_str(ext_str: &str) -> Result<Option<Self>, serde_json::Error> {
        if ext_str.trim().is_empty() || ext_str.trim() == "{}" {
            return Ok(None);
        }
        let parsed: Self = serde_json::from_str(ext_str)?;
        Ok(Some(parsed))
    }

    pub fn to_ext_str(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

/// Wire-portable per-eye pose and field-of-view matching ALVR's `ViewParams` without external deps.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SliceViewParams {
    /// Unit quaternion `[x, y, z, w]`.
    pub orientation: [f32; 4],
    /// Position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Asymmetric FoV angles `[left, right, up, down]` in radians.
    pub fov: [f32; 4],
}

/// Frame-level pose and foveation metadata carried in `SliceVideoPacketHeader`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SliceFrameMeta {
    pub global_view_params: [SliceViewParams; 2],
    pub foveation_center_shifts: Option<[[f32; 2]; 2]>,
}

/// Optional dynamic per-frame tile rectangle and overlap override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SliceTileOverride {
    pub frame_rect: SliceRect,
    pub overlap_band_px: [u16; 4],
}

/// Per-slice video packet header transmitted over `stream_id = VIDEO_SLICE_STREAM_ID_BASE + slice_id`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SliceVideoPacketHeader {
    pub timestamp_ns: u64,
    pub frame_index: u64,
    pub slice_id: u8,
    pub slice_count: u8,
    pub flags: u8,
    pub reserved: u8,
    pub tile_override: Option<SliceTileOverride>,
    pub frame_meta: Option<SliceFrameMeta>,
    pub encode_done_offset_us: u32,
}

impl SliceVideoPacketHeader {
    #[must_use]
    pub const fn is_idr(&self) -> bool {
        (self.flags & FLAG_IS_IDR) != 0
    }

    #[must_use]
    pub const fn has_frame_meta(&self) -> bool {
        (self.flags & FLAG_HAS_FRAME_META) != 0
    }

    #[must_use]
    pub const fn has_tile_override(&self) -> bool {
        (self.flags & FLAG_HAS_TILE_OVERRIDE) != 0
    }

    #[must_use]
    pub const fn is_full_range(&self) -> bool {
        (self.flags & FLAG_FULL_RANGE) != 0
    }

    #[must_use]
    pub const fn compose_flags(
        is_idr: bool,
        has_frame_meta: bool,
        has_tile_override: bool,
        is_full_range: bool,
    ) -> u8 {
        let mut flags = 0u8;
        if is_idr {
            flags |= FLAG_IS_IDR;
        }
        if has_frame_meta {
            flags |= FLAG_HAS_FRAME_META;
        }
        if has_tile_override {
            flags |= FLAG_HAS_TILE_OVERRIDE;
        }
        if is_full_range {
            flags |= FLAG_FULL_RANGE;
        }
        flags
    }
}

/// Opcode byte inside a `SliceControlMessage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SliceControlOpcode {
    RequestSliceIdr = 0x01,
    SliceTelemetryAck = 0x02,
}

impl TryFrom<u8> for SliceControlOpcode {
    type Error = SliceProtocolError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0x01 => Ok(Self::RequestSliceIdr),
            0x02 => Ok(Self::SliceTelemetryAck),
            other => Err(SliceProtocolError::UnknownOpcode(other)),
        }
    }
}

/// Reason code for a partial-slice IDR request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SliceIdrRequestReason {
    PacketLoss = 0,
    DecoderSaturation = 1,
    DecoderMalformed = 2,
    InitialSync = 3,
}

impl TryFrom<u8> for SliceIdrRequestReason {
    type Error = SliceProtocolError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::PacketLoss),
            1 => Ok(Self::DecoderSaturation),
            2 => Ok(Self::DecoderMalformed),
            3 => Ok(Self::InitialSync),
            other => Err(SliceProtocolError::UnknownIdrReason(other)),
        }
    }
}

/// Protocol and wire-decoding errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SliceProtocolError {
    InvalidLength { expected: usize, actual: usize },
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u16),
    UnknownOpcode(u8),
    UnknownIdrReason(u8),
    InvalidSliceCount(u8),
    DescriptorCountMismatch { expected: u8, actual: usize },
    StreamIdOverflow,
}

impl fmt::Display for SliceProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { expected, actual } => {
                write!(
                    f,
                    "invalid slice control length: expected {expected} bytes, got {actual}"
                )
            }
            Self::InvalidMagic(magic) => write!(f, "invalid slice control magic: {magic:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported slice protocol version: {v}"),
            Self::UnknownOpcode(op) => write!(f, "unknown slice control opcode: {op:#04x}"),
            Self::UnknownIdrReason(r) => write!(f, "unknown slice IDR request reason: {r}"),
            Self::InvalidSliceCount(n) => write!(f, "invalid slice count: {n}"),
            Self::DescriptorCountMismatch { expected, actual } => write!(
                f,
                "slice descriptor count mismatch: expected {expected}, got {actual}"
            ),
            Self::StreamIdOverflow => write!(f, "slice stream ID range overflows u16"),
        }
    }
}

impl std::error::Error for SliceProtocolError {}

/// Binary control message transported inside `ClientControlPacket::ReservedBuffer(Vec<u8>)`.
///
/// Deterministic 20-byte little-endian layout:
/// - `[0..4]`  magic `b"SLCE"`
/// - `[4]`     wire version (`1`)
/// - `[5]`     opcode (`SliceControlOpcode`)
/// - `[6..10]` `u32` LE mask (`slice_mask` / `received_slice_mask`)
/// - `[10]`    `u8` (`reason` for `RequestSliceIdr`, `0` otherwise)
/// - `[11]`    `u8` reserved (`0`)
/// - `[12..20]` `u64` LE timestamp (`last_good_timestamp_ns` / `last_frame_timestamp_ns`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceControlMessage {
    RequestSliceIdr {
        slice_mask: u32,
        reason: SliceIdrRequestReason,
        last_good_timestamp_ns: u64,
    },
    SliceTelemetryAck {
        received_slice_mask: u32,
        last_frame_timestamp_ns: u64,
    },
}

impl SliceControlMessage {
    #[must_use]
    pub fn encode(&self) -> [u8; SLICE_CONTROL_MESSAGE_LEN] {
        let mut out = [0u8; SLICE_CONTROL_MESSAGE_LEN];
        out[0..4].copy_from_slice(&SLICE_CONTROL_MAGIC);
        out[4] = SLICE_CONTROL_WIRE_VERSION;

        match *self {
            Self::RequestSliceIdr {
                slice_mask,
                reason,
                last_good_timestamp_ns,
            } => {
                out[5] = SliceControlOpcode::RequestSliceIdr as u8;
                out[6..10].copy_from_slice(&slice_mask.to_le_bytes());
                out[10] = reason as u8;
                out[11] = 0;
                out[12..20].copy_from_slice(&last_good_timestamp_ns.to_le_bytes());
            }
            Self::SliceTelemetryAck {
                received_slice_mask,
                last_frame_timestamp_ns,
            } => {
                out[5] = SliceControlOpcode::SliceTelemetryAck as u8;
                out[6..10].copy_from_slice(&received_slice_mask.to_le_bytes());
                out[10] = 0;
                out[11] = 0;
                out[12..20].copy_from_slice(&last_frame_timestamp_ns.to_le_bytes());
            }
        }

        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, SliceProtocolError> {
        if bytes.len() != SLICE_CONTROL_MESSAGE_LEN {
            return Err(SliceProtocolError::InvalidLength {
                expected: SLICE_CONTROL_MESSAGE_LEN,
                actual: bytes.len(),
            });
        }

        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != SLICE_CONTROL_MAGIC {
            return Err(SliceProtocolError::InvalidMagic(magic));
        }

        let version = bytes[4];
        if version != SLICE_CONTROL_WIRE_VERSION {
            return Err(SliceProtocolError::UnsupportedVersion(u16::from(version)));
        }

        let opcode = SliceControlOpcode::try_from(bytes[5])?;
        let mask = u32::from_le_bytes(bytes[6..10].try_into().unwrap());
        let aux = bytes[10];
        let timestamp_ns = u64::from_le_bytes(bytes[12..20].try_into().unwrap());

        match opcode {
            SliceControlOpcode::RequestSliceIdr => Ok(Self::RequestSliceIdr {
                slice_mask: mask,
                reason: SliceIdrRequestReason::try_from(aux)?,
                last_good_timestamp_ns: timestamp_ns,
            }),
            SliceControlOpcode::SliceTelemetryAck => Ok(Self::SliceTelemetryAck {
                received_slice_mask: mask,
                last_frame_timestamp_ns: timestamp_ns,
            }),
        }
    }
}
