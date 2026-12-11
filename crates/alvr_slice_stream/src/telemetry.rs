// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

//! Staged latency telemetry, per-frame server encode aggregation, and
//! tail-slice congestion accounting for sliced video streaming.

use crate::layout::MAX_SLICES;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Default capacity of the per-frame server encode ring buffer.
pub const SERVER_ENCODE_RING_CAPACITY: usize = 8;

/// Default capacity of the completed server encode lookup history used to join
/// incoming client metrics packets.
pub const SERVER_HISTORY_CAPACITY: usize = 64;

/// Default multiplier applied to `excess_rx_spread_us` when computing
/// `congestion_adjusted_network_us`.
pub const DEFAULT_CONGESTION_SPREAD_WEIGHT: f32 = 1.0;

/// Default threshold (microseconds) above which `excess_rx_spread_us` counts as
/// a tail-slice congestion spike.
pub const DEFAULT_CONGESTION_SPIKE_THRESHOLD_US: u32 = 3_000;

/// Default number of consecutive congested frames required to raise
/// `urgent_bitrate_update` so `BitrateManager` can react in under 500 ms.
pub const DEFAULT_CONGESTION_SPIKE_FRAMES: u32 = 3;

/// Default minimum cooldown (microseconds) between consecutive
/// `urgent_bitrate_update` triggers (250 ms) to prevent cascading bitrate drops
/// before the network queue has time to drain.
pub const DEFAULT_URGENT_BITRATE_COOLDOWN_US: u64 = 250_000;

#[inline]
fn ns_delta_to_us(end_ns: u64, start_ns: u64) -> u32 {
    let delta_us = end_ns.saturating_sub(start_ns) / 1_000;
    u32::try_from(delta_us).unwrap_or(u32::MAX)
}

#[inline]
fn active_slice_mask(slice_count: u8) -> u32 {
    let clamped = usize::from(slice_count).clamp(1, MAX_SLICES);
    (1u32 << clamped) - 1
}

/// Decodes the optional 8-byte little-endian frame index trailer appended to
/// client telemetry packets.
///
/// Returns `Ok(None)` for a legacy packet with an empty payload and `Err(())`
/// for any other length so malformed trailers are never treated as a frame.
#[expect(clippy::result_unit_err)]
pub fn decode_client_frame_index(payload: &[u8]) -> Result<Option<u64>, ()> {
    match payload {
        [] => Ok(None),
        [b0, b1, b2, b3, b4, b5, b6, b7] => Ok(Some(u64::from_le_bytes([
            *b0, *b1, *b2, *b3, *b4, *b5, *b6, *b7,
        ]))),
        _ => Err(()),
    }
}

/// Client-side per-frame sliced latency probes transmitted back to the server
/// on stream `VIDEO_SLICE_TELEMETRY_STREAM_ID` (`15`).
///
/// All duration fields are computed strictly within the client's monotonic clock
/// domain so cross-device clock drift cannot corrupt measurements.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct SliceClientFrameMetrics {
    pub target_timestamp_ns: u64,
    pub slice_count: u8,
    pub rx_mask: u32,
    pub decoded_mask: u32,
    pub carried_over_mask: u32,
    pub idr_requested_mask: u32,
    /// `t_last_slice_rx - t_first_slice_rx` in microseconds.
    pub rx_spread_us: u32,
    /// `t_last_slice_dec_done - t_first_slice_rx` in microseconds.
    pub full_dec_span_us: u32,
    /// `t_last_slice_dec_done - t_last_slice_rx` in microseconds.
    pub tail_dec_us: u32,
    /// `t_last_slice_dec_done - t_first_slice_dec_done` in microseconds.
    pub dec_skew_us: u32,
    /// `t_compositor_start - t_last_slice_dec_done` in microseconds.
    pub assembler_queue_us: u32,
    /// `t_composite_present - t_compositor_start` in microseconds.
    pub composite_render_us: u32,
    /// Time from OpenXR submit to target display vsync in microseconds.
    pub vsync_queue_us: u32,
    /// `(t_composite_present - t_input_acquired) + vsync_queue` in microseconds.
    pub e2e_total_us: u32,
}

/// Raw client-side monotonic nanosecond timestamps for a single frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClientFrameTimestampsNs {
    pub target_timestamp_ns: u64,
    pub slice_count: u8,
    pub rx_mask: u32,
    pub decoded_mask: u32,
    pub carried_over_mask: u32,
    pub idr_requested_mask: u32,
    pub t_input_acquired_ns: u64,
    pub t_first_slice_rx_ns: u64,
    pub t_last_slice_rx_ns: u64,
    pub t_first_slice_dec_done_ns: u64,
    pub t_last_slice_dec_done_ns: u64,
    pub t_compositor_start_ns: u64,
    pub t_composite_present_ns: u64,
    pub vsync_queue_ns: u64,
}

impl SliceClientFrameMetrics {
    /// Uses the reserved zero slice count to report a render deadline without frame timings.
    pub fn missed_deadline(predicted_display_timestamp_ns: u64) -> Self {
        Self {
            target_timestamp_ns: predicted_display_timestamp_ns,
            ..Self::default()
        }
    }

    pub fn is_deadline_miss(&self) -> bool {
        self.slice_count == 0
    }

    /// Derives clock-domain-safe microsecond stage durations from raw client
    /// monotonic nanosecond probes.
    #[must_use]
    pub fn from_timestamps(ts: ClientFrameTimestampsNs) -> Self {
        let vsync_queue_us = u32::try_from(ts.vsync_queue_ns / 1_000).unwrap_or(u32::MAX);
        let input_to_present_us = ns_delta_to_us(ts.t_composite_present_ns, ts.t_input_acquired_ns);

        Self {
            target_timestamp_ns: ts.target_timestamp_ns,
            slice_count: ts.slice_count,
            rx_mask: ts.rx_mask,
            decoded_mask: ts.decoded_mask,
            carried_over_mask: ts.carried_over_mask,
            idr_requested_mask: ts.idr_requested_mask,
            rx_spread_us: ns_delta_to_us(ts.t_last_slice_rx_ns, ts.t_first_slice_rx_ns),
            full_dec_span_us: ns_delta_to_us(ts.t_last_slice_dec_done_ns, ts.t_first_slice_rx_ns),
            tail_dec_us: ns_delta_to_us(ts.t_last_slice_dec_done_ns, ts.t_last_slice_rx_ns),
            dec_skew_us: ns_delta_to_us(ts.t_last_slice_dec_done_ns, ts.t_first_slice_dec_done_ns),
            assembler_queue_us: ns_delta_to_us(
                ts.t_compositor_start_ns,
                ts.t_last_slice_dec_done_ns,
            ),
            composite_render_us: ns_delta_to_us(
                ts.t_composite_present_ns,
                ts.t_compositor_start_ns,
            ),
            vsync_queue_us,
            e2e_total_us: input_to_present_us.saturating_add(vsync_queue_us),
        }
    }
}

/// Aggregated server-side encode timings and byte counts for one frame across
/// all slices. Frames are identified by `frame_index`; `target_timestamp_ns`
/// may repeat across distinct frames.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ServerFrameEncodeRecord {
    pub frame_index: u64,
    pub target_timestamp_ns: u64,
    pub slice_count: u8,
    pub expected_mask: u32,
    pub encoded_mask: u32,
    pub idr_sent_mask: u32,
    pub game_time_us: u32,
    pub server_compositor_us: u32,
    pub t_frame_submit_ns: u64,
    pub t_first_slice_enc_done_ns: Option<u64>,
    pub t_last_slice_enc_done_ns: Option<u64>,
    pub total_bytes: u32,
    pub slice_bytes: [u32; MAX_SLICES],
    pub slice_enc_us: [u32; MAX_SLICES],
}

impl ServerFrameEncodeRecord {
    /// Creates an empty in-flight record when a frame is submitted to the slice
    /// encoder pool.
    #[must_use]
    pub fn new(
        frame_index: u64,
        target_timestamp_ns: u64,
        slice_count: u8,
        t_frame_submit_ns: u64,
        game_time_us: u32,
        server_compositor_us: u32,
    ) -> Self {
        let clamped_count = usize::from(slice_count).clamp(1, MAX_SLICES) as u8;
        Self {
            frame_index,
            target_timestamp_ns,
            slice_count: clamped_count,
            expected_mask: active_slice_mask(clamped_count),
            encoded_mask: 0,
            idr_sent_mask: 0,
            game_time_us,
            server_compositor_us,
            t_frame_submit_ns,
            t_first_slice_enc_done_ns: None,
            t_last_slice_enc_done_ns: None,
            total_bytes: 0,
            slice_bytes: [0; MAX_SLICES],
            slice_enc_us: [0; MAX_SLICES],
        }
    }

    /// Returns `true` when every active slice for this frame has reported
    /// encode completion.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.encoded_mask == self.expected_mask
    }

    /// Time from frame submit until the first slice finished encoding (us).
    #[must_use]
    pub fn server_first_slice_enc_us(&self) -> u32 {
        self.t_first_slice_enc_done_ns
            .map_or(0, |first| ns_delta_to_us(first, self.t_frame_submit_ns))
    }

    /// Time from frame submit until the last slice finished encoding (us).
    #[must_use]
    pub fn server_total_enc_us(&self) -> u32 {
        self.t_last_slice_enc_done_ns
            .map_or(0, |last| ns_delta_to_us(last, self.t_frame_submit_ns))
    }

    /// Server-side stagger between first and last slice encode completion (us).
    #[must_use]
    pub fn server_enc_tail_us(&self) -> u32 {
        match (
            self.t_first_slice_enc_done_ns,
            self.t_last_slice_enc_done_ns,
        ) {
            (Some(first), Some(last)) => ns_delta_to_us(last, first),
            _ => 0,
        }
    }
}

/// Bounded per-timestamp server encode accumulator.
///
/// Aggregates per-slice NAL byte counts and encode timestamps into a single
/// frame record before handing it to ALVR's `BitrateManager` and telemetry
/// joiner, preventing per-slice byte overwrites and duplicate timestamp pops.
#[derive(Clone, Debug)]
pub struct ServerFrameEncodeAccumulator {
    slice_count: u8,
    ring_capacity: usize,
    history_capacity: usize,
    in_flight: VecDeque<ServerFrameEncodeRecord>,
    completed_history: VecDeque<ServerFrameEncodeRecord>,
}

impl ServerFrameEncodeAccumulator {
    /// Creates an accumulator with default ring (`8`) and history (`64`) capacities.
    #[must_use]
    pub fn new(slice_count: u8) -> Self {
        Self::with_capacities(
            slice_count,
            SERVER_ENCODE_RING_CAPACITY,
            SERVER_HISTORY_CAPACITY,
        )
    }

    /// Creates an accumulator with explicit bounded ring and history capacities.
    #[must_use]
    pub fn with_capacities(slice_count: u8, ring_capacity: usize, history_capacity: usize) -> Self {
        let clamped_count = usize::from(slice_count).clamp(1, MAX_SLICES) as u8;
        let ring_cap = ring_capacity.max(1);
        let history_cap = history_capacity.max(1);
        Self {
            slice_count: clamped_count,
            ring_capacity: ring_cap,
            history_capacity: history_cap,
            in_flight: VecDeque::with_capacity(ring_cap),
            completed_history: VecDeque::with_capacity(history_cap),
        }
    }

    /// Registers a frame at `t_frame_submit_ns`.
    ///
    /// Idempotent per `frame_index`; repeated calls for the same frame (one per
    /// slice NAL) keep the first submit baseline. If the in-flight ring is full,
    /// the oldest incomplete record is evicted and returned (and archived in
    /// history) so callers can flush its accumulated bytes into `BitrateManager`
    /// without silent loss.
    pub fn begin_frame(
        &mut self,
        frame_index: u64,
        target_timestamp_ns: u64,
        t_frame_submit_ns: u64,
        game_time_us: u32,
        server_compositor_us: u32,
    ) -> Option<ServerFrameEncodeRecord> {
        if self.find_record_by_frame_index(frame_index).is_some() {
            return None;
        }

        let evicted = if self.in_flight.len() >= self.ring_capacity {
            let old = self.in_flight.pop_front();
            if let Some(record) = &old {
                self.push_history(record.clone());
            }
            old
        } else {
            None
        };

        self.in_flight.push_back(ServerFrameEncodeRecord::new(
            frame_index,
            target_timestamp_ns,
            self.slice_count,
            t_frame_submit_ns,
            game_time_us,
            server_compositor_us,
        ));

        evicted
    }

    /// Records completion of one slice NAL for `frame_index`.
    ///
    /// Returns `Some(record)` once all `slice_count` slices for that frame
    /// have completed, removing the record from `in_flight` and archiving it in
    /// `completed_history` for later joining with client metrics.
    pub fn record_slice_encoded(
        &mut self,
        frame_index: u64,
        target_timestamp_ns: u64,
        slice_id: u8,
        done_ns: u64,
        bytes: u32,
        is_idr: bool,
    ) -> Option<ServerFrameEncodeRecord> {
        let slice_idx = usize::from(slice_id);
        if slice_idx >= usize::from(self.slice_count) {
            return None;
        }

        let pos = match self
            .in_flight
            .iter()
            .position(|r| r.frame_index == frame_index)
        {
            Some(idx) => idx,
            None => {
                if self.completed_history.iter().any(|r| r.frame_index == frame_index) {
                    return None;
                }
                // Allow slice reporting even if `begin_frame` was skipped; use
                // `done_ns` as submit baseline to keep deltas non-negative.
                let _ = self.begin_frame(frame_index, target_timestamp_ns, done_ns, 0, 0);
                self.in_flight.len() - 1
            }
        };

        let bit = 1u32 << slice_idx;
        let is_complete = {
            let record = &mut self.in_flight[pos];
            if record.target_timestamp_ns != target_timestamp_ns {
                return None;
            }
            if (record.encoded_mask & bit) != 0 {
                // Duplicate slice completion: replace byte count delta cleanly.
                record.total_bytes = record
                    .total_bytes
                    .saturating_sub(record.slice_bytes[slice_idx])
                    .saturating_add(bytes);
            } else {
                record.total_bytes = record.total_bytes.saturating_add(bytes);
                record.encoded_mask |= bit;
            }
            if is_idr {
                record.idr_sent_mask |= bit;
            }
            record.slice_bytes[slice_idx] = bytes;
            record.slice_enc_us[slice_idx] = ns_delta_to_us(done_ns, record.t_frame_submit_ns);

            record.t_first_slice_enc_done_ns = Some(
                record
                    .t_first_slice_enc_done_ns
                    .map_or(done_ns, |prev| prev.min(done_ns)),
            );
            record.t_last_slice_enc_done_ns = Some(
                record
                    .t_last_slice_enc_done_ns
                    .map_or(done_ns, |prev| prev.max(done_ns)),
            );
            record.is_complete()
        };

        if is_complete {
            let completed = self.in_flight.remove(pos)?;
            self.push_history(completed.clone());
            Some(completed)
        } else {
            None
        }
    }

    /// Looks up a frame record by wire `frame_index`, searching completed
    /// history first (newest-to-oldest) and then in-flight slots.
    #[must_use]
    pub fn find_record_by_frame_index(&self, frame_index: u64) -> Option<&ServerFrameEncodeRecord> {
        self.completed_history
            .iter()
            .rev()
            .find(|r| r.frame_index == frame_index)
            .or_else(|| {
                self.in_flight
                    .iter()
                    .rev()
                    .find(|r| r.frame_index == frame_index)
            })
    }

    /// Looks up a frame record by `target_timestamp_ns`, returning `None` when
    /// more than one frame shares that timestamp (legacy packets carry no frame
    /// index, so an ambiguous match must not be guessed).
    #[must_use]
    pub fn find_unique_record_by_timestamp(
        &self,
        target_timestamp_ns: u64,
    ) -> Option<&ServerFrameEncodeRecord> {
        let mut found = None;
        for record in self
            .completed_history
            .iter()
            .chain(self.in_flight.iter())
            .filter(|r| r.target_timestamp_ns == target_timestamp_ns)
        {
            if found.is_some() {
                return None;
            }
            found = Some(record);
        }
        found
    }

    /// Number of currently incomplete in-flight frames.
    #[must_use]
    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    /// Clears all in-flight and archived records (e.g., on stream restart).
    pub fn clear(&mut self) {
        self.in_flight.clear();
        self.completed_history.clear();
    }

    fn push_history(&mut self, record: ServerFrameEncodeRecord) {
        if self.completed_history.len() >= self.history_capacity {
            self.completed_history.pop_front();
        }
        self.completed_history.push_back(record);
    }
}

/// Configuration for causal latency decomposition and tail-slice congestion
/// detection.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct TelemetryConfig {
    /// Blend weight applied to `excess_rx_spread_us` when computing
    /// `congestion_adjusted_network_us` (clamped to `[0.0, 2.0]`, default `1.0`).
    pub congestion_spread_weight: f32,
    /// `excess_rx_spread_us` threshold (us) counted as a congestion spike.
    pub congestion_spike_threshold_us: u32,
    /// Consecutive spike frames required to emit `urgent_bitrate_update = true`.
    pub congestion_spike_frames: u32,
    /// Minimum cooldown (us) between consecutive `urgent_bitrate_update` triggers
    /// (default `250_000` us = 250 ms; `0` disables cooldown suppression).
    pub urgent_bitrate_cooldown_us: u64,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            congestion_spread_weight: DEFAULT_CONGESTION_SPREAD_WEIGHT,
            congestion_spike_threshold_us: DEFAULT_CONGESTION_SPIKE_THRESHOLD_US,
            congestion_spike_frames: DEFAULT_CONGESTION_SPIKE_FRAMES,
            urgent_bitrate_cooldown_us: DEFAULT_URGENT_BITRATE_COOLDOWN_US,
        }
    }
}

/// Detects sustained tail-slice network congestion spikes so `BitrateManager`
/// can trigger an immediate bitrate reduction instead of waiting for ALVR's
/// 1-second update interval, while enforcing a configurable cooldown window
/// (`urgent_bitrate_cooldown_us`) to avoid cascading bitrate drops before the
/// network queue drains.
#[derive(Clone, Debug, Default)]
pub struct SliceCongestionDetector {
    consecutive_spikes: u32,
    last_trigger_us: Option<u64>,
}

impl SliceCongestionDetector {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            consecutive_spikes: 0,
            last_trigger_us: None,
        }
    }

    /// Observes one frame's `excess_rx_spread_us` at monotonic timestamp `now_us`
    /// and returns `true` when sustained congestion warrants an urgent bitrate
    /// controller update outside the cooldown window.
    ///
    /// Uses saturating subtraction on `now_us` so non-monotonic timestamps never
    /// underflow or panic.
    pub fn observe(
        &mut self,
        excess_rx_spread_us: u32,
        now_us: u64,
        config: &TelemetryConfig,
    ) -> bool {
        let required = config.congestion_spike_frames.max(1);
        if excess_rx_spread_us >= config.congestion_spike_threshold_us {
            self.consecutive_spikes = self.consecutive_spikes.saturating_add(1);
            if self.consecutive_spikes >= required {
                let cooldown_elapsed = match self.last_trigger_us {
                    None => true,
                    Some(_) if config.urgent_bitrate_cooldown_us == 0 => true,
                    Some(prev_us) => {
                        now_us.saturating_sub(prev_us) >= config.urgent_bitrate_cooldown_us
                    }
                };
                if cooldown_elapsed {
                    self.consecutive_spikes = 0;
                    self.last_trigger_us = Some(now_us);
                    return true;
                }
            }
        } else {
            self.consecutive_spikes = 0;
        }
        false
    }

    /// Returns the monotonic timestamp (us) of the most recent urgent trigger, if any.
    #[must_use]
    pub const fn last_trigger_us(&self) -> Option<u64> {
        self.last_trigger_us
    }

    /// Returns remaining cooldown duration (us) at `now_us`, or `0` if ready to trigger.
    #[must_use]
    pub const fn cooldown_remaining_us(&self, now_us: u64, config: &TelemetryConfig) -> u64 {
        match self.last_trigger_us {
            None => 0,
            Some(_) if config.urgent_bitrate_cooldown_us == 0 => 0,
            Some(prev_us) => config
                .urgent_bitrate_cooldown_us
                .saturating_sub(now_us.saturating_sub(prev_us)),
        }
    }

    pub fn reset(&mut self) {
        self.consecutive_spikes = 0;
        self.last_trigger_us = None;
    }
}

/// Joined server + client per-frame telemetry record emitted via ALVR events
/// (`ws://127.0.0.1:8082/api/events`) and optional CSV export.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct SliceFrameTelemetry {
    #[serde(default)]
    pub frame_index: u64,
    pub target_timestamp_ns: u64,
    pub slice_count: u8,
    pub total_bytes: u32,
    pub encoded_mask: u32,
    pub idr_sent_mask: u32,
    pub rx_mask: u32,
    pub decoded_mask: u32,
    pub carried_over_mask: u32,
    pub idr_requested_mask: u32,
    pub game_time_us: u32,
    pub server_compositor_us: u32,
    /// `t_first_slice_enc_done - t_frame_submit` (us).
    pub server_first_slice_enc_us: u32,
    /// `t_last_slice_enc_done - t_frame_submit` (us).
    pub server_total_enc_us: u32,
    /// `t_last_slice_enc_done - t_first_slice_enc_done` (us).
    pub server_enc_tail_us: u32,
    /// `t_last_slice_rx - t_first_slice_rx` (us).
    pub rx_spread_us: u32,
    /// `rx_spread_us.saturating_sub(server_enc_tail_us)` — extra arrival spread
    /// introduced by network congestion beyond server encoding stagger (us).
    pub excess_rx_spread_us: u32,
    /// `t_last_slice_dec_done - t_first_slice_rx` (us).
    pub client_full_dec_span_us: u32,
    /// `t_last_slice_dec_done - t_last_slice_rx` (us).
    pub client_tail_dec_us: u32,
    /// `t_last_slice_dec_done - t_first_slice_dec_done` (us).
    pub dec_skew_us: u32,
    pub assembler_queue_us: u32,
    pub composite_render_us: u32,
    pub vsync_queue_us: u32,
    /// Causal non-overlapping base network latency (tracking RTT + Slice 0
    /// transit) computed without double-counting encode/decode overlap (us).
    pub effective_network_us: u32,
    /// Tail-slice congestion-adjusted network latency fed to `BitrateManager`:
    /// `effective_network_us + round(excess_rx_spread_us * weight)` (us).
    pub congestion_adjusted_network_us: u32,
    /// Hardware decode duration stripped of excess network arrival spread:
    /// `client_full_dec_span_us.saturating_sub(excess_rx_spread_us)` (us).
    pub effective_decoder_latency_us: u32,
    /// Server encode stagger hidden by pipelined transmission/decode (us).
    pub pipeline_overlap_saved_us: u32,
    /// End-to-end motion-to-photon pipeline latency (us).
    pub e2e_total_us: u32,
    /// Hints that `BitrateManager` should bypass its 1-second update timer and
    /// immediately recompute bitrate due to sustained tail-slice congestion.
    pub urgent_bitrate_update: bool,
    pub slice_bytes: [u32; MAX_SLICES],
    pub slice_enc_us: [u32; MAX_SLICES],
}

impl SliceFrameTelemetry {
    /// Joins server encode telemetry with client-reported metrics using the
    /// clock-domain-safe, non-overlapping causal latency decomposition.
    #[must_use]
    pub fn compose(
        server: &ServerFrameEncodeRecord,
        client: &SliceClientFrameMetrics,
        config: &TelemetryConfig,
        urgent_bitrate_update: bool,
    ) -> Self {
        let server_first_slice_enc_us = server.server_first_slice_enc_us();
        let server_total_enc_us = server.server_total_enc_us();
        let server_enc_tail_us = server.server_enc_tail_us();

        let rx_spread_us = client.rx_spread_us;
        let excess_rx_spread_us = rx_spread_us.saturating_sub(server_enc_tail_us);

        let non_network_us = server
            .game_time_us
            .saturating_add(server.server_compositor_us)
            .saturating_add(server_first_slice_enc_us)
            .saturating_add(client.full_dec_span_us)
            .saturating_add(client.assembler_queue_us)
            .saturating_add(client.composite_render_us)
            .saturating_add(client.vsync_queue_us);

        let effective_network_us = client.e2e_total_us.saturating_sub(non_network_us);

        let weight = config.congestion_spread_weight.clamp(0.0, 2.0);
        let weighted_excess = ((f64::from(excess_rx_spread_us)) * f64::from(weight)).round();
        let weighted_excess_us = if weighted_excess >= f64::from(u32::MAX) {
            u32::MAX
        } else if weighted_excess <= 0.0 {
            0
        } else {
            weighted_excess as u32
        };

        let congestion_adjusted_network_us =
            effective_network_us.saturating_add(weighted_excess_us);
        let effective_decoder_latency_us =
            client.full_dec_span_us.saturating_sub(excess_rx_spread_us);
        let pipeline_overlap_saved_us = server_enc_tail_us.saturating_sub(excess_rx_spread_us);

        Self {
            frame_index: server.frame_index,
            target_timestamp_ns: server.target_timestamp_ns,
            slice_count: server.slice_count,
            total_bytes: server.total_bytes,
            encoded_mask: server.encoded_mask,
            idr_sent_mask: server.idr_sent_mask,
            rx_mask: client.rx_mask,
            decoded_mask: client.decoded_mask,
            carried_over_mask: client.carried_over_mask,
            idr_requested_mask: client.idr_requested_mask,
            game_time_us: server.game_time_us,
            server_compositor_us: server.server_compositor_us,
            server_first_slice_enc_us,
            server_total_enc_us,
            server_enc_tail_us,
            rx_spread_us,
            excess_rx_spread_us,
            client_full_dec_span_us: client.full_dec_span_us,
            client_tail_dec_us: client.tail_dec_us,
            dec_skew_us: client.dec_skew_us,
            assembler_queue_us: client.assembler_queue_us,
            composite_render_us: client.composite_render_us,
            vsync_queue_us: client.vsync_queue_us,
            effective_network_us,
            congestion_adjusted_network_us,
            effective_decoder_latency_us,
            pipeline_overlap_saved_us,
            e2e_total_us: client.e2e_total_us,
            urgent_bitrate_update,
            slice_bytes: server.slice_bytes,
            slice_enc_us: server.slice_enc_us,
        }
    }

    /// CSV column header matching [`SliceFrameTelemetry::to_csv_row`].
    #[must_use]
    pub const fn csv_header() -> &'static str {
        "target_timestamp_ns,slice_count,total_bytes,encoded_mask,idr_sent_mask,\
rx_mask,decoded_mask,carried_over_mask,idr_requested_mask,\
game_time_us,server_compositor_us,server_first_slice_enc_us,server_total_enc_us,\
server_enc_tail_us,rx_spread_us,excess_rx_spread_us,client_full_dec_span_us,\
client_tail_dec_us,dec_skew_us,assembler_queue_us,composite_render_us,\
vsync_queue_us,effective_network_us,congestion_adjusted_network_us,\
effective_decoder_latency_us,pipeline_overlap_saved_us,e2e_total_us,\
urgent_bitrate_update,\
s0_bytes,s1_bytes,s2_bytes,s3_bytes,s4_bytes,s5_bytes,s6_bytes,s7_bytes,\
s0_enc_us,s1_enc_us,s2_enc_us,s3_enc_us,s4_enc_us,s5_enc_us,s6_enc_us,s7_enc_us,frame_index"
    }

    /// Formats this telemetry sample as a single CSV line (without trailing newline).
    #[must_use]
    pub fn to_csv_row(&self) -> String {
        let b = &self.slice_bytes;
        let e = &self.slice_enc_us;
        format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},\
{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.target_timestamp_ns,
            self.slice_count,
            self.total_bytes,
            self.encoded_mask,
            self.idr_sent_mask,
            self.rx_mask,
            self.decoded_mask,
            self.carried_over_mask,
            self.idr_requested_mask,
            self.game_time_us,
            self.server_compositor_us,
            self.server_first_slice_enc_us,
            self.server_total_enc_us,
            self.server_enc_tail_us,
            self.rx_spread_us,
            self.excess_rx_spread_us,
            self.client_full_dec_span_us,
            self.client_tail_dec_us,
            self.dec_skew_us,
            self.assembler_queue_us,
            self.composite_render_us,
            self.vsync_queue_us,
            self.effective_network_us,
            self.congestion_adjusted_network_us,
            self.effective_decoder_latency_us,
            self.pipeline_overlap_saved_us,
            self.e2e_total_us,
            u8::from(self.urgent_bitrate_update),
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
            b[5],
            b[6],
            b[7],
            e[0],
            e[1],
            e[2],
            e[3],
            e[4],
            e[5],
            e[6],
            e[7],
            self.frame_index,
        )
    }
}

/// Stateful server-side telemetry joiner combining
/// [`ServerFrameEncodeAccumulator`] with [`SliceCongestionDetector`].
#[derive(Clone, Debug)]
pub struct SliceTelemetryJoiner {
    accumulator: ServerFrameEncodeAccumulator,
    congestion: SliceCongestionDetector,
    config: TelemetryConfig,
}

impl SliceTelemetryJoiner {
    #[must_use]
    pub fn new(slice_count: u8, config: TelemetryConfig) -> Self {
        Self {
            accumulator: ServerFrameEncodeAccumulator::new(slice_count),
            congestion: SliceCongestionDetector::new(),
            config,
        }
    }

    pub fn begin_frame(
        &mut self,
        frame_index: u64,
        target_timestamp_ns: u64,
        t_frame_submit_ns: u64,
        game_time_us: u32,
        server_compositor_us: u32,
    ) -> Option<ServerFrameEncodeRecord> {
        self.accumulator.begin_frame(
            frame_index,
            target_timestamp_ns,
            t_frame_submit_ns,
            game_time_us,
            server_compositor_us,
        )
    }

    pub fn record_slice_encoded(
        &mut self,
        frame_index: u64,
        target_timestamp_ns: u64,
        slice_id: u8,
        done_ns: u64,
        bytes: u32,
        is_idr: bool,
    ) -> Option<ServerFrameEncodeRecord> {
        self.accumulator.record_slice_encoded(
            frame_index,
            target_timestamp_ns,
            slice_id,
            done_ns,
            bytes,
            is_idr,
        )
    }

    /// Joins an incoming client metrics packet with the matching server encode
    /// record at monotonic server timestamp `now_us` and updates congestion
    /// spike and cooldown state.
    ///
    /// `frame_index` comes from the packet's optional raw trailer. Legacy
    /// packets (`None`) join by `target_timestamp_ns` only when exactly one
    /// server frame owns that timestamp. A packet whose frame index resolves to
    /// a record with a different target timestamp is rejected.
    pub fn join_client_metrics(
        &mut self,
        client: &SliceClientFrameMetrics,
        frame_index: Option<u64>,
        now_us: u64,
    ) -> Option<SliceFrameTelemetry> {
        let server = match frame_index {
            Some(frame_index) => {
                let record = self.accumulator.find_record_by_frame_index(frame_index)?;
                if record.target_timestamp_ns != client.target_timestamp_ns {
                    return None;
                }
                record
            }
            None => self
                .accumulator
                .find_unique_record_by_timestamp(client.target_timestamp_ns)?,
        };
        let excess_rx_spread_us = client
            .rx_spread_us
            .saturating_sub(server.server_enc_tail_us());
        let urgent = self
            .congestion
            .observe(excess_rx_spread_us, now_us, &self.config);
        Some(SliceFrameTelemetry::compose(
            server,
            client,
            &self.config,
            urgent,
        ))
    }

    #[must_use]
    pub const fn congestion_detector(&self) -> &SliceCongestionDetector {
        &self.congestion
    }

    #[must_use]
    pub fn accumulator(&self) -> &ServerFrameEncodeAccumulator {
        &self.accumulator
    }

    pub fn clear(&mut self) {
        self.accumulator.clear();
        self.congestion.reset();
    }
}
