// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/compositor/pacer.cpp) for alvr-slice-stream.
// Copyright (C) 2024 Guillaume Meunier <guillaume.meunier@centraliens.net>
// Copyright (C) 2024 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

//! Bounded, slew-rate-limited VSync phase pacer for `alvr-slice-stream`.
//!
//! Stock ALVR initializes server VSync (`StatisticsManager::last_vsync_time` on Windows,
//! `vsync::GRID` on Linux) to an arbitrary session-start `Instant::now()` and never phase-locks
//! it to the headset's OpenXR VSync cadence. That leaves a random `0..frame_interval` phase offset
//! plus crystal clock drift (~20–50 ppm), inflating client `assembler_queue_us` and OpenXR
//! `vsync_queue_us`.
//!
//! [`SliceVsyncPacer`] uses single-clock-domain client telemetry (`assembler_queue_us`,
//! `vsync_queue_us`, `dec_skew_us`, `excess_rx_spread_us`) to smoothly nudge the server VSync
//! grid within `±max_slew_us` per frame (default `±300 us`) so decoded frames arrive just ahead of
//! the headset's `xrWaitFrame` / compositor latch with a high-percentile jitter safety margin.
//! Because `vsync_queue_us` on standalone OpenXR runtimes includes an irreducible ~1.5–2 frame
//! OS compositor + panel scanout floor, phase error is driven from `assembler_queue_us` (the true
//! idle wait between decode completion and compositor pickup) while tracking the dynamic
//! `vsync_floor_us` and backing off immediately on any late/dropped frame.

use std::collections::VecDeque;

/// Default sliding-window size (~1 second at 90 Hz).
pub const DEFAULT_PACER_WINDOW_SIZE: usize = 90;

/// Default minimum frames collected before emitting non-zero phase adjustments.
pub const DEFAULT_PACER_MIN_WARMUP_SAMPLES: usize = 16;

/// Default base safety margin ahead of client compositor pickup (2.0 ms).
pub const DEFAULT_PACER_BASE_MARGIN_US: u32 = 2_000;

/// Default minimum target safety margin (2.0 ms).
pub const DEFAULT_PACER_MIN_MARGIN_US: u32 = 2_000;

/// Default maximum target safety margin as a fraction of one frame interval (45%).
pub const DEFAULT_PACER_MAX_MARGIN_RATIO: f32 = 0.45;

/// Default phase-error deadband preventing micro-oscillation once locked (0.5 ms).
pub const DEFAULT_PACER_DEADBAND_US: u32 = 500;

/// Default maximum per-frame server VSync phase adjustment (`±300 us`, < 2.7% of a 90 Hz frame).
pub const DEFAULT_PACER_MAX_SLEW_US: u32 = 300;

/// Default proportional damping divisor (matches smooth `d / 10` convergence).
pub const DEFAULT_PACER_DAMPING_DIVISOR: i32 = 10;

/// Default immediate negative phase advance on a late or dropped frame (`-300 us`).
pub const DEFAULT_PACER_LATE_BACKOFF_US: u32 = 300;

/// Minimum supported frame interval (500 Hz safety floor = 2,000 us).
const MIN_FRAME_INTERVAL_US: u32 = 2_000;

/// Configuration for [`SliceVsyncPacer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VsyncPacerConfig {
    /// Nominal display frame interval in microseconds (e.g. `11_111` for 90 Hz, `8_333` for 120 Hz).
    pub frame_interval_us: u32,
    /// Number of recent frames retained in the sliding percentile window.
    pub window_size: usize,
    /// Minimum frames required before emitting phase shifts.
    pub min_warmup_samples: usize,
    /// Base safety margin added on top of arrival jitter (microseconds).
    pub base_margin_us: u32,
    /// Minimum allowed target safety margin (microseconds).
    pub min_margin_us: u32,
    /// Maximum target safety margin as a fraction of `frame_interval_us` in `(0.0, 0.75]`.
    pub max_margin_ratio: f32,
    /// Deadband around `target_margin_us` inside which `phase_shift_us == 0`.
    pub deadband_us: u32,
    /// Maximum absolute phase shift applied on any single frame (microseconds).
    pub max_slew_us: u32,
    /// Damping divisor (`>= 1`) applied to phase error before slew clamping.
    pub damping_divisor: i32,
    /// Immediate negative phase advance (earlier server VSync) when a frame is late or dropped.
    pub late_backoff_us: u32,
}

impl VsyncPacerConfig {
    /// Creates a default pacer configuration for a target refresh rate in Hz.
    #[must_use]
    pub fn for_refresh_rate(refresh_rate_hz: f32) -> Self {
        let hz = if refresh_rate_hz.is_finite() && refresh_rate_hz > 1.0 {
            refresh_rate_hz
        } else {
            90.0
        };
        let frame_interval_us =
            ((1_000_000.0 / f64::from(hz)).round() as u32).max(MIN_FRAME_INTERVAL_US);
        Self {
            frame_interval_us,
            ..Self::default()
        }
    }

    fn effective_frame_interval_us(&self) -> u32 {
        self.frame_interval_us.max(MIN_FRAME_INTERVAL_US)
    }

    fn effective_max_slew_us(&self) -> u32 {
        let interval = self.effective_frame_interval_us();
        self.max_slew_us.min(interval / 4)
    }

    fn effective_max_margin_us(&self) -> u32 {
        let ratio = if self.max_margin_ratio.is_finite() {
            self.max_margin_ratio.clamp(0.05, 0.75)
        } else {
            DEFAULT_PACER_MAX_MARGIN_RATIO
        };
        let max_by_ratio =
            (f64::from(self.effective_frame_interval_us()) * f64::from(ratio)).round() as u32;
        max_by_ratio.max(self.min_margin_us)
    }
}

impl Default for VsyncPacerConfig {
    fn default() -> Self {
        Self {
            frame_interval_us: 11_111, // 90 Hz
            window_size: DEFAULT_PACER_WINDOW_SIZE,
            min_warmup_samples: DEFAULT_PACER_MIN_WARMUP_SAMPLES,
            base_margin_us: DEFAULT_PACER_BASE_MARGIN_US,
            min_margin_us: DEFAULT_PACER_MIN_MARGIN_US,
            max_margin_ratio: DEFAULT_PACER_MAX_MARGIN_RATIO,
            deadband_us: DEFAULT_PACER_DEADBAND_US,
            max_slew_us: DEFAULT_PACER_MAX_SLEW_US,
            damping_divisor: DEFAULT_PACER_DAMPING_DIVISOR,
            late_backoff_us: DEFAULT_PACER_LATE_BACKOFF_US,
        }
    }
}

/// Per-frame client-clock timing sample fed into [`SliceVsyncPacer::observe`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VsyncPacerSample {
    /// Idle wait between last-slice decode completion and client compositor pickup.
    pub assembler_queue_us: u32,
    /// Remaining OpenXR time from frame submit until `predicted_display_time`.
    pub vsync_queue_us: u32,
    /// Inter-slice decode finish spread (`t_last_slice_dec_done - t_first_slice_dec_done`).
    pub dec_skew_us: u32,
    /// Excess network arrival spread beyond server encode stagger.
    pub excess_rx_spread_us: u32,
    /// `true` if a slice was carried over, missing, or missed its render deadline.
    pub frame_dropped_or_late: bool,
}

/// Bounded phase-adjustment output emitted by [`SliceVsyncPacer::observe`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VsyncPacerDecision {
    /// Signed per-frame shift to apply to the server VSync grid in microseconds.
    /// - Positive (`> 0`): delay server VSync slightly later (frames arrived too early).
    /// - Negative (`< 0`): advance server VSync slightly earlier (margin too thin or late frame).
    /// - Zero (`0`): phase-locked within deadband or warming up.
    pub phase_shift_us: i32,
    /// Computed dynamic target `assembler_queue_us` margin (microseconds).
    pub target_margin_us: u32,
    /// Low-tail (p10) `assembler_queue_us` over the active sliding window.
    pub p10_assembler_queue_us: u32,
    /// High-tail (p95) arrival jitter (`dec_skew_us + excess_rx_spread_us`).
    pub p95_jitter_us: u32,
    /// High-tail (p95) OpenXR `vsync_queue_us` over the active sliding window.
    pub p95_vsync_queue_us: u32,
    /// Dynamic observed minimum OpenXR `vsync_queue_us` floor across the sliding window.
    pub vsync_floor_us: u32,
    /// `true` once warmed up and inside the deadband without a late/drop trigger.
    pub locked: bool,
    /// `true` when this decision was an immediate safety backoff triggered by a late/dropped frame.
    pub late_backoff_triggered: bool,
}

/// Cumulative diagnostic counters tracked by [`SliceVsyncPacer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VsyncPacerStats {
    pub observed_frames: u64,
    pub adjustments_applied: u64,
    pub late_backoff_count: u64,
    /// Cumulative applied phase offset wrapped modulo `frame_interval_us` into `[0, interval)`.
    pub wrapped_phase_offset_us: u32,
}

/// Sliding-window, slew-rate-limited server VSync phase pacer.
#[derive(Clone, Debug)]
pub struct SliceVsyncPacer {
    config: VsyncPacerConfig,
    queue_window: VecDeque<u32>,
    jitter_window: VecDeque<u32>,
    vsync_window: VecDeque<u32>,
    stats: VsyncPacerStats,
}

impl SliceVsyncPacer {
    /// Creates a new pacer with the supplied configuration.
    #[must_use]
    pub fn new(mut config: VsyncPacerConfig) -> Self {
        config.frame_interval_us = config.effective_frame_interval_us();
        config.window_size = config.window_size.max(4);
        config.min_warmup_samples = config.min_warmup_samples.clamp(1, config.window_size);
        config.damping_divisor = config.damping_divisor.max(1);

        let cap = config.window_size;
        Self {
            config,
            queue_window: VecDeque::with_capacity(cap),
            jitter_window: VecDeque::with_capacity(cap),
            vsync_window: VecDeque::with_capacity(cap),
            stats: VsyncPacerStats::default(),
        }
    }

    /// Returns the active pacer configuration.
    #[must_use]
    pub const fn config(&self) -> &VsyncPacerConfig {
        &self.config
    }

    /// Returns cumulative pacer statistics.
    #[must_use]
    pub const fn stats(&self) -> VsyncPacerStats {
        self.stats
    }

    /// Updates the display frame interval (e.g. after a headset refresh-rate change) and resets
    /// sliding windows so stale samples from the old cadence do not bias phase calculation.
    pub fn set_frame_interval_us(&mut self, frame_interval_us: u32) {
        self.config.frame_interval_us = frame_interval_us.max(MIN_FRAME_INTERVAL_US);
        self.reset();
    }

    /// Clears all sliding windows while retaining the configuration.
    pub fn reset(&mut self) {
        self.queue_window.clear();
        self.jitter_window.clear();
        self.vsync_window.clear();
        self.stats = VsyncPacerStats::default();
    }

    /// Advances phase on a missed render deadline without adding fabricated latency samples.
    pub fn observe_deadline_miss(&mut self) -> i32 {
        self.stats.observed_frames = self.stats.observed_frames.saturating_add(1);
        self.record_backoff()
    }

    fn record_backoff(&mut self) -> i32 {
        let shift = -(self
            .config
            .late_backoff_us
            .min(self.config.effective_max_slew_us()) as i32);
        if shift != 0 {
            self.record_shift(shift);
            self.stats.late_backoff_count = self.stats.late_backoff_count.saturating_add(1);
        }
        shift
    }

    /// Feeds one completed (or late/dropped) frame telemetry sample and computes the bounded
    /// per-frame server VSync phase shift `phase_shift_us`.
    pub fn observe(&mut self, sample: VsyncPacerSample) -> VsyncPacerDecision {
        self.stats.observed_frames = self.stats.observed_frames.saturating_add(1);

        let jitter_us = sample
            .dec_skew_us
            .saturating_add(sample.excess_rx_spread_us);

        push_bounded(
            &mut self.queue_window,
            sample.assembler_queue_us,
            self.config.window_size,
        );
        push_bounded(&mut self.jitter_window, jitter_us, self.config.window_size);
        push_bounded(
            &mut self.vsync_window,
            sample.vsync_queue_us,
            self.config.window_size,
        );

        let p10_assembler_queue_us = percentile_u32(&self.queue_window, 10, 100);
        let p95_jitter_us = percentile_u32(&self.jitter_window, 95, 100);
        let p95_vsync_queue_us = percentile_u32(&self.vsync_window, 95, 100);
        let vsync_floor_us = self.vsync_window.iter().copied().min().unwrap_or(0);

        let max_margin_us = self.config.effective_max_margin_us();
        let target_margin_us = self
            .config
            .base_margin_us
            .saturating_add(p95_jitter_us / 2)
            .clamp(self.config.min_margin_us, max_margin_us);

        let max_slew = self.config.effective_max_slew_us();

        // Immediate safety backoff on any late/dropped frame so we never starve Quest's compositor.
        if sample.frame_dropped_or_late {
            let phase_shift_us = self.record_backoff();
            return VsyncPacerDecision {
                phase_shift_us,
                target_margin_us,
                p10_assembler_queue_us,
                p95_jitter_us,
                p95_vsync_queue_us,
                vsync_floor_us,
                locked: false,
                late_backoff_triggered: true,
            };
        }

        if self.queue_window.len() < self.config.min_warmup_samples || max_slew == 0 {
            return VsyncPacerDecision {
                phase_shift_us: 0,
                target_margin_us,
                p10_assembler_queue_us,
                p95_jitter_us,
                p95_vsync_queue_us,
                vsync_floor_us,
                locked: false,
                late_backoff_triggered: false,
            };
        }

        let error_us = i64::from(p10_assembler_queue_us) - i64::from(target_margin_us);
        let deadband = i64::from(self.config.deadband_us);

        if error_us.abs() <= deadband {
            return VsyncPacerDecision {
                phase_shift_us: 0,
                target_margin_us,
                p10_assembler_queue_us,
                p95_jitter_us,
                p95_vsync_queue_us,
                vsync_floor_us,
                locked: true,
                late_backoff_triggered: false,
            };
        }

        let damping = i64::from(self.config.damping_divisor.max(1));
        let slew_i64 = i64::from(max_slew);
        let raw_step = error_us / damping;
        let phase_shift_us = if error_us > 0 {
            raw_step.clamp(1, slew_i64) as i32
        } else {
            raw_step.clamp(-slew_i64, -1) as i32
        };

        self.record_shift(phase_shift_us);

        VsyncPacerDecision {
            phase_shift_us,
            target_margin_us,
            p10_assembler_queue_us,
            p95_jitter_us,
            p95_vsync_queue_us,
            vsync_floor_us,
            locked: false,
            late_backoff_triggered: false,
        }
    }

    fn record_shift(&mut self, delta_us: i32) {
        self.stats.adjustments_applied = self.stats.adjustments_applied.saturating_add(1);
        let interval = i64::from(self.config.effective_frame_interval_us());
        let wrapped = (i64::from(self.stats.wrapped_phase_offset_us) + i64::from(delta_us))
            .rem_euclid(interval);
        self.stats.wrapped_phase_offset_us = wrapped as u32;
    }
}

fn push_bounded(buf: &mut VecDeque<u32>, value: u32, max_len: usize) {
    if buf.len() >= max_len {
        buf.pop_front();
    }
    buf.push_back(value);
}

fn percentile_u32(buf: &VecDeque<u32>, num: usize, den: usize) -> u32 {
    if buf.is_empty() {
        return 0;
    }
    let mut sorted: Vec<u32> = buf.iter().copied().collect();
    sorted.sort_unstable();
    let max_idx = sorted.len() - 1;
    let idx = ((max_idx * num) / den).min(max_idx);
    sorted[idx]
}
