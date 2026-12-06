// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/encoder/encoder_settings.cpp) for alvr-slice-stream.
// Copyright (C) 2022 Guillaume Meunier <guillaume.meunier@centraliens.net>
// Copyright (C) 2022 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

use crate::layout::SliceDescriptor;

/// Default lower floor per slice encoder (500 kbps).
pub const DEFAULT_MIN_SLICE_BPS: u64 = 500_000;

/// Default relative bitrate change required before triggering an encoder reconfigure (5%).
pub const DEFAULT_HYSTERESIS_RATIO: f32 = 0.05;

/// Default exponential moving average smoothing factor for per-slice P-frame byte counts.
pub const DEFAULT_EMA_BETA: f32 = 0.10;

/// Default lower weight clamp multiplier (`min_weight = factor / N`).
pub const DEFAULT_MIN_WEIGHT_FACTOR: f32 = 0.5;

/// Default upper weight clamp multiplier (`max_weight = factor / N`).
pub const DEFAULT_MAX_WEIGHT_FACTOR: f32 = 1.6;

/// Configuration for [`BitrateDistributor`].
///
/// Architectural invariant (Revision #5c): because ALVR's foveated rendering (FFR) pass
/// geometrically compresses peripheral regions **before** encoding, post-FFR slice pixel area
/// (`frame_rect.width * frame_rect.height`) already reflects foveation priority. Base weights
/// therefore derive strictly from post-FFR pixel area with no extra static foveation multiplier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BitrateConfig {
    /// Adaptive EMA complexity blend factor in `[0.0, 1.0]`.
    /// `0.0` (default) uses pure post-FFR pixel-area weighting.
    pub ema_alpha: f32,
    /// EMA decay step for per-slice encoded P-frame byte samples in `(0.0, 1.0]`.
    pub ema_beta: f32,
    /// Minimum bitrate floor assigned to any individual slice encoder (bits/s).
    pub min_slice_bps: u64,
    /// Relative change threshold (e.g. `0.05` = 5%) required to flag `should_reconfigure`.
    pub hysteresis_ratio: f32,
    /// Lower clamp factor relative to uniform `1 / N` share (`min_weight = factor / N`).
    pub min_weight_factor: f32,
    /// Upper clamp factor relative to uniform `1 / N` share (`max_weight = factor / N`).
    pub max_weight_factor: f32,
}

impl Default for BitrateConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.0,
            ema_beta: DEFAULT_EMA_BETA,
            min_slice_bps: DEFAULT_MIN_SLICE_BPS,
            hysteresis_ratio: DEFAULT_HYSTERESIS_RATIO,
            min_weight_factor: DEFAULT_MIN_WEIGHT_FACTOR,
            max_weight_factor: DEFAULT_MAX_WEIGHT_FACTOR,
        }
    }
}

/// Bitrate directive produced for one slice encoder on a given frame dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceBitrateAllocation {
    pub slice_id: u8,
    /// Normalized share in `(0.0, 1.0]`; sums to `1.0` across all slices.
    pub weight: f32,
    /// Assigned target bitrate in bits/s (clamped to `>= min_slice_bps`).
    pub target_bps: u64,
    /// `true` if this slice encoder should be reconfigured (initial setup, fps change, or
    /// bitrate delta exceeding `hysteresis_ratio`).
    pub should_reconfigure: bool,
}

/// Distributes a global target bitrate across `N` independent slice encoders.
///
/// Uses post-FFR pixel area as the sole static base weight (no duplicate foveation weighting),
/// optionally blends in per-slice EMA P-frame byte complexity (`ema_alpha`), and applies
/// per-slice hysteresis to prevent NVENC/AMF reconfigure thrashing.
#[derive(Clone, Debug)]
pub struct BitrateDistributor {
    config: BitrateConfig,
    slice_ids: Vec<u8>,
    area_weights: Vec<f64>,
    current_weights: Vec<f32>,
    ema_bytes: Vec<Option<f64>>,
    active_bps: Vec<u64>,
    last_framerate: Option<f32>,
}

impl BitrateDistributor {
    /// Creates a distributor directly from planned [`SliceDescriptor`]s using post-FFR pixel areas.
    #[must_use]
    pub fn from_slices(slices: &[SliceDescriptor], config: BitrateConfig) -> Self {
        let slice_ids: Vec<u8> = slices.iter().map(|s| s.slice_id).collect();
        let areas: Vec<u64> = slices.iter().map(|s| s.frame_rect.area()).collect();
        Self::from_areas(&slice_ids, &areas, config)
    }

    /// Creates a distributor from explicit slice IDs and post-FFR pixel areas.
    #[must_use]
    pub fn from_areas(slice_ids: &[u8], areas: &[u64], config: BitrateConfig) -> Self {
        assert_eq!(
            slice_ids.len(),
            areas.len(),
            "slice_ids and areas length mismatch"
        );
        let n = slice_ids.len();
        let total_area: u64 = areas.iter().copied().sum();

        let area_weights: Vec<f64> = if n == 0 {
            Vec::new()
        } else if total_area == 0 {
            vec![1.0 / (n as f64); n]
        } else {
            areas
                .iter()
                .map(|&a| (a as f64) / (total_area as f64))
                .collect()
        };

        let current_weights = normalize_f32(&area_weights);
        let sanitized = sanitize_config(config);

        Self {
            config: sanitized,
            slice_ids: slice_ids.to_vec(),
            area_weights,
            current_weights,
            ema_bytes: vec![None; n],
            active_bps: vec![0; n],
            last_framerate: None,
        }
    }

    /// Returns the static post-FFR area base weights.
    #[must_use]
    pub fn area_weights(&self) -> &[f64] {
        &self.area_weights
    }

    /// Returns the most recently computed normalized slice weights.
    #[must_use]
    pub fn current_weights(&self) -> &[f32] {
        &self.current_weights
    }

    /// Records the encoded byte count of a completed slice to update the complexity EMA.
    ///
    /// IDR frames are intentionally excluded so keyframe spikes never skew steady-state P-frame
    /// complexity weights.
    pub fn report_slice_bytes(&mut self, slice_id: u8, bytes: usize, is_idr: bool) {
        if is_idr || bytes == 0 {
            return;
        }
        let Some(idx) = self.slice_ids.iter().position(|&id| id == slice_id) else {
            return;
        };
        let sample = bytes as f64;
        let beta = self.config.ema_beta as f64;
        self.ema_bytes[idx] = Some(match self.ema_bytes[idx] {
            Some(prev) => (1.0 - beta) * prev + beta * sample,
            None => sample,
        });
    }

    /// Resets dynamic EMA history and hysteresis state (e.g. on stream restart).
    pub fn reset(&mut self) {
        self.ema_bytes.fill(None);
        self.active_bps.fill(0);
        self.last_framerate = None;
        self.current_weights = normalize_f32(&self.area_weights);
    }

    /// Computes per-slice bitrate targets and reconfigure flags for a global `(total_bps, framerate)`.
    pub fn distribute(&mut self, total_bps: u64, framerate: f32) -> Vec<SliceBitrateAllocation> {
        let n = self.slice_ids.len();
        if n == 0 {
            return Vec::new();
        }

        let blended = self.compute_blended_weights();
        self.current_weights = normalize_f32(&blended);

        let fps_changed = match self.last_framerate {
            Some(prev) if framerate.is_finite() && framerate > 0.0 => (framerate - prev).abs() > 0.01,
            None => true,
            _ => false,
        };
        if framerate.is_finite() && framerate > 0.0 {
            self.last_framerate = Some(framerate);
        }

        let hyst = self.config.hysteresis_ratio as f64;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let weight = self.current_weights[i];
            let raw_bps = ((total_bps as f64) * (weight as f64)).round();
            let raw_u64 = if raw_bps.is_finite() && raw_bps > 0.0 {
                raw_bps as u64
            } else {
                0
            };
            let target_bps = raw_u64.max(self.config.min_slice_bps);

            let prev = self.active_bps[i];
            let bitrate_crossed = if prev == 0 {
                true
            } else {
                let diff = target_bps.abs_diff(prev) as f64;
                (diff / (prev as f64)) > hyst
            };
            let should_reconfigure = fps_changed || bitrate_crossed;
            if should_reconfigure {
                self.active_bps[i] = target_bps;
            }

            out.push(SliceBitrateAllocation {
                slice_id: self.slice_ids[i],
                weight,
                target_bps,
                should_reconfigure,
            });
        }

        out
    }

    fn compute_blended_weights(&self) -> Vec<f64> {
        let n = self.area_weights.len();
        if n <= 1 || self.config.ema_alpha <= 0.0 {
            return self.area_weights.clone();
        }

        // Only engage adaptive EMA blending once every slice has observed at least one P-frame.
        let mut ema_vals = Vec::with_capacity(n);
        let mut ema_sum = 0.0f64;
        for sample in &self.ema_bytes {
            match sample {
                Some(v) if *v > 0.0 => {
                    ema_vals.push(*v);
                    ema_sum += *v;
                }
                _ => return self.area_weights.clone(),
            }
        }
        if ema_sum <= 0.0 {
            return self.area_weights.clone();
        }

        let alpha = self.config.ema_alpha as f64;
        let min_w = (self.config.min_weight_factor as f64) / (n as f64);
        let max_w = (self.config.max_weight_factor as f64) / (n as f64);

        let mut raw = Vec::with_capacity(n);
        let mut sum = 0.0f64;
        for i in 0..n {
            let complexity_share = ema_vals[i] / ema_sum;
            let blended = (1.0 - alpha) * self.area_weights[i] + alpha * complexity_share;
            let clamped = blended.clamp(min_w, max_w);
            raw.push(clamped);
            sum += clamped;
        }

        if sum > 0.0 {
            for w in &mut raw {
                *w /= sum;
            }
        }
        raw
    }
}

fn sanitize_config(mut config: BitrateConfig) -> BitrateConfig {
    config.ema_alpha = if config.ema_alpha.is_finite() {
        config.ema_alpha.clamp(0.0, 1.0)
    } else {
        0.0
    };
    config.ema_beta = if config.ema_beta.is_finite() && config.ema_beta > 0.0 {
        config.ema_beta.clamp(1e-4, 1.0)
    } else {
        DEFAULT_EMA_BETA
    };
    config.hysteresis_ratio = if config.hysteresis_ratio.is_finite() {
        config.hysteresis_ratio.max(0.0)
    } else {
        DEFAULT_HYSTERESIS_RATIO
    };
    let min_f = if config.min_weight_factor.is_finite() {
        config.min_weight_factor.clamp(0.05, 1.0)
    } else {
        DEFAULT_MIN_WEIGHT_FACTOR
    };
    let max_f = if config.max_weight_factor.is_finite() {
        config.max_weight_factor.max(1.0)
    } else {
        DEFAULT_MAX_WEIGHT_FACTOR
    };
    config.min_weight_factor = min_f;
    config.max_weight_factor = max_f;
    config
}

fn normalize_f32(weights: &[f64]) -> Vec<f32> {
    if weights.is_empty() {
        return Vec::new();
    }
    let sum: f64 = weights.iter().copied().sum();
    let mut out: Vec<f32> = if sum > 0.0 {
        weights.iter().map(|&w| (w / sum) as f32).collect()
    } else {
        vec![1.0 / (weights.len() as f32); weights.len()]
    };
    let out_sum: f64 = out.iter().map(|&w| w as f64).sum();
    if let Some(last) = out.last_mut() {
        *last = ((*last as f64) + (1.0 - out_sum)) as f32;
    }
    out
}
