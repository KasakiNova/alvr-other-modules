// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/encoder/idr_handler.cpp) for alvr-slice-stream.
// Copyright (C) 2025 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

use serde::{Deserialize, Serialize};

/// Maximum bitmask width supported by `slice_mask: u32`.
pub const MAX_IDR_MASK_BITS: usize = 32;

/// Default per-slice minimum interval between consecutive IDRs (100 ms, matching stock ALVR).
pub const DEFAULT_MIN_IDR_INTERVAL_US: u64 = 100_000;

/// Cause of a per-slice or global IDR request.
#[repr(u8)]
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdrReason {
    StreamStart = 0,
    PacketLoss = 1,
    DecoderSaturation = 2,
    DecoderMalformed = 3,
    BitrateReconfigure = 4,
    Manual = 5,
}

impl IdrReason {
    /// Returns `true` when the client's reference picture chain for the affected slice(s)
    /// should be treated as corrupted until an IDR is emitted.
    #[must_use]
    pub const fn marks_corrupted(self) -> bool {
        matches!(
            self,
            Self::StreamStart | Self::PacketLoss | Self::DecoderMalformed
        )
    }
}

/// Configuration for [`SliceIdrController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceIdrConfig {
    /// Number of active slices (`1..=32`, typically `1..=8`).
    pub slice_count: u8,
    /// Minimum cooldown interval (microseconds) between two IDRs on the *same* slice.
    pub min_idr_interval_us: u64,
    /// When `true`, suppress sending P-frames for slices currently marked corrupted until
    /// an IDR frame is emitted for that slice (mirrors ALVR `avoid_video_glitching`).
    pub avoid_video_glitching: bool,
}

impl Default for SliceIdrConfig {
    fn default() -> Self {
        Self {
            slice_count: 2,
            min_idr_interval_us: DEFAULT_MIN_IDR_INTERVAL_US,
            avoid_video_glitching: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SliceIdrSlot {
    pending: bool,
    corrupted: bool,
    last_idr_sent_us: Option<u64>,
    last_reason: Option<IdrReason>,
}

/// Computes the valid active bitmask for `slice_count` slices without shift overflow.
#[must_use]
pub const fn active_mask_for_count(slice_count: u8) -> u32 {
    if slice_count == 0 {
        0
    } else if slice_count >= 32 {
        u32::MAX
    } else {
        (1u32 << slice_count) - 1
    }
}

/// Per-slice IDR scheduler and corruption mask tracker.
///
/// Unlike a single global IDR trigger, every slice maintains its own pending flag, independent
/// cooldown timer, and corruption bit so single-slice packet loss never triggers an IDR storm
/// or drops P-frames on healthy sibling slices.
#[derive(Clone, Debug)]
pub struct SliceIdrController {
    config: SliceIdrConfig,
    slots: [SliceIdrSlot; MAX_IDR_MASK_BITS],
}

impl SliceIdrController {
    /// Creates a new controller. Active slices start corrupted and pending an initial IDR.
    #[must_use]
    pub fn new(config: SliceIdrConfig) -> Self {
        let mut ctrl = Self {
            config,
            slots: [SliceIdrSlot::default(); MAX_IDR_MASK_BITS],
        };
        ctrl.on_stream_start();
        ctrl
    }

    /// Returns the bitmask of active slices (`0..slice_count`).
    #[must_use]
    pub const fn active_mask(&self) -> u32 {
        active_mask_for_count(self.config.slice_count)
    }

    /// Returns the configured active slice count.
    #[must_use]
    pub const fn slice_count(&self) -> u8 {
        self.config.slice_count
    }

    /// Resets state for a new streaming session: all active slices require an immediate initial IDR.
    pub fn on_stream_start(&mut self) {
        self.slots = [SliceIdrSlot::default(); MAX_IDR_MASK_BITS];
        let count = (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS);
        for slot in &mut self.slots[..count] {
            slot.pending = true;
            slot.corrupted = true;
            slot.last_idr_sent_us = None;
            slot.last_reason = Some(IdrReason::StreamStart);
        }
    }

    /// Schedules IDRs for all active slices whose bit is set in `slice_mask`.
    ///
    /// Out-of-range bits above `slice_count - 1` are safely masked out. Passing `u32::MAX`
    /// schedules a global IDR across all active slices.
    ///
    /// Returns the effective bitmask of active slices accepted.
    pub fn request_idr(&mut self, slice_mask: u32, reason: IdrReason) -> u32 {
        let effective = slice_mask & self.active_mask();
        let count = (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS);
        let mark_corrupt = reason.marks_corrupted();
        for (i, slot) in self.slots[..count].iter_mut().enumerate() {
            if (effective & (1u32 << i)) != 0 {
                slot.pending = true;
                slot.last_reason = Some(reason);
                if mark_corrupt {
                    slot.corrupted = true;
                }
            }
        }
        effective
    }

    /// Schedules a global IDR across all active slices.
    pub fn request_global_idr(&mut self, reason: IdrReason) -> u32 {
        self.request_idr(u32::MAX, reason)
    }

    /// Marks a single slice as corrupted (e.g. server send queue overflow) and requests its IDR.
    pub fn mark_slice_corrupted(&mut self, slice_id: u8) -> bool {
        let idx = slice_id as usize;
        if idx >= (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS) {
            return false;
        }
        self.slots[idx].corrupted = true;
        self.slots[idx].pending = true;
        self.slots[idx].last_reason = Some(IdrReason::PacketLoss);
        true
    }

    /// Polls which slices are due to encode an IDR at monotonic server timestamp `now_us`.
    ///
    /// Each slice's cooldown (`min_idr_interval_us`) is evaluated independently. Any pending
    /// slice still inside its cooldown remains pending for a future frame without blocking
    /// sibling slices whose cooldowns have elapsed.
    pub fn take_due_idr_mask(&mut self, now_us: u64) -> u32 {
        let count = (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS);
        let mut due_mask = 0u32;

        for (i, slot) in self.slots[..count].iter_mut().enumerate() {
            if !slot.pending {
                continue;
            }
            let cooldown_ok = match slot.last_idr_sent_us {
                None => true,
                Some(prev_us) => now_us.saturating_sub(prev_us) >= self.config.min_idr_interval_us,
            };
            if cooldown_ok {
                due_mask |= 1u32 << i;
                slot.pending = false;
                slot.last_idr_sent_us = Some(now_us);
            }
        }

        due_mask
    }

    /// Notifies the controller that slice `slice_id` finished encoding a frame (`is_idr`).
    ///
    /// Returns `true` if the packet should be transmitted, or `false` if it should be suppressed
    /// because the slice is corrupted and `avoid_video_glitching` is enabled.
    pub fn on_slice_emitted(&mut self, slice_id: u8, is_idr: bool) -> bool {
        let idx = slice_id as usize;
        if idx >= (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS) {
            return false;
        }
        if is_idr {
            self.slots[idx].corrupted = false;
        }
        !self.slots[idx].corrupted || !self.config.avoid_video_glitching
    }

    /// Returns the bitmask of slices currently waiting for an IDR to be dispatched.
    #[must_use]
    pub fn pending_mask(&self) -> u32 {
        let count = (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS);
        let mut mask = 0u32;
        for (i, slot) in self.slots[..count].iter().enumerate() {
            if slot.pending {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    /// Returns the bitmask of slices currently marked corrupted.
    #[must_use]
    pub fn corrupted_mask(&self) -> u32 {
        let count = (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS);
        let mut mask = 0u32;
        for (i, slot) in self.slots[..count].iter().enumerate() {
            if slot.corrupted {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    /// Returns the last recorded [`IdrReason`] for `slice_id`, if any.
    #[must_use]
    pub fn last_reason(&self, slice_id: u8) -> Option<IdrReason> {
        let idx = slice_id as usize;
        if idx >= (self.config.slice_count as usize).min(MAX_IDR_MASK_BITS) {
            return None;
        }
        self.slots[idx].last_reason
    }
}
