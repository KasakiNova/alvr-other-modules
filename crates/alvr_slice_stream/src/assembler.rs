// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (client/scenes/stream.cpp)
// Copyright (C) 2022 Guillaume Meunier <guillaume.meunier@centraliens.net>
// Copyright (C) 2022 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

use crate::{layout::MAX_SLICES, protocol::SliceAssemblyPolicy};
use std::{collections::BTreeMap, fmt};

/// Default sliding-window depth (distinct `frame_index` slots retained concurrently).
pub const DEFAULT_WINDOW_SLOTS: usize = 3;

/// Default `AImageReader` capacity per slice (`window_slots + active_frame + 2 producer headroom + 2 margin`).
pub const DEFAULT_MAX_READER_IMAGES: usize = 8;

/// Default incomplete-frame assembly timeout (8 ms).
pub const DEFAULT_ASSEMBLY_TIMEOUT_NS: u64 = 8_000_000;

/// Minimum free `AImageReader` slots guaranteed for VPU / BufferQueue headroom at all times.
pub const MIN_READER_PRODUCER_HEADROOM: usize = 2;

/// Configuration for `SliceFrameAssembler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssemblerConfig {
    pub slice_count: u8,
    pub window_slots: usize,
    pub max_reader_images: usize,
    pub timeout_ns: u64,
    pub policy: SliceAssemblyPolicy,
    pub carryover_grace_frames: u32,
}

impl AssemblerConfig {
    #[must_use]
    pub const fn new(slice_count: u8) -> Self {
        Self {
            slice_count,
            window_slots: DEFAULT_WINDOW_SLOTS,
            max_reader_images: DEFAULT_MAX_READER_IMAGES,
            timeout_ns: DEFAULT_ASSEMBLY_TIMEOUT_NS,
            policy: SliceAssemblyPolicy::StrictAtomic,
            carryover_grace_frames: 2,
        }
    }

    /// Validates configuration including the hard anti-deadlock `AImageReader` invariant:
    /// `window_slots + 1 (active_frame) <= max_reader_images - MIN_READER_PRODUCER_HEADROOM`.
    pub fn validate(&self) -> Result<(), AssemblerError> {
        let count = usize::from(self.slice_count);
        if count == 0 || count > MAX_SLICES {
            return Err(AssemblerError::InvalidSliceCount(self.slice_count));
        }
        if self.window_slots == 0 {
            return Err(AssemblerError::InvalidWindowSlots(self.window_slots));
        }
        let max_held_per_slice = self.window_slots.saturating_add(1);
        let allowed_held = self
            .max_reader_images
            .saturating_sub(MIN_READER_PRODUCER_HEADROOM);
        if max_held_per_slice > allowed_held {
            return Err(AssemblerError::InsufficientReaderHeadroom {
                window_slots: self.window_slots,
                max_reader_images: self.max_reader_images,
                required_min_images: max_held_per_slice + MIN_READER_PRODUCER_HEADROOM,
            });
        }
        Ok(())
    }

    #[must_use]
    pub const fn expected_mask(&self) -> u32 {
        (1u32 << self.slice_count) - 1
    }
}

/// Configuration validation errors for `SliceFrameAssembler`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssemblerError {
    InvalidSliceCount(u8),
    InvalidWindowSlots(usize),
    InsufficientReaderHeadroom {
        window_slots: usize,
        max_reader_images: usize,
        required_min_images: usize,
    },
}

impl fmt::Display for AssemblerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSliceCount(n) => {
                write!(f, "slice_count must be in 1..={MAX_SLICES}, got {n}")
            }
            Self::InvalidWindowSlots(w) => {
                write!(f, "window_slots must be >= 1, got {w}")
            }
            Self::InsufficientReaderHeadroom {
                window_slots,
                max_reader_images,
                required_min_images,
            } => write!(
                f,
                "anti-deadlock violation: window_slots={window_slots} requires at least {required_min_images} reader images, got {max_reader_images}"
            ),
        }
    }
}

impl std::error::Error for AssemblerError {}

/// A frame assembled across `slice_count` concurrent hardware decoders, aligned by `frame_index`.
///
/// `timestamp_ns` is the original target timestamp carried by every slice of the frame and is
/// never used for ordering.
#[derive(Debug)]
pub struct AssembledFrame<T> {
    pub frame_index: u64,
    pub timestamp_ns: u64,
    pub slices: Vec<Option<T>>,
    pub present_mask: u32,
    pub expected_mask: u32,
    pub first_arrival_ns: u64,
    pub last_arrival_ns: u64,
    pub is_complete: bool,
    pub is_carryover_partial: bool,
}

impl<T> AssembledFrame<T> {
    #[must_use]
    pub fn slice(&self, slice_id: u8) -> Option<&T> {
        self.slices
            .get(usize::from(slice_id))
            .and_then(Option::as_ref)
    }

    #[must_use]
    pub const fn missing_mask(&self) -> u32 {
        self.expected_mask & !self.present_mask
    }
}

/// Structured state-transition events emitted by `SliceFrameAssembler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssemblerEvent {
    Inserted {
        frame_index: u64,
        timestamp_ns: u64,
        slice_id: u8,
        present_mask: u32,
    },
    FrameCompleted {
        frame_index: u64,
        timestamp_ns: u64,
        pruned_older_slots: usize,
    },
    DroppedStale {
        frame_index: u64,
        timestamp_ns: u64,
        slice_id: u8,
    },
    /// A slice carried a different original timestamp than earlier slices of the same frame.
    /// Its payload was dropped without replacing anything already held for that slot.
    DroppedTimestampMismatch {
        frame_index: u64,
        expected_timestamp_ns: u64,
        received_timestamp_ns: u64,
        slice_id: u8,
    },
    DroppedOutOfRange {
        slice_id: u8,
    },
    ReplacedDuplicate {
        frame_index: u64,
        timestamp_ns: u64,
        slice_id: u8,
    },
    EvictedWindowOverflow {
        evicted_frame_index: u64,
        evicted_timestamp_ns: u64,
        was_complete: bool,
    },
    EvictedTimeout {
        evicted_frame_index: u64,
        evicted_timestamp_ns: u64,
        missing_mask: u32,
    },
}

/// Result returned by `SliceFrameAssembler::push_slice`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushOutcome {
    pub completed_frame_index: Option<u64>,
    pub events: Vec<AssemblerEvent>,
}

/// Monotonic diagnostic counters maintained by `SliceFrameAssembler`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AssemblerStats {
    pub frames_completed: u64,
    pub frames_presented: u64,
    pub partial_carryovers: u64,
    pub stale_slices_dropped: u64,
    pub duplicate_slices_replaced: u64,
    pub window_overflow_evictions: u64,
    pub timeout_evictions: u64,
    pub stale_predecessors_pruned: u64,
}

#[derive(Debug)]
struct PendingFrameSlot<T> {
    timestamp_ns: u64,
    slices: Vec<Option<T>>,
    present_mask: u32,
    first_arrival_ns: u64,
    last_arrival_ns: u64,
    is_complete: bool,
}

impl<T> PendingFrameSlot<T> {
    fn new(slice_count: usize, timestamp_ns: u64, now_ns: u64) -> Self {
        let mut slices = Vec::with_capacity(slice_count);
        slices.resize_with(slice_count, || None);
        Self {
            timestamp_ns,
            slices,
            present_mask: 0,
            first_arrival_ns: now_ns,
            last_arrival_ns: now_ns,
            is_complete: false,
        }
    }

    fn into_assembled(
        self,
        frame_index: u64,
        expected_mask: u32,
        is_carryover_partial: bool,
    ) -> AssembledFrame<T> {
        AssembledFrame {
            frame_index,
            timestamp_ns: self.timestamp_ns,
            slices: self.slices,
            present_mask: self.present_mask,
            expected_mask,
            first_arrival_ns: self.first_arrival_ns,
            last_arrival_ns: self.last_arrival_ns,
            is_complete: self.is_complete,
            is_carryover_partial,
        }
    }
}

/// Platform-agnostic `frame_index`-aligned sliding-window Frame Assembler.
///
/// Guarantees:
/// 1. **Anti-deadlock invariant**: For every slice `s`, the total number of live `T` handles held
///    across `window` and `active_frame` never exceeds `window_slots + 1 <= max_reader_images - 2`.
/// 2. **Zero cross-frame tearing (`StrictAtomic`)**: Only complete frames where every slice shares
///    the exact same `frame_index` are returned; the frame keeps the original `timestamp_ns`.
/// 3. **Immediate resource release**: Rejected, superseded, replaced, timed-out, and pruned slots
///    drop their `T` handles immediately so `AImage`s return to their `AImageReader`s without delay.
pub struct SliceFrameAssembler<T> {
    config: AssemblerConfig,
    expected_mask: u32,
    window: BTreeMap<u64, PendingFrameSlot<T>>,
    active_frame: Option<AssembledFrame<T>>,
    last_presented_frame_index: Option<u64>,
    consecutive_missed_polls: u32,
    stats: AssemblerStats,
}

impl<T> SliceFrameAssembler<T> {
    pub fn new(config: AssemblerConfig) -> Result<Self, AssemblerError> {
        config.validate()?;
        let expected_mask = config.expected_mask();
        Ok(Self {
            config,
            expected_mask,
            window: BTreeMap::new(),
            active_frame: None,
            last_presented_frame_index: None,
            consecutive_missed_polls: 0,
            stats: AssemblerStats::default(),
        })
    }

    #[must_use]
    pub const fn config(&self) -> AssemblerConfig {
        self.config
    }

    #[must_use]
    pub const fn stats(&self) -> AssemblerStats {
        self.stats
    }

    #[must_use]
    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    #[must_use]
    pub const fn last_presented_frame_index(&self) -> Option<u64> {
        self.last_presented_frame_index
    }

    #[must_use]
    pub fn active_frame(&self) -> Option<&AssembledFrame<T>> {
        self.active_frame.as_ref()
    }

    /// Number of currently live `T` handles held by this assembler (window + pinned active frame)
    /// for a given `slice_id`.
    #[must_use]
    pub fn held_count_for_slice(&self, slice_id: u8) -> usize {
        let idx = usize::from(slice_id);
        let in_window = self
            .window
            .values()
            .filter(|slot| slot.slices.get(idx).is_some_and(Option::is_some))
            .count();
        let in_active = usize::from(
            self.active_frame
                .as_ref()
                .and_then(|f| f.slices.get(idx))
                .is_some_and(Option::is_some),
        );
        in_window + in_active
    }

    /// Total live `T` handles across all slices currently retained by this assembler.
    #[must_use]
    pub fn total_held_slices(&self) -> usize {
        let in_window: usize = self
            .window
            .values()
            .map(|slot| slot.slices.iter().filter(|s| s.is_some()).count())
            .sum();
        let in_active = self
            .active_frame
            .as_ref()
            .map_or(0, |f| f.slices.iter().filter(|s| s.is_some()).count());
        in_window + in_active
    }

    /// Inserts a decoded slice handle for `frame_index` into the sliding window.
    ///
    /// `frame_index` drives windowing, ordering, completion and stale rejection. `timestamp_ns` is
    /// the frame's original target timestamp; every slice of one frame must carry the same value.
    /// Stale, mismatched or overflowed handles are dropped immediately before returning.
    pub fn push_slice(
        &mut self,
        slice_id: u8,
        frame_index: u64,
        timestamp_ns: u64,
        now_ns: u64,
        payload: T,
    ) -> PushOutcome {
        let mut events = Vec::new();

        if slice_id >= self.config.slice_count {
            drop(payload);
            events.push(AssemblerEvent::DroppedOutOfRange { slice_id });
            return PushOutcome {
                completed_frame_index: None,
                events,
            };
        }

        // Rule T1: Reject stale slices at or behind the last presented frame index.
        if let Some(last_index) = self.last_presented_frame_index
            && frame_index <= last_index
        {
            drop(payload);
            self.stats.stale_slices_dropped += 1;
            events.push(AssemblerEvent::DroppedStale {
                frame_index,
                timestamp_ns,
                slice_id,
            });
            return PushOutcome {
                completed_frame_index: None,
                events,
            };
        }

        if self.window.get(&frame_index).is_some_and(|slot| {
            !slot.is_complete
                && now_ns.saturating_sub(slot.first_arrival_ns) >= self.config.timeout_ns
        }) {
            drop(payload);
            self.stats.stale_slices_dropped += 1;
            events.push(AssemblerEvent::DroppedStale {
                frame_index,
                timestamp_ns,
                slice_id,
            });
            return PushOutcome {
                completed_frame_index: None,
                events,
            };
        }

        // One frame carries exactly one original target timestamp: never replace a slice whose
        // timestamp disagrees with the slot already assembled for this frame index.
        if let Some(slot) = self.window.get(&frame_index)
            && slot.timestamp_ns != timestamp_ns
        {
            let expected_timestamp_ns = slot.timestamp_ns;
            drop(payload);
            events.push(AssemblerEvent::DroppedTimestampMismatch {
                frame_index,
                expected_timestamp_ns,
                received_timestamp_ns: timestamp_ns,
                slice_id,
            });
            return PushOutcome {
                completed_frame_index: None,
                events,
            };
        }

        // Rule T3: Enforce strict window slot bound before creating a new entry.
        if !self.window.contains_key(&frame_index) {
            if self.window.len() >= self.config.window_slots {
                if let Some(&oldest_index) = self.window.keys().next()
                    && frame_index < oldest_index
                {
                    drop(payload);
                    self.stats.stale_slices_dropped += 1;
                    events.push(AssemblerEvent::DroppedStale {
                        frame_index,
                        timestamp_ns,
                        slice_id,
                    });
                    return PushOutcome {
                        completed_frame_index: None,
                        events,
                    };
                }

                if let Some((evicted_frame_index, evicted_slot)) = self.window.pop_first() {
                    let was_complete = evicted_slot.is_complete;
                    let evicted_timestamp_ns = evicted_slot.timestamp_ns;
                    drop(evicted_slot);
                    self.stats.window_overflow_evictions += 1;
                    events.push(AssemblerEvent::EvictedWindowOverflow {
                        evicted_frame_index,
                        evicted_timestamp_ns,
                        was_complete,
                    });
                }
            }

            self.window.insert(
                frame_index,
                PendingFrameSlot::new(
                    usize::from(self.config.slice_count),
                    timestamp_ns,
                    now_ns,
                ),
            );
        }

        let slice_idx = usize::from(slice_id);
        let slice_bit = 1u32 << slice_id;
        let expected_mask = self.expected_mask;

        let (present_mask, became_complete) = {
            let slot = self.window.get_mut(&frame_index).unwrap();
            let prev = slot.slices[slice_idx].replace(payload);
            if prev.is_some() {
                drop(prev);
                self.stats.duplicate_slices_replaced += 1;
                events.push(AssemblerEvent::ReplacedDuplicate {
                    frame_index,
                    timestamp_ns,
                    slice_id,
                });
            }
            slot.present_mask |= slice_bit;
            slot.last_arrival_ns = slot.last_arrival_ns.max(now_ns);

            let newly_complete = !slot.is_complete && slot.present_mask == expected_mask;
            if newly_complete {
                slot.is_complete = true;
            }
            (slot.present_mask, newly_complete)
        };

        events.push(AssemblerEvent::Inserted {
            frame_index,
            timestamp_ns,
            slice_id,
            present_mask,
        });

        let mut completed_frame_index = None;
        if became_complete {
            completed_frame_index = Some(frame_index);
            self.stats.frames_completed += 1;

            // No predecessor can supersede this complete frame.
            let pruned = self.prune_older_than(frame_index);
            self.stats.stale_predecessors_pruned += pruned as u64;
            events.push(AssemblerEvent::FrameCompleted {
                frame_index,
                timestamp_ns,
                pruned_older_slots: pruned,
            });
        }

        PushOutcome {
            completed_frame_index,
            events,
        }
    }

    /// Evicts incomplete slots whose age exceeds `config.timeout_ns`, returning eviction events.
    pub fn prune_expired(&mut self, now_ns: u64) -> Vec<AssemblerEvent> {
        let timeout_ns = self.config.timeout_ns;
        let expired_keys: Vec<u64> = self
            .window
            .iter()
            .filter_map(|(&frame_index, slot)| {
                (!slot.is_complete && now_ns.saturating_sub(slot.first_arrival_ns) >= timeout_ns)
                    .then_some(frame_index)
            })
            .collect();

        let mut events = Vec::with_capacity(expired_keys.len());
        for frame_index in expired_keys {
            if let Some(slot) = self.window.remove(&frame_index) {
                let missing_mask = self.expected_mask & !slot.present_mask;
                let evicted_timestamp_ns = slot.timestamp_ns;
                drop(slot);
                self.stats.timeout_evictions += 1;
                events.push(AssemblerEvent::EvictedTimeout {
                    evicted_frame_index: frame_index,
                    evicted_timestamp_ns,
                    missing_mask,
                });
            }
        }
        events
    }

    /// Number of complete frames currently ready in the sliding window (excluding `active_frame`).
    pub fn ready_frame_count(&self) -> usize {
        self.window.values().filter(|slot| slot.is_complete).count()
    }

    fn take_newest_complete(&mut self) -> Option<AssembledFrame<T>> {
        let newest_complete_index = self
            .window
            .iter()
            .rev()
            .find(|(_, slot)| slot.is_complete)
            .map(|(&frame_index, _)| frame_index)?;
        let slot = self.window.remove(&newest_complete_index)?;
        let pruned = self.prune_older_than(newest_complete_index);
        self.stats.stale_predecessors_pruned += pruned as u64;
        self.last_presented_frame_index = Some(newest_complete_index);
        self.consecutive_missed_polls = 0;
        self.stats.frames_presented += 1;
        Some(slot.into_assembled(newest_complete_index, self.expected_mask, false))
    }

    /// Takes the next frame ready for rendering (releasing any previously pinned active frame).
    ///
    /// - Under `StrictAtomic`, returns only a complete frame (`present_mask == expected_mask`).
    /// - Under `PartialCarryover`, if no complete frame is available for more than
    ///   `carryover_grace_frames` consecutive polls, returns the newest non-empty partial frame
    ///   (`is_carryover_partial = true`) so healthy slices continue updating during IDR recovery.
    pub fn try_take_ready(&mut self, now_ns: u64) -> Option<AssembledFrame<T>> {
        self.release_active_frame();

        // Prefer the newest complete frame in the window to minimize display latency.
        if let Some(frame) = self.take_newest_complete() {
            return Some(frame);
        }

        self.consecutive_missed_polls = self.consecutive_missed_polls.saturating_add(1);

        if self.config.policy == SliceAssemblyPolicy::PartialCarryover
            && self.consecutive_missed_polls > self.config.carryover_grace_frames
            && let Some((&newest_partial_index, _)) = self
                .window
                .iter()
                .rev()
                .find(|(_, slot)| slot.present_mask != 0)
        {
            let slot = self.window.remove(&newest_partial_index)?;
            let pruned = self.prune_older_than(newest_partial_index);
            self.stats.stale_predecessors_pruned += pruned as u64;
            self.last_presented_frame_index = Some(newest_partial_index);
            self.stats.frames_presented += 1;
            self.stats.partial_carryovers += 1;
            return Some(slot.into_assembled(newest_partial_index, self.expected_mask, true));
        }
        let _ = self.prune_expired(now_ns);

        None
    }

    /// Convenience helper for render-thread pin lifecycle: takes the next ready frame, pins it as
    /// `active_frame` (protecting its handles from eviction during GPU blit), and returns a ref.
    pub fn try_pin_ready(&mut self, now_ns: u64) -> Option<&AssembledFrame<T>> {
        let frame = self.try_take_ready(now_ns)?;
        self.active_frame = Some(frame);
        self.active_frame.as_ref()
    }

    /// Selects the newest complete frame in the sliding window, immediately drops all older slots
    /// (returning their handles to the decoder/reader pool), pins the selected frame as
    /// `active_frame`, and returns a reference to it.
    ///
    /// Returns `None` if no complete frame is currently available (never emits a partial carryover).
    pub fn try_pin_latest_ready(&mut self, now_ns: u64) -> Option<&AssembledFrame<T>> {
        self.release_active_frame();
        let _ = self.prune_expired(now_ns);
        let frame = self.take_newest_complete()?;
        self.active_frame = Some(frame);
        self.active_frame.as_ref()
    }

    /// Releases the currently pinned `active_frame`, dropping its handles back to `AImageReader`.
    pub fn release_active_frame(&mut self) -> Option<AssembledFrame<T>> {
        self.active_frame.take()
    }

    /// Releases all queued and pinned handles immediately (e.g., before `AMediaCodec::stop()`).
    pub fn clear(&mut self) {
        self.active_frame = None;
        self.window.clear();
        self.consecutive_missed_polls = 0;
    }

    fn prune_older_than(&mut self, cutoff_frame_index: u64) -> usize {
        let older_keys: Vec<u64> = self
            .window
            .keys()
            .copied()
            .take_while(|&frame_index| frame_index < cutoff_frame_index)
            .collect();
        let count = older_keys.len();
        for frame_index in older_keys {
            let _ = self.window.remove(&frame_index);
        }
        count
    }
}
