// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

use alvr_slice_stream::{
    AssemblerConfig, AssemblerError, AssemblerEvent, SliceAssemblyPolicy, SliceFrameAssembler,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct TrackedBuffer {
    slice_id: u8,
    timestamp_ns: u64,
    seq: u64,
    per_slice_live: Arc<AtomicUsize>,
    total_live: Arc<AtomicUsize>,
}

impl TrackedBuffer {
    fn new(
        slice_id: u8,
        timestamp_ns: u64,
        seq: u64,
        per_slice_live: &Arc<AtomicUsize>,
        total_live: &Arc<AtomicUsize>,
    ) -> Self {
        per_slice_live.fetch_add(1, Ordering::SeqCst);
        total_live.fetch_add(1, Ordering::SeqCst);
        Self {
            slice_id,
            timestamp_ns,
            seq,
            per_slice_live: Arc::clone(per_slice_live),
            total_live: Arc::clone(total_live),
        }
    }
}

impl Drop for TrackedBuffer {
    fn drop(&mut self) {
        self.per_slice_live.fetch_sub(1, Ordering::SeqCst);
        self.total_live.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockPool {
    per_slice_live: Vec<Arc<AtomicUsize>>,
    total_live: Arc<AtomicUsize>,
    next_seq: u64,
}

impl MockPool {
    fn new(slice_count: u8) -> Self {
        Self {
            per_slice_live: (0..slice_count)
                .map(|_| Arc::new(AtomicUsize::new(0)))
                .collect(),
            total_live: Arc::new(AtomicUsize::new(0)),
            next_seq: 1,
        }
    }

    fn alloc(&mut self, slice_id: u8, timestamp_ns: u64) -> TrackedBuffer {
        let seq = self.next_seq;
        self.next_seq += 1;
        let idx = usize::from(slice_id);
        let counter = self
            .per_slice_live
            .get(idx)
            .cloned()
            .unwrap_or_else(|| Arc::new(AtomicUsize::new(0)));
        TrackedBuffer::new(slice_id, timestamp_ns, seq, &counter, &self.total_live)
    }

    fn live_for(&self, slice_id: u8) -> usize {
        self.per_slice_live[usize::from(slice_id)].load(Ordering::SeqCst)
    }

    fn total_live(&self) -> usize {
        self.total_live.load(Ordering::SeqCst)
    }
}

fn permutations(items: &[u8]) -> Vec<Vec<u8>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut result = Vec::new();
    for (i, &item) in items.iter().enumerate() {
        let mut rest = items.to_vec();
        rest.remove(i);
        for mut perm in permutations(&rest) {
            perm.insert(0, item);
            result.push(perm);
        }
    }
    result
}

#[test]
fn config_validates_bounds_and_anti_deadlock_headroom() {
    assert_eq!(
        AssemblerConfig::new(0).validate(),
        Err(AssemblerError::InvalidSliceCount(0))
    );
    assert_eq!(
        AssemblerConfig::new(9).validate(),
        Err(AssemblerError::InvalidSliceCount(9))
    );

    let mut bad_window = AssemblerConfig::new(2);
    bad_window.window_slots = 0;
    assert_eq!(
        bad_window.validate(),
        Err(AssemblerError::InvalidWindowSlots(0))
    );

    // window_slots(3) + active(1) = 4; requires max_reader_images >= 6 (4 + 2 headroom).
    let mut bad_headroom = AssemblerConfig::new(2);
    bad_headroom.window_slots = 3;
    bad_headroom.max_reader_images = 5;
    assert_eq!(
        bad_headroom.validate(),
        Err(AssemblerError::InsufficientReaderHeadroom {
            window_slots: 3,
            max_reader_images: 5,
            required_min_images: 6,
        })
    );

    let mut exact_headroom = AssemblerConfig::new(4);
    exact_headroom.window_slots = 3;
    exact_headroom.max_reader_images = 6;
    assert!(exact_headroom.validate().is_ok());
}

#[test]
fn in_order_and_all_permutations_n2_n4_and_shuffled_n8() {
    for n in [2u8, 4u8] {
        let ids: Vec<u8> = (0..n).collect();
        let perms = permutations(&ids);
        let mut pool = MockPool::new(n);
        let mut asm = SliceFrameAssembler::new(AssemblerConfig::new(n)).unwrap();

        for (frame_idx, order) in perms.iter().enumerate() {
            let ts = (frame_idx as u64 + 1) * 11_111_111;
            let mut now = ts;
            let mut completed_count = 0;

            for (pos, &slice_id) in order.iter().enumerate() {
                now += 200_000;
                let outcome = asm.push_slice(slice_id, ts, ts, now, pool.alloc(slice_id, ts));
                if pos + 1 < order.len() {
                    assert_eq!(outcome.completed_frame_index, None);
                } else {
                    assert_eq!(outcome.completed_frame_index, Some(ts));
                    completed_count += 1;
                }
            }
            assert_eq!(completed_count, 1);

            let frame = asm.try_take_ready(now + 100_000).expect("complete frame");
            assert_eq!(frame.frame_index, ts);
            assert_eq!(frame.timestamp_ns, ts);
            assert!(frame.is_complete);
            assert!(!frame.is_carryover_partial);
            assert_eq!(frame.present_mask, (1u32 << n) - 1);
            assert_eq!(frame.missing_mask(), 0);
            for s in 0..n {
                let buf = frame.slice(s).expect("slice present");
                assert_eq!(buf.slice_id, s);
                assert_eq!(buf.timestamp_ns, ts);
            }
            drop(frame);
            assert_eq!(pool.total_live(), 0);
        }
    }

    // Deterministic shuffled arrivals for N = 8.
    let n = 8u8;
    let mut pool = MockPool::new(n);
    let mut asm = SliceFrameAssembler::new(AssemblerConfig::new(n)).unwrap();
    let orders: [[u8; 8]; 4] = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [7, 6, 5, 4, 3, 2, 1, 0],
        [3, 7, 0, 5, 2, 6, 1, 4],
        [4, 2, 7, 1, 6, 0, 5, 3],
    ];
    for (i, order) in orders.iter().enumerate() {
        let ts = (i as u64 + 1) * 8_333_333;
        for (k, &s) in order.iter().enumerate() {
            let out = asm.push_slice(s, ts, ts, ts + (k as u64) * 50_000, pool.alloc(s, ts));
            if k + 1 == 8 {
                assert_eq!(out.completed_frame_index, Some(ts));
            } else {
                assert_eq!(out.completed_frame_index, None);
            }
        }
        let frame = asm.try_take_ready(ts + 500_000).unwrap();
        assert_eq!(frame.frame_index, ts);
        assert_eq!(frame.present_mask, 0xFF);
        drop(frame);
        assert_eq!(pool.total_live(), 0);
    }
}

#[test]
fn single_slice_drop_strict_atomic_never_mixes_frames() {
    let mut pool = MockPool::new(4);
    let mut asm = SliceFrameAssembler::new(AssemblerConfig::new(4)).unwrap();

    // T1 arrives missing slice 2.
    let t1 = 10_000_000u64;
    for s in [0u8, 1, 3] {
        let out = asm.push_slice(s, t1, t1, t1 + 100_000, pool.alloc(s, t1));
        assert_eq!(out.completed_frame_index, None);
    }
    assert_eq!(pool.total_live(), 3);
    assert!(asm.try_take_ready(t1 + 1_000_000).is_none());

    // T2 arrives complete: T1 must be immediately pruned and all 3 T1 buffers released.
    let t2 = 20_000_000u64;
    for s in 0..4u8 {
        let out = asm.push_slice(s, t2, t2, t2 + 100_000, pool.alloc(s, t2));
        if s == 3 {
            assert_eq!(out.completed_frame_index, Some(t2));
            assert!(out.events.contains(&AssemblerEvent::FrameCompleted {
                frame_index: t2,
                timestamp_ns: t2,
                pruned_older_slots: 1,
            }));
        }
    }
    assert_eq!(pool.total_live(), 4);

    let frame = asm.try_take_ready(t2 + 200_000).unwrap();
    assert_eq!(frame.frame_index, t2);
    assert_eq!(frame.timestamp_ns, t2);
    for s in 0..4u8 {
        assert_eq!(frame.slice(s).unwrap().timestamp_ns, t2);
    }
    drop(frame);
    assert_eq!(pool.total_live(), 0);
}

#[test]
fn single_slice_drop_partial_carryover_after_grace_polls() {
    let mut cfg = AssemblerConfig::new(4);
    cfg.policy = SliceAssemblyPolicy::PartialCarryover;
    cfg.carryover_grace_frames = 2;
    cfg.timeout_ns = 50_000_000;

    let mut pool = MockPool::new(4);
    let mut asm = SliceFrameAssembler::new(cfg).unwrap();

    // T0 completes cleanly.
    let t0 = 10_000_000u64;
    for s in 0..4u8 {
        asm.push_slice(s, t0, t0, t0, pool.alloc(s, t0));
    }
    let f0 = asm.try_take_ready(t0 + 100_000).unwrap();
    assert!(f0.is_complete);
    drop(f0);

    // T1 arrives missing slice 2.
    let t1 = 20_000_000u64;
    for s in [0u8, 1, 3] {
        asm.push_slice(s, t1, t1, t1, pool.alloc(s, t1));
    }

    // First 2 missed polls stay within grace window.
    assert!(asm.try_take_ready(t1 + 1_000_000).is_none());
    assert!(asm.try_take_ready(t1 + 2_000_000).is_none());

    // 3rd poll exceeds carryover_grace_frames=2 and yields the partial frame.
    let f1 = asm
        .try_take_ready(t1 + 3_000_000)
        .expect("partial carryover frame");
    assert_eq!(f1.frame_index, t1);
    assert_eq!(f1.timestamp_ns, t1);
    assert!(!f1.is_complete);
    assert!(f1.is_carryover_partial);
    assert_eq!(f1.present_mask, 0b1011);
    assert_eq!(f1.missing_mask(), 1 << 2);
    assert!(f1.slice(2).is_none());
    assert_eq!(asm.stats().partial_carryovers, 1);
    drop(f1);
    assert_eq!(pool.total_live(), 0);
}

#[test]
fn burst_loss_and_clean_recovery() {
    let mut pool = MockPool::new(4);
    let mut asm = SliceFrameAssembler::new(AssemblerConfig::new(4)).unwrap();

    // 5 frames completely dropped (nothing arrives), followed by 3 partial frames.
    let mut now = 100_000_000u64;
    for i in 0..3u64 {
        let ts = now + i * 11_000_000;
        let missing = (i % 4) as u8;
        for s in 0..4u8 {
            if s != missing {
                asm.push_slice(s, ts, ts, ts, pool.alloc(s, ts));
            }
        }
        assert!(asm.try_take_ready(ts + 9_000_000).is_none());
    }
    assert_eq!(pool.total_live(), 0);
    assert!(asm.stats().timeout_evictions >= 3);

    // Recover with 20 complete frames.
    for i in 0..20u64 {
        now += 11_000_000;
        let ts = 200_000_000 + i * 11_000_000;
        for s in [2u8, 0, 3, 1] {
            asm.push_slice(s, ts, ts, now, pool.alloc(s, ts));
        }
        let frame = asm.try_take_ready(now + 100_000).expect("recovered frame");
        assert_eq!(frame.frame_index, ts);
        assert_eq!(frame.timestamp_ns, ts);
        assert!(frame.is_complete);
        drop(frame);
    }
    assert_eq!(pool.total_live(), 0);
    assert_eq!(asm.stats().frames_presented, 20);
}

#[test]
fn mock_clock_timeout_eviction_exact_boundary() {
    let mut cfg = AssemblerConfig::new(2);
    cfg.timeout_ns = 8_000_000;
    let mut pool = MockPool::new(2);
    let mut asm = SliceFrameAssembler::new(cfg).unwrap();

    let ts = 1_000_000u64;
    let arrival = 5_000_000u64;
    asm.push_slice(0, ts, ts, arrival, pool.alloc(0, ts));
    assert_eq!(pool.total_live(), 1);

    // 1 ns before timeout: must remain held.
    let events_before = asm.prune_expired(arrival + cfg.timeout_ns - 1);
    assert!(events_before.is_empty());
    assert_eq!(pool.total_live(), 1);

    // Exactly at timeout: must evict and drop immediately.
    let events_at = asm.prune_expired(arrival + cfg.timeout_ns);
    assert_eq!(
        events_at,
        vec![AssemblerEvent::EvictedTimeout {
            evicted_frame_index: ts,
            evicted_timestamp_ns: ts,
            missing_mask: 1 << 1,
        }]
    );
    assert_eq!(pool.total_live(), 0);
    assert_eq!(asm.stats().timeout_evictions, 1);
}

#[test]
fn imagereader_backpressure_anti_deadlock_10000_starved_arrivals() {
    let cfg = AssemblerConfig::new(2); // window_slots=3, max_reader_images=8 => max held <= 4 < 8
    let max_held_bound = cfg.window_slots + 1;
    assert_eq!(max_held_bound, 4);
    assert!(max_held_bound < cfg.max_reader_images);

    let mut pool = MockPool::new(2);
    let mut asm = SliceFrameAssembler::new(cfg).unwrap();

    // Pin an active complete frame first to test the worst case (active_frame + full window).
    asm.push_slice(0, 1, 1, 1, pool.alloc(0, 1));
    asm.push_slice(1, 1, 1, 1, pool.alloc(1, 1));
    assert!(asm.try_pin_ready(2).is_some());
    assert_eq!(pool.live_for(0), 1);
    assert_eq!(pool.live_for(1), 1);

    // Adversarial starvation: 10,000 arrivals on slice 0 at 120Hz; slice 1 NEVER arrives.
    for i in 1..=10_000u64 {
        let ts = i * 8_333_333;
        let _ = asm.push_slice(0, ts, ts, ts, pool.alloc(0, ts));
        let held_s0 = pool.live_for(0);
        assert!(
            held_s0 <= max_held_bound,
            "anti-deadlock violated at iter {i}: held_s0={held_s0} > {max_held_bound}"
        );
        assert_eq!(held_s0, asm.held_count_for_slice(0));
    }

    assert!(asm.stats().window_overflow_evictions >= 9_990);
    drop(asm);
    assert_eq!(pool.total_live(), 0);
}

#[test]
fn duplicate_replacement_stale_rejection_out_of_range_and_u64_max_safety() {
    let mut pool = MockPool::new(2);
    let mut asm = SliceFrameAssembler::new(AssemblerConfig::new(2)).unwrap();

    // Out-of-range slice ID dropped immediately.
    let oor = asm.push_slice(2, 100, 100, 100, pool.alloc(2, 100));
    assert!(
        oor.events
            .contains(&AssemblerEvent::DroppedOutOfRange { slice_id: 2 })
    );
    assert_eq!(pool.total_live(), 0);

    // Duplicate (frame_index, slice_id) replaces payload and drops the old buffer immediately.
    let ts_dup = 1_000u64;
    let first = pool.alloc(0, ts_dup);
    let first_seq = first.seq;
    asm.push_slice(0, ts_dup, ts_dup, 1_000, first);
    let second = pool.alloc(0, ts_dup);
    let second_seq = second.seq;
    let dup_out = asm.push_slice(0, ts_dup, ts_dup, 1_100, second);
    assert!(dup_out.events.contains(&AssemblerEvent::ReplacedDuplicate {
        frame_index: ts_dup,
        timestamp_ns: ts_dup,
        slice_id: 0,
    }));
    assert_eq!(pool.live_for(0), 1);

    asm.push_slice(1, ts_dup, ts_dup, 1_200, pool.alloc(1, ts_dup));
    let frame = asm.try_take_ready(1_300).unwrap();
    assert_ne!(frame.slice(0).unwrap().seq, first_seq);
    assert_eq!(frame.slice(0).unwrap().seq, second_seq);
    drop(frame);

    // Stale frame index <= last presented rejected and dropped immediately.
    for stale_ts in [0u64, ts_dup - 1, ts_dup] {
        let stale_out = asm.push_slice(0, stale_ts, stale_ts, 2_000, pool.alloc(0, stale_ts));
        assert!(stale_out.events.contains(&AssemblerEvent::DroppedStale {
            frame_index: stale_ts,
            timestamp_ns: stale_ts,
            slice_id: 0,
        }));
    }
    assert_eq!(pool.total_live(), 0);

    // Near u64::MAX timestamp and clock arithmetic must never panic or overflow.
    let ts_near_max = u64::MAX - 10;
    let ts_max = u64::MAX;
    asm.push_slice(0, ts_near_max, ts_near_max, u64::MAX - 5, pool.alloc(0, ts_near_max));
    asm.push_slice(1, ts_near_max, ts_near_max, u64::MAX - 4, pool.alloc(1, ts_near_max));
    let near_frame = asm.try_take_ready(u64::MAX - 3).unwrap();
    assert_eq!(near_frame.frame_index, ts_near_max);
    assert_eq!(near_frame.timestamp_ns, ts_near_max);
    drop(near_frame);

    asm.push_slice(0, ts_max, ts_max, u64::MAX, pool.alloc(0, ts_max));
    asm.push_slice(1, ts_max, ts_max, u64::MAX, pool.alloc(1, ts_max));
    let max_frame = asm.try_take_ready(u64::MAX).unwrap();
    assert_eq!(max_frame.frame_index, ts_max);
    assert_eq!(max_frame.timestamp_ns, ts_max);
    drop(max_frame);
    assert_eq!(pool.total_live(), 0);
}

#[test]
fn ready_frame_count_and_try_pin_latest_ready_drain_backlog_and_release_handles() {
    let mut cfg = AssemblerConfig::new(2);
    cfg.policy = SliceAssemblyPolicy::PartialCarryover;
    cfg.carryover_grace_frames = 0;
    cfg.timeout_ns = 50_000_000;

    let mut pool = MockPool::new(2);
    let mut asm = SliceFrameAssembler::new(cfg).unwrap();
    assert_eq!(asm.ready_frame_count(), 0);

    // T2 completes first (before render thread wakes up).
    let t1 = 10_000_000u64;
    let t2 = 20_000_000u64;
    let t3 = 30_000_000u64;
    asm.push_slice(0, t2, t2, t2, pool.alloc(0, t2));
    assert_eq!(asm.ready_frame_count(), 0);
    asm.push_slice(1, t2, t2, t2 + 100_000, pool.alloc(1, t2));
    assert_eq!(asm.ready_frame_count(), 1);

    // Older T1 finishes out of order before T2 is consumed -> 2 complete frames in window.
    asm.push_slice(0, t1, t1, t2 + 200_000, pool.alloc(0, t1));
    assert_eq!(asm.ready_frame_count(), 1);
    asm.push_slice(1, t1, t1, t2 + 300_000, pool.alloc(1, t1));
    assert_eq!(asm.ready_frame_count(), 2);

    // Newer incomplete T3 starts arriving; must NOT inflate ready_frame_count.
    asm.push_slice(0, t3, t3, t2 + 400_000, pool.alloc(0, t3));
    assert_eq!(asm.ready_frame_count(), 2);
    assert_eq!(asm.window_len(), 3);
    assert_eq!(pool.total_live(), 5);

    // try_pin_latest_ready selects newest complete (T2), immediately drops T1 handles,
    // preserves incomplete future T3, and pins T2 as active_frame.
    let pinned = asm
        .try_pin_latest_ready(t2 + 500_000)
        .expect("latest ready frame");
    assert_eq!(pinned.frame_index, t2);
    assert_eq!(pinned.timestamp_ns, t2);
    assert!(pinned.is_complete);
    assert!(!pinned.is_carryover_partial);
    assert_eq!(pinned.slice(0).unwrap().timestamp_ns, t2);
    assert_eq!(pinned.slice(1).unwrap().timestamp_ns, t2);

    // T1 (2 handles) must be dropped immediately; live = T2 pinned (2) + T3 partial (1) = 3.
    assert_eq!(asm.ready_frame_count(), 0);
    assert_eq!(asm.window_len(), 1);
    assert_eq!(pool.total_live(), 3);
    assert!(pool.live_for(0) <= cfg.window_slots + 1);
    assert!(pool.live_for(1) <= cfg.window_slots + 1);
    assert_eq!(asm.stats().stale_predecessors_pruned, 1);

    // With only incomplete T3 remaining, try_pin_latest_ready releases active T2 and returns None
    // (never emits partial carryover), leaving only T3's single slice handle live.
    assert!(asm.try_pin_latest_ready(t2 + 600_000).is_none());
    assert_eq!(asm.ready_frame_count(), 0);
    assert_eq!(pool.total_live(), 1);

    // Completing T3 makes it immediately selectable via try_pin_latest_ready.
    asm.push_slice(1, t3, t3, t2 + 700_000, pool.alloc(1, t3));
    assert_eq!(asm.ready_frame_count(), 1);
    let pinned_t3 = asm.try_pin_latest_ready(t2 + 800_000).expect("T3 complete");
    assert_eq!(pinned_t3.frame_index, t3);
    assert_eq!(pinned_t3.timestamp_ns, t3);
    assert_eq!(pool.total_live(), 2);

    asm.release_active_frame();
    assert_eq!(pool.total_live(), 0);
}

#[test]
fn partial_carryover_presents_latest_healthy_slice_at_actual_render_deadline() {
    let mut cfg = AssemblerConfig::new(2);
    cfg.policy = SliceAssemblyPolicy::PartialCarryover;
    cfg.timeout_ns = 6_666_666;
    cfg.carryover_grace_frames = 2;
    let mut asm = SliceFrameAssembler::new(cfg).unwrap();

    for frame in 1..=5 {
        let start = frame * 11_111_111;
        asm.push_slice(0, start, start, start, start);
        let ready = asm.try_pin_ready(start + 8_888_888);
        if frame <= 2 {
            assert!(ready.is_none());
        } else {
            let ready = ready.unwrap();
            assert_eq!(ready.frame_index, start);
            assert_eq!(ready.timestamp_ns, start);
            assert_eq!(ready.slice(0), Some(&start));
            assert_eq!(ready.missing_mask(), 0b10);
        }
    }
}

#[test]
fn final_slice_after_assembly_timeout_cannot_complete_a_frame() {
    let mut cfg = AssemblerConfig::new(2);
    cfg.timeout_ns = 6_666_666;
    let mut asm = SliceFrameAssembler::new(cfg).unwrap();
    asm.push_slice(0, 11_111_111, 11_111_111, 0, 0);
    let outcome = asm.push_slice(1, 11_111_111, 11_111_111, 7_500_000, 1);
    assert_eq!(outcome.completed_frame_index, None);
    assert!(asm.try_pin_ready(8_888_888).is_none());
    assert_eq!(asm.window_len(), 0);
}

#[test]
fn repeated_pose_timestamp_does_not_reject_a_new_video_frame() {
    let mut asm = SliceFrameAssembler::new(AssemblerConfig::new(2)).unwrap();
    let pose_ts = 100_000;
    for frame_index in [10, 11] {
        asm.push_slice(0, frame_index, pose_ts, 0, (frame_index, 0));
        asm.push_slice(1, frame_index, pose_ts, 1, (frame_index, 1));
        let frame = asm.try_take_ready(2).expect("two slices of the new frame");
        assert_eq!(frame.frame_index, frame_index);
        assert_eq!(frame.timestamp_ns, pose_ts);
        assert_eq!(frame.slice(0), Some(&(frame_index, 0)));
        assert_eq!(frame.slice(1), Some(&(frame_index, 1)));
    }

    // Ordering follows frame_index, not the repeated pose timestamp: an older index carrying a
    // newer timestamp is still stale once frame 11 has been presented.
    let stale = asm.push_slice(0, 10, pose_ts + 50_000, 3, (10u64, 0));
    assert_eq!(stale.completed_frame_index, None);
    assert!(stale.events.contains(&AssemblerEvent::DroppedStale {
        frame_index: 10,
        timestamp_ns: pose_ts + 50_000,
        slice_id: 0,
    }));
    assert!(asm.try_take_ready(3).is_none());
}

#[test]
fn same_frame_index_duplicate_replaces_then_timeout_rejects_late_slice() {
    let mut cfg = AssemblerConfig::new(2);
    cfg.timeout_ns = 6_666_666;
    let mut asm = SliceFrameAssembler::new(cfg).unwrap();
    let frame_index = 42;
    let ts = 100_000;

    asm.push_slice(0, frame_index, ts, 0, (frame_index, 0));
    let duplicate = asm.push_slice(0, frame_index, ts, 1_000_000, (frame_index, 1));
    assert!(duplicate.events.contains(&AssemblerEvent::ReplacedDuplicate {
        frame_index,
        timestamp_ns: ts,
        slice_id: 0,
    }));

    // A late slice for the same slot may not resurrect a frame older than the timeout.
    let late = asm.push_slice(1, frame_index, ts, 7_000_000, (frame_index, 2));
    assert_eq!(late.completed_frame_index, None);
    assert!(late.events.contains(&AssemblerEvent::DroppedStale {
        frame_index,
        timestamp_ns: ts,
        slice_id: 1,
    }));

    // Even a duplicate of an already-held slice is stale once the slot has timed out.
    let stale_duplicate = asm.push_slice(0, frame_index, ts, 7_100_000, (frame_index, 3));
    assert!(stale_duplicate.events.contains(&AssemblerEvent::DroppedStale {
        frame_index,
        timestamp_ns: ts,
        slice_id: 0,
    }));
    assert!(
        !stale_duplicate
            .events
            .contains(&AssemblerEvent::ReplacedDuplicate {
                frame_index,
                timestamp_ns: ts,
                slice_id: 0,
            })
    );
    assert_eq!(asm.window_len(), 1);

    assert_eq!(
        asm.prune_expired(6_666_666),
        vec![AssemblerEvent::EvictedTimeout {
            evicted_frame_index: frame_index,
            evicted_timestamp_ns: ts,
            missing_mask: 0b10,
        }]
    );
    assert_eq!(asm.window_len(), 0);
    assert!(asm.try_take_ready(7_000_001).is_none());
}

#[test]
fn same_frame_index_timestamp_mismatch_never_replaces_payload() {
    let mut asm = SliceFrameAssembler::new(AssemblerConfig::new(2)).unwrap();
    let frame_index = 7;
    let ts = 11_111_111;

    asm.push_slice(0, frame_index, ts, 0, (frame_index, ts));

    let mismatch = asm.push_slice(1, frame_index, ts + 1, 1, (frame_index, ts + 1));
    assert_eq!(mismatch.completed_frame_index, None);
    assert!(
        mismatch
            .events
            .contains(&AssemblerEvent::DroppedTimestampMismatch {
                frame_index,
                expected_timestamp_ns: ts,
                received_timestamp_ns: ts + 1,
                slice_id: 1,
            })
    );

    // A mismatched duplicate of an already-held slice must not replace its payload.
    let replacement = asm.push_slice(0, frame_index, ts + 2, 2, (frame_index, ts + 2));
    assert!(
        replacement
            .events
            .contains(&AssemblerEvent::DroppedTimestampMismatch {
                frame_index,
                expected_timestamp_ns: ts,
                received_timestamp_ns: ts + 2,
                slice_id: 0,
            })
    );

    let completed = asm.push_slice(1, frame_index, ts, 3, (frame_index, ts));
    assert_eq!(completed.completed_frame_index, Some(frame_index));
    let frame = asm.try_take_ready(4).unwrap();
    assert_eq!(frame.frame_index, frame_index);
    assert_eq!(frame.timestamp_ns, ts);
    assert_eq!(frame.slice(0), Some(&(frame_index, ts)));
    assert_eq!(frame.slice(1), Some(&(frame_index, ts)));
}
