// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

use alvr_slice_stream::{
    DEFAULT_PACER_MAX_SLEW_US, SliceVsyncPacer, VsyncPacerConfig, VsyncPacerSample,
};

#[test]
fn warmup_emits_zero_shift_and_tracks_dynamic_vsync_floor() {
    let cfg = VsyncPacerConfig::for_refresh_rate(90.0);
    let mut pacer = SliceVsyncPacer::new(cfg);

    for i in 0..(cfg.min_warmup_samples - 1) {
        let decision = pacer.observe(VsyncPacerSample {
            assembler_queue_us: 8_000,
            vsync_queue_us: 24_000 - (i as u32 * 100),
            dec_skew_us: 600,
            excess_rx_spread_us: 0,
            frame_dropped_or_late: false,
        });
        assert_eq!(decision.phase_shift_us, 0);
        assert!(!decision.locked);
        assert!(!decision.late_backoff_triggered);
    }

    // Warmup completes on min_warmup_samples-th frame: frames arrive 8 ms early -> positive shift.
    let decision = pacer.observe(VsyncPacerSample {
        assembler_queue_us: 8_000,
        vsync_queue_us: 22_000,
        dec_skew_us: 600,
        excess_rx_spread_us: 0,
        frame_dropped_or_late: false,
    });
    assert!(decision.phase_shift_us > 0);
    assert!(decision.phase_shift_us <= DEFAULT_PACER_MAX_SLEW_US as i32);
    assert_eq!(decision.vsync_floor_us, 22_000);
}

#[test]
fn closed_loop_convergence_reduces_early_queue_without_oscillation() {
    // Simulate Quest 3 @ 90 Hz where server VSync starts 8.5 ms too early relative to xrWaitFrame,
    // and OpenXR has an irreducible 18.0 ms compositor+scanout floor.
    let cfg = VsyncPacerConfig::for_refresh_rate(90.0);
    let mut pacer = SliceVsyncPacer::new(cfg);

    let mut simulated_queue_us: i64 = 8_500;
    let mut locked_streak = 0u32;

    for frame in 0..300 {
        let jitter = if frame % 20 == 0 { 1_200 } else { 400 };
        let decision = pacer.observe(VsyncPacerSample {
            assembler_queue_us: simulated_queue_us.max(0) as u32,
            vsync_queue_us: 18_000 + simulated_queue_us.max(0) as u32,
            dec_skew_us: jitter,
            excess_rx_spread_us: 0,
            frame_dropped_or_late: false,
        });

        // Strict slew bound on every single frame.
        assert!(decision.phase_shift_us.abs() <= cfg.max_slew_us as i32);

        // Positive shift delays server VSync -> frames arrive closer to xrWaitFrame -> queue shrinks.
        simulated_queue_us -= i64::from(decision.phase_shift_us);

        if decision.locked {
            locked_streak += 1;
        } else {
            locked_streak = 0;
        }
    }

    // Queue should converge near target_margin (~2.6 ms) and stay stably locked inside deadband.
    assert!(
        (1_500..=3_500).contains(&simulated_queue_us),
        "expected converged assembler_queue_us near target margin, got {simulated_queue_us}"
    );
    assert!(
        locked_streak >= 30,
        "expected stable lock without oscillation, got locked_streak={locked_streak}"
    );
}

#[test]
fn late_or_dropped_frame_triggers_immediate_negative_backoff_even_during_warmup() {
    let cfg = VsyncPacerConfig::for_refresh_rate(120.0);
    let mut pacer = SliceVsyncPacer::new(cfg);

    let decision = pacer.observe(VsyncPacerSample {
        assembler_queue_us: 0,
        vsync_queue_us: 15_000,
        dec_skew_us: 2_000,
        excess_rx_spread_us: 4_000,
        frame_dropped_or_late: true,
    });

    assert!(decision.late_backoff_triggered);
    assert!(!decision.locked);
    assert_eq!(decision.phase_shift_us, -(cfg.late_backoff_us as i32));
    assert_eq!(pacer.stats().late_backoff_count, 1);
    assert!(pacer.stats().wrapped_phase_offset_us < cfg.frame_interval_us);
}

#[test]
fn thin_margin_advances_server_vsync_earlier_and_respects_slew_and_wrap_bounds() {
    let cfg = VsyncPacerConfig {
        frame_interval_us: 8_333, // 120 Hz
        max_slew_us: 250,
        ..VsyncPacerConfig::for_refresh_rate(120.0)
    };
    let mut pacer = SliceVsyncPacer::new(cfg);

    let mut saw_negative = false;
    for _ in 0..200 {
        let decision = pacer.observe(VsyncPacerSample {
            assembler_queue_us: 200, // Well below 2.0 ms min margin
            vsync_queue_us: 14_000,
            dec_skew_us: 1_500,
            excess_rx_spread_us: 500,
            frame_dropped_or_late: false,
        });
        assert!(decision.phase_shift_us.abs() <= 250);
        if decision.phase_shift_us < 0 {
            saw_negative = true;
        }
        assert!(pacer.stats().wrapped_phase_offset_us < cfg.frame_interval_us);
    }

    assert!(
        saw_negative,
        "thin queue margin must advance server VSync earlier"
    );
}

#[test]
fn high_jitter_clamps_target_margin_and_refresh_rate_change_resets_window() {
    let cfg = VsyncPacerConfig::for_refresh_rate(90.0);
    let mut pacer = SliceVsyncPacer::new(cfg);

    let mut last_margin = 0;
    for _ in 0..32 {
        let decision = pacer.observe(VsyncPacerSample {
            assembler_queue_us: 10_000,
            vsync_queue_us: 28_000,
            dec_skew_us: 20_000,
            excess_rx_spread_us: 15_000,
            frame_dropped_or_late: false,
        });
        last_margin = decision.target_margin_us;
    }

    // Must clamp strictly to max_margin_ratio * frame_interval_us (~5,000 us at 90 Hz).
    assert!(last_margin <= 5_100);
    assert!(last_margin >= cfg.min_margin_us);

    pacer.set_frame_interval_us(8_333);
    assert_eq!(pacer.stats().observed_frames, 0);
    assert_eq!(pacer.config().frame_interval_us, 8_333);
}

#[test]
fn missed_deadline_advances_phase_without_warming_latency_window() {
    let cfg = VsyncPacerConfig::for_refresh_rate(90.0);
    let mut pacer = SliceVsyncPacer::new(cfg);
    for _ in 0..cfg.min_warmup_samples {
        assert_eq!(pacer.observe_deadline_miss(), -(cfg.late_backoff_us as i32));
    }
    let first_timed_frame = pacer.observe(VsyncPacerSample {
        assembler_queue_us: 8_000,
        ..Default::default()
    });
    assert_eq!(first_timed_frame.phase_shift_us, 0);
    assert_eq!(first_timed_frame.p10_assembler_queue_us, 8_000);
}
