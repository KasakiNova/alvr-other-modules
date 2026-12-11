// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

use alvr_slice_stream::{
    BitrateConfig, BitrateDistributor, ClientFrameTimestampsNs, IdrReason,
    ServerFrameEncodeAccumulator, SliceAssemblyPolicy, SliceClientCapabilities,
    SliceClientFrameMetrics, SliceColorSpace, SliceControlMessage, SliceFrameMeta,
    SliceFrameTelemetry, SliceIdrConfig, SliceIdrController, SliceIdrRequestReason,
    SlicePlanRequest, SlicePlanner, SliceProtocolError, SliceRect, SliceStreamConfig,
    SliceTelemetryJoiner, SliceVideoPacketHeader, TelemetryConfig, VIDEO_SLICE_STREAM_ID_BASE,
    VIDEO_SLICE_TELEMETRY_STREAM_ID, active_mask_for_count, decode_client_frame_index,
    protocol::{
        FLAG_FULL_RANGE, FLAG_HAS_FRAME_META, FLAG_HAS_TILE_OVERRIDE, FLAG_IS_IDR,
        SLICE_CONTROL_MESSAGE_LEN, SliceCapabilitiesExtEnvelope, SliceDecoderInitExt,
        SliceNegotiatedExtEnvelope, SliceTileOverride, SliceViewParams,
    },
    telemetry::{DEFAULT_URGENT_BITRATE_COOLDOWN_US, SliceCongestionDetector},
};

#[test]
fn revision5c_post_ffr_area_only_weighting_min_floor_ema_skew_and_hysteresis() {
    // Equal post-FFR areas MUST receive identical weights (NO extra center vs periphery multiplier).
    let slices = SlicePlanner::plan(&SlicePlanRequest::per_eye_horizontal_strips(
        4128, 2208, 2, 32, 16,
    ))
    .unwrap();
    let mut dist = BitrateDistributor::from_slices(&slices, BitrateConfig::default());
    let allocs = dist.distribute(200_000_000, 90.0);
    assert_eq!(allocs.len(), 4);
    for a in &allocs {
        assert!((a.weight - 0.25).abs() < 1e-5);
        assert_eq!(a.target_bps, 50_000_000);
        assert!(a.should_reconfigure);
    }

    // Hysteresis: +2% and +4.9% suppressed; +5.1% and FPS change trigger reconfigure.
    let step_2pct = dist.distribute(204_000_000, 90.0);
    assert!(step_2pct.iter().all(|a| !a.should_reconfigure));
    let step_49pct = dist.distribute(209_800_000, 90.0);
    assert!(step_49pct.iter().all(|a| !a.should_reconfigure));
    let step_51pct = dist.distribute(210_200_000, 90.0);
    assert!(step_51pct.iter().all(|a| a.should_reconfigure));
    let step_fps = dist.distribute(210_200_000, 120.0);
    assert!(step_fps.iter().all(|a| a.should_reconfigure));

    // MIN_SLICE_BPS floor enforcement when global budget is tiny.
    let low = dist.distribute(1_000_000, 120.0);
    assert!(low.iter().all(|a| a.target_bps == 500_000));

    // 100:1 EMA complexity skew (alpha = 0.25) stays bounded by min/max weight clamps and sums to 1.0.
    // IDR bytes MUST be ignored so keyframes never corrupt P-frame complexity weights.
    let ema_cfg = BitrateConfig {
        ema_alpha: 0.25,
        ema_beta: 0.5,
        ..BitrateConfig::default()
    };
    let mut ema_dist = BitrateDistributor::from_areas(&[0, 1], &[1_000, 1_000], ema_cfg);
    ema_dist.report_slice_bytes(0, 500_000, true); // IDR ignored
    ema_dist.report_slice_bytes(1, 5_000, true); // IDR ignored
    let before_p = ema_dist.distribute(100_000_000, 90.0);
    assert!((before_p[0].weight - 0.5).abs() < 1e-6);

    for _ in 0..20 {
        ema_dist.report_slice_bytes(0, 100_000, false);
        ema_dist.report_slice_bytes(1, 1_000, false);
    }
    let skewed = ema_dist.distribute(100_000_000, 90.0);
    let w_sum: f32 = skewed.iter().map(|a| a.weight).sum();
    assert!((w_sum - 1.0).abs() < 1e-5);
    assert!(skewed[0].weight > skewed[1].weight);
    assert!(skewed[1].weight >= 0.25 - 1e-5);
}

#[test]
fn slice_mask_idr_isolation_cooldown_bit31_and_glitch_suppression() {
    let mut ctrl = SliceIdrController::new(SliceIdrConfig {
        slice_count: 4,
        min_idr_interval_us: 100_000,
        avoid_video_glitching: true,
    });
    assert_eq!(ctrl.active_mask(), 0b1111);
    assert_eq!(ctrl.corrupted_mask(), 0b1111);

    // Initial stream start: all 4 slices due immediately.
    let init_due = ctrl.take_due_idr_mask(1_000_000);
    assert_eq!(init_due, 0b1111);
    for s in 0..4u8 {
        assert!(!ctrl.on_slice_emitted(s, false)); // P-frame suppressed while corrupted
        assert!(ctrl.on_slice_emitted(s, true)); // IDR clears corruption
    }
    assert_eq!(ctrl.corrupted_mask(), 0);

    // Request IDR ONLY for slice 2; out-of-range bits masked off.
    let accepted = ctrl.request_idr((1 << 2) | (1 << 7) | (1 << 31), IdrReason::PacketLoss);
    assert_eq!(accepted, 1 << 2);
    assert_eq!(ctrl.corrupted_mask(), 1 << 2);

    // Within slice 2's 100ms cooldown -> still pending, not due yet.
    assert_eq!(ctrl.take_due_idr_mask(1_050_000), 0);
    assert_eq!(ctrl.pending_mask(), 1 << 2);

    // At 1_100_000 (100ms elapsed): slice 2 due.
    assert_eq!(ctrl.take_due_idr_mask(1_100_000), 1 << 2);
    assert!(ctrl.on_slice_emitted(2, true));

    // Immediately request slice 2 AND slice 0 at 1_110_000:
    // slice 0's cooldown (since 1_000_000) HAS elapsed, while slice 2's (since 1_100_000) has NOT!
    ctrl.request_idr((1 << 0) | (1 << 2), IdrReason::PacketLoss);
    assert_eq!(ctrl.take_due_idr_mask(1_110_000), 1 << 0);
    assert_eq!(ctrl.pending_mask(), 1 << 2);
    assert_eq!(ctrl.take_due_idr_mask(1_200_000), 1 << 2);

    // Global IDR via u32::MAX expands strictly to active_mask.
    assert_eq!(ctrl.request_global_idr(IdrReason::Manual), 0b1111);

    // Bit-31 boundary safety when slice_count == 32 (no shift overflow).
    assert_eq!(active_mask_for_count(0), 0);
    assert_eq!(active_mask_for_count(32), u32::MAX);
    let mut ctrl32 = SliceIdrController::new(SliceIdrConfig {
        slice_count: 32,
        min_idr_interval_us: 10_000,
        avoid_video_glitching: true,
    });
    assert_eq!(ctrl32.take_due_idr_mask(0), u32::MAX);
    assert_eq!(ctrl32.request_idr(1u32 << 31, IdrReason::PacketLoss), 1u32 << 31);
    assert_eq!(ctrl32.take_due_idr_mask(20_000), 1u32 << 31);
}

#[test]
fn wire_protocol_bincode_json_legacy_compat_and_slce_control_roundtrip() {
    assert_eq!(VIDEO_SLICE_TELEMETRY_STREAM_ID, 15);
    assert_eq!(VIDEO_SLICE_STREAM_ID_BASE, 16);

    // bincode 2.0 round-trip: steady-state header (no override, no frame meta) and full header.
    let steady = SliceVideoPacketHeader {
        timestamp_ns: 987_654_321,
        frame_index: 42,
        slice_id: 1,
        slice_count: 2,
        flags: SliceVideoPacketHeader::compose_flags(false, false, false, true),
        reserved: 0,
        tile_override: None,
        frame_meta: None,
        encode_done_offset_us: 1_850,
    };
    assert!(!steady.is_idr());
    assert!(steady.is_full_range());
    let encoded_steady = bincode::serde::encode_to_vec(&steady, bincode::config::standard()).unwrap();
    let (decoded_steady, _): (SliceVideoPacketHeader, usize) =
        bincode::serde::decode_from_slice(&encoded_steady, bincode::config::standard()).unwrap();
    assert_eq!(decoded_steady, steady);

    let full = SliceVideoPacketHeader {
        timestamp_ns: 1_234_567_890,
        frame_index: 99,
        slice_id: 0,
        slice_count: 4,
        flags: FLAG_IS_IDR | FLAG_HAS_FRAME_META | FLAG_HAS_TILE_OVERRIDE | FLAG_FULL_RANGE,
        reserved: 0,
        tile_override: Some(SliceTileOverride {
            frame_rect: SliceRect {
                x: 0,
                y: 0,
                width: 2064,
                height: 1112,
            },
            overlap_band_px: [0, 0, 0, 16],
        }),
        frame_meta: Some(SliceFrameMeta {
            global_view_params: [
                SliceViewParams {
                    orientation: [0.0, 0.0, 0.0, 1.0],
                    position: [-0.032, 1.6, 0.0],
                    fov: [-0.9, 0.8, 0.85, -0.85],
                },
                SliceViewParams {
                    orientation: [0.0, 0.0, 0.0, 1.0],
                    position: [0.032, 1.6, 0.0],
                    fov: [-0.8, 0.9, 0.85, -0.85],
                },
            ],
            foveation_center_shifts: Some([[0.1, -0.05], [-0.1, -0.05]]),
        }),
        encode_done_offset_us: 2_300,
    };
    let encoded_full = bincode::serde::encode_to_vec(&full, bincode::config::standard()).unwrap();
    let (decoded_full, _): (SliceVideoPacketHeader, usize) =
        bincode::serde::decode_from_slice(&encoded_full, bincode::config::standard()).unwrap();
    assert_eq!(decoded_full, full);

    // JSON legacy compatibility for ext_str envelopes.
    assert_eq!(
        SliceCapabilitiesExtEnvelope::from_ext_str("").unwrap().slice_stream,
        None
    );
    assert_eq!(
        SliceCapabilitiesExtEnvelope::from_ext_str("{}").unwrap().slice_stream,
        None
    );
    assert_eq!(
        SliceNegotiatedExtEnvelope::from_ext_str(r#"{"unknown_future_key": 123}"#)
            .unwrap()
            .slice_stream,
        None
    );

    let cap_env = SliceCapabilitiesExtEnvelope {
        slice_stream: Some(SliceClientCapabilities::default()),
    };
    let cap_json = cap_env.to_ext_str().unwrap();
    assert_eq!(
        SliceCapabilitiesExtEnvelope::from_ext_str(&cap_json).unwrap(),
        cap_env
    );

    let slices = SlicePlanner::plan(&SlicePlanRequest::eye_split_2(4128, 2208, 32)).unwrap();
    let cfg = SliceStreamConfig {
        slice_count: 2,
        color_space: SliceColorSpace::Bt709Full,
        feather_px: 0,
        assembly_policy: SliceAssemblyPolicy::StrictAtomic,
        slices,
        ..SliceStreamConfig::default()
    };
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.stream_id_for_slice(0), Some(16));
    assert_eq!(cfg.stream_id_for_slice(1), Some(17));
    assert_eq!(cfg.stream_id_for_slice(2), None);

    let neg_env = SliceNegotiatedExtEnvelope {
        slice_stream: Some(cfg),
    };
    let neg_json = neg_env.to_ext_str().unwrap();
    assert_eq!(
        SliceNegotiatedExtEnvelope::from_ext_str(&neg_json).unwrap(),
        neg_env
    );

    let dec_ext = SliceDecoderInitExt {
        slice_id: 1,
        encoded_width: 2080,
        encoded_height: 2208,
        color_space: SliceColorSpace::Bt709Full,
    };
    assert_eq!(
        SliceDecoderInitExt::from_ext_str(&dec_ext.to_ext_str().unwrap()).unwrap(),
        Some(dec_ext)
    );
    assert_eq!(SliceDecoderInitExt::from_ext_str("{}").unwrap(), None);

    // 20-byte LE SLCE control message round-trip + malformed rejection.
    let idr_msg = SliceControlMessage::RequestSliceIdr {
        slice_mask: 0b0101,
        reason: SliceIdrRequestReason::PacketLoss,
        last_good_timestamp_ns: 0x1122_3344_5566_7788,
    };
    let bytes = idr_msg.encode();
    assert_eq!(bytes.len(), SLICE_CONTROL_MESSAGE_LEN);
    assert_eq!(&bytes[0..4], b"SLCE");
    assert_eq!(SliceControlMessage::decode(&bytes).unwrap(), idr_msg);

    let ack_msg = SliceControlMessage::SliceTelemetryAck {
        received_slice_mask: 0b1111,
        last_frame_timestamp_ns: 999_999,
    };
    assert_eq!(SliceControlMessage::decode(&ack_msg.encode()).unwrap(), ack_msg);

    assert!(matches!(
        SliceControlMessage::decode(&bytes[..19]),
        Err(SliceProtocolError::InvalidLength { expected: 20, actual: 19 })
    ));
    let mut bad_magic = bytes;
    bad_magic[0] = b'X';
    assert!(matches!(
        SliceControlMessage::decode(&bad_magic),
        Err(SliceProtocolError::InvalidMagic(_))
    ));
    let mut bad_ver = bytes;
    bad_ver[4] = 99;
    assert_eq!(
        SliceControlMessage::decode(&bad_ver),
        Err(SliceProtocolError::UnsupportedVersion(99))
    );
    let mut bad_op = bytes;
    bad_op[5] = 0x7F;
    assert_eq!(
        SliceControlMessage::decode(&bad_op),
        Err(SliceProtocolError::UnknownOpcode(0x7F))
    );
    let mut bad_reason = bytes;
    bad_reason[10] = 0xFE;
    assert_eq!(
        SliceControlMessage::decode(&bad_reason),
        Err(SliceProtocolError::UnknownIdrReason(0xFE))
    );
}

#[test]
fn revision4_telemetry_accumulator_conservation_and_s4_sudden_congestion_backoff() {
    // 1. ServerFrameEncodeAccumulator aggregates bytes without overwriting & evicts oldest cleanly.
    let mut acc = ServerFrameEncodeAccumulator::with_capacities(2, 2, 8);
    assert!(acc.begin_frame(100, 100, 1_000_000, 4_000, 1_000).is_none());
    assert!(
        acc.record_slice_encoded(100, 100, 0, 2_500_000, 60_000, false)
            .is_none()
    );
    // Duplicate slice 0 updates bytes cleanly instead of double-counting.
    assert!(
        acc.record_slice_encoded(100, 100, 0, 2_500_000, 65_000, false)
            .is_none()
    );
    let done = acc
        .record_slice_encoded(100, 100, 1, 3_500_000, 70_000, true)
        .expect("frame 100 complete");
    assert_eq!(done.total_bytes, 135_000);
    assert_eq!(done.encoded_mask, 0b11);
    assert_eq!(done.idr_sent_mask, 0b10);
    assert_eq!(done.server_first_slice_enc_us(), 1_500);
    assert_eq!(done.server_total_enc_us(), 2_500);
    assert_eq!(done.server_enc_tail_us(), 1_000);

    // Fill 2-slot ring with incomplete frames and verify 3rd evicts oldest with its partial bytes.
    assert!(acc.begin_frame(200, 200, 10_000_000, 4_000, 1_000).is_none());
    assert!(
        acc.record_slice_encoded(200, 200, 0, 11_000_000, 50_000, false)
            .is_none()
    );
    assert!(acc.begin_frame(300, 300, 20_000_000, 4_000, 1_000).is_none());
    let evicted = acc
        .begin_frame(400, 400, 30_000_000, 4_000, 1_000)
        .expect("evicted frame 200");
    assert_eq!(evicted.target_timestamp_ns, 200);
    assert_eq!(evicted.total_bytes, 50_000);

    // 2. Simulated S4 step: 300 Mbps steady state -> sudden 80 Mbps congestion cap @ 90Hz.
    let cfg = TelemetryConfig::default(); // weight=1.0, spike>=3000us, 3 frames (~33ms < 500ms)
    let mut joiner = SliceTelemetryJoiner::new(2, cfg);

    // Clean frame (300 Mbps): server_enc_tail = 1000us, rx_spread = 1200us -> excess = 200us.
    joiner.begin_frame(1, 1, 0, 4_000, 1_000);
    joiner.record_slice_encoded(1, 1, 0, 1_500_000, 140_000, false);
    joiner.record_slice_encoded(1, 1, 1, 2_500_000, 138_000, false);
    let clean_client = SliceClientFrameMetrics::from_timestamps(ClientFrameTimestampsNs {
        target_timestamp_ns: 1,
        slice_count: 2,
        rx_mask: 0b11,
        decoded_mask: 0b11,
        carried_over_mask: 0,
        idr_requested_mask: 0,
        t_input_acquired_ns: 0,
        t_first_slice_rx_ns: 10_000_000,      // 10.0 ms
        t_last_slice_rx_ns: 11_200_000,       // rx_spread = 1.2 ms
        t_first_slice_dec_done_ns: 13_000_000,
        t_last_slice_dec_done_ns: 14_200_000, // full_dec_span = 4.2 ms, tail_dec = 3.0 ms
        t_compositor_start_ns: 14_700_000,    // queue = 0.5 ms
        t_composite_present_ns: 15_200_000,   // render = 0.5 ms
        vsync_queue_ns: 2_000_000,            // vsync = 2.0 ms -> e2e = 17.2 ms
    });
    let clean_tel = joiner
        .join_client_metrics(&clean_client, None, 1_000_000)
        .unwrap();
    assert_eq!(clean_tel.server_enc_tail_us, 1_000);
    assert_eq!(clean_tel.rx_spread_us, 1_200);
    assert_eq!(clean_tel.excess_rx_spread_us, 200);
    assert_eq!(clean_tel.effective_network_us, 3_500);
    assert_eq!(clean_tel.congestion_adjusted_network_us, 3_700);
    assert_eq!(clean_tel.effective_decoder_latency_us, 4_000);
    assert!(!clean_tel.urgent_bitrate_update);
    // Exact conservation identity (weight = 1.0).
    assert_eq!(
        clean_tel.congestion_adjusted_network_us + clean_tel.effective_decoder_latency_us,
        clean_tel.effective_network_us + clean_tel.client_full_dec_span_us
    );

    // Sudden throttle to 80 Mbps: Slice 1 queues +14ms behind Slice 0 (rx_spread = 15.0 ms).
    // Verify: raw effective_network stays ~3.5ms (blind to tail congestion!),
    // congestion_adjusted_network jumps to 17.5ms (+14ms), effective_decoder_latency stays 4.0ms
    // (no false decoder limiter trip!), and urgent_bitrate_update fires on frame 3 (~33ms < 500ms)!
    let mut trigger_frame = None;
    for f in 2..=5u64 {
        joiner.begin_frame(f, f, 0, 4_000, 1_000);
        joiner.record_slice_encoded(f, f, 0, 1_500_000, 140_000, false);
        joiner.record_slice_encoded(f, f, 1, 2_500_000, 138_000, false);

        let congested = SliceClientFrameMetrics::from_timestamps(ClientFrameTimestampsNs {
            target_timestamp_ns: f,
            slice_count: 2,
            rx_mask: 0b11,
            decoded_mask: 0b11,
            carried_over_mask: 0,
            idr_requested_mask: 0,
            t_input_acquired_ns: 0,
            t_first_slice_rx_ns: 10_000_000,
            t_last_slice_rx_ns: 25_000_000,       // rx_spread = 15.0 ms -> excess = 14.0 ms
            t_first_slice_dec_done_ns: 13_000_000,
            t_last_slice_dec_done_ns: 28_000_000, // full_dec_span = 18.0 ms, tail_dec = 3.0 ms
            t_compositor_start_ns: 28_500_000,
            t_composite_present_ns: 29_000_000,
            vsync_queue_ns: 2_000_000, // e2e = 31.0 ms
        });
        let now_us = 1_000_000 + f * 11_111;
        let tel = joiner
            .join_client_metrics(&congested, None, now_us)
            .unwrap();
        assert_eq!(tel.excess_rx_spread_us, 14_000);
        assert_eq!(tel.effective_network_us, 3_500);
        assert_eq!(tel.congestion_adjusted_network_us, 17_500);
        assert_eq!(tel.effective_decoder_latency_us, 4_000);
        assert_eq!(
            tel.congestion_adjusted_network_us + tel.effective_decoder_latency_us,
            tel.effective_network_us + tel.client_full_dec_span_us
        );
        if tel.urgent_bitrate_update && trigger_frame.is_none() {
            trigger_frame = Some(f);
        }
    }
    assert_eq!(trigger_frame, Some(4)); // 3rd congested frame (f = 2, 3, 4) -> ~33 ms @ 90Hz!

    // CSV header and row column counts must match exactly.
    let header_cols = SliceFrameTelemetry::csv_header().split(',').count();
    let row_cols = clean_tel.to_csv_row().split(',').count();
    assert_eq!(header_cols, row_cols);
}

#[test]
fn frame_index_disambiguates_duplicate_target_timestamp_and_legacy_payloads() {
    // Two distinct frames share the original target timestamp and their slices
    // arrive interleaved; the accumulator must keep them separate.
    let mut joiner = SliceTelemetryJoiner::new(2, TelemetryConfig::default());
    let target_ts = 4_200_000_000u64;

    joiner.begin_frame(7, target_ts, 1_000, 4_000, 1_000);
    joiner.begin_frame(8, target_ts, 2_000, 4_000, 1_000);
    assert!(
        joiner
            .record_slice_encoded(7, target_ts, 1, 3_000, 111, false)
            .is_none()
    );
    assert!(
        joiner
            .record_slice_encoded(8, target_ts, 0, 4_000, 222, false)
            .is_none()
    );
    let frame7 = joiner
        .record_slice_encoded(7, target_ts, 0, 5_000, 333, true)
        .expect("frame 7 complete");
    let frame8 = joiner
        .record_slice_encoded(8, target_ts, 1, 6_000, 444, false)
        .expect("frame 8 complete");
    assert_eq!(frame7.frame_index, 7);
    assert_eq!(frame8.frame_index, 8);
    assert_eq!(frame7.target_timestamp_ns, target_ts);
    assert_eq!(frame8.target_timestamp_ns, target_ts);
    assert_eq!(frame7.total_bytes, 444);
    assert_eq!(frame8.total_bytes, 666);
    assert_eq!(frame7.encoded_mask, 0b11);
    assert_eq!(frame8.encoded_mask, 0b11);

    // Legacy empty payload with an ambiguous timestamp must not guess.
    assert!(
        joiner
            .accumulator()
            .find_unique_record_by_timestamp(target_ts)
            .is_none()
    );
    let client = SliceClientFrameMetrics::from_timestamps(ClientFrameTimestampsNs {
        target_timestamp_ns: target_ts,
        slice_count: 2,
        rx_mask: 0b11,
        decoded_mask: 0b11,
        ..Default::default()
    });
    assert!(
        joiner
            .join_client_metrics(&client, None, 7_000_000)
            .is_none()
    );

    // The frame index trailer selects the exact record; byte counts never collide.
    let joined7 = joiner
        .join_client_metrics(&client, Some(7), 7_000_000)
        .expect("frame 7 join");
    let joined8 = joiner
        .join_client_metrics(&client, Some(8), 7_000_000)
        .expect("frame 8 join");
    assert_eq!(joined7.frame_index, 7);
    assert_eq!(joined8.frame_index, 8);
    assert_eq!(joined7.total_bytes, 444);
    assert_eq!(joined8.total_bytes, 666);

    // An index/timestamp disagreement and an unknown index are both rejected.
    let mismatched = SliceClientFrameMetrics {
        target_timestamp_ns: target_ts + 1,
        slice_count: 2,
        ..Default::default()
    };
    assert!(
        joiner
            .join_client_metrics(&mismatched, Some(7), 7_000_000)
            .is_none()
    );
    assert!(
        joiner
            .join_client_metrics(&client, Some(99), 7_000_000)
            .is_none()
    );

    // A legacy payload still joins a timestamp owned by exactly one frame.
    joiner.begin_frame(9, target_ts + 1, 8_000, 4_000, 1_000);
    joiner.record_slice_encoded(9, target_ts + 1, 0, 9_000, 10, false);
    joiner.record_slice_encoded(9, target_ts + 1, 1, 10_000, 20, false);
    let legacy = joiner
        .join_client_metrics(&mismatched, None, 11_000_000)
        .expect("unique legacy timestamp join");
    assert_eq!(legacy.frame_index, 9);
    assert_eq!(legacy.total_bytes, 30);
}

#[test]
fn client_frame_index_payload_decodes_only_empty_or_exactly_eight_bytes() {
    assert_eq!(decode_client_frame_index(&[]), Ok(None));
    assert_eq!(
        decode_client_frame_index(&42u64.to_le_bytes()),
        Ok(Some(42))
    );
    assert_eq!(decode_client_frame_index(&[0; 7]), Err(()));
    assert_eq!(decode_client_frame_index(&[0; 9]), Err(()));
    // A longer bincode-looking buffer is not a valid trailer.
    assert_eq!(decode_client_frame_index(&[0xAB; 64]), Err(()));
}

#[test]
fn urgent_bitrate_update_cooldown_suppression_retrigger_zero_and_non_monotonic() {
    assert_eq!(DEFAULT_URGENT_BITRATE_COOLDOWN_US, 250_000);

    // Helper to build a congested frame (server_enc_tail = 1000us, rx_spread = 15000us -> excess = 14000us).
    let feed_congested = |joiner: &mut SliceTelemetryJoiner, frame_id: u64, now_us: u64| {
        joiner.begin_frame(frame_id, frame_id, 0, 4_000, 1_000);
        joiner.record_slice_encoded(frame_id, frame_id, 0, 1_500_000, 140_000, false);
        joiner.record_slice_encoded(frame_id, frame_id, 1, 2_500_000, 138_000, false);
        let client = SliceClientFrameMetrics::from_timestamps(ClientFrameTimestampsNs {
            target_timestamp_ns: frame_id,
            slice_count: 2,
            rx_mask: 0b11,
            decoded_mask: 0b11,
            carried_over_mask: 0,
            idr_requested_mask: 0,
            t_input_acquired_ns: 0,
            t_first_slice_rx_ns: 10_000_000,
            t_last_slice_rx_ns: 25_000_000,
            t_first_slice_dec_done_ns: 13_000_000,
            t_last_slice_dec_done_ns: 28_000_000,
            t_compositor_start_ns: 28_500_000,
            t_composite_present_ns: 29_000_000,
            vsync_queue_ns: 2_000_000,
        });
        joiner.join_client_metrics(&client, None, now_us).unwrap()
    };

    // 1. Default 250 ms cooldown: first crossing fires, <250 ms suppresses while preserving metrics,
    //    >=250 ms re-triggers once and resets cooldown window.
    let cfg = TelemetryConfig::default();
    assert_eq!(cfg.urgent_bitrate_cooldown_us, 250_000);
    let mut joiner = SliceTelemetryJoiner::new(2, cfg);

    let t0 = 1_000_000u64;
    assert!(!feed_congested(&mut joiner, 1, t0).urgent_bitrate_update);
    assert!(!feed_congested(&mut joiner, 2, t0 + 11_000).urgent_bitrate_update);
    let first_fire_us = t0 + 22_000;
    let fired = feed_congested(&mut joiner, 3, first_fire_us);
    assert!(fired.urgent_bitrate_update);
    assert_eq!(fired.excess_rx_spread_us, 14_000);
    assert_eq!(fired.congestion_adjusted_network_us, 17_500);
    assert_eq!(
        joiner.congestion_detector().last_trigger_us(),
        Some(first_fire_us)
    );

    // Within cooldown (+11 ms, +100 ms, +249 ms): suppressed, but telemetry metrics remain accurate.
    for (idx, offset_us) in [(4u64, 11_000u64), (5, 100_000), (6, 249_000)] {
        let now_us = first_fire_us + offset_us;
        let tel = feed_congested(&mut joiner, idx, now_us);
        assert!(
            !tel.urgent_bitrate_update,
            "must suppress urgent trigger at +{offset_us}us"
        );
        assert_eq!(tel.excess_rx_spread_us, 14_000);
        assert_eq!(tel.congestion_adjusted_network_us, 17_500);
        assert_eq!(
            joiner.congestion_detector().cooldown_remaining_us(now_us, &cfg),
            250_000 - offset_us
        );
    }

    // At +250 ms under sustained congestion: re-triggers once and resets cooldown window.
    let second_fire_us = first_fire_us + 250_000;
    let retriggered = feed_congested(&mut joiner, 7, second_fire_us);
    assert!(retriggered.urgent_bitrate_update);
    assert_eq!(
        joiner.congestion_detector().last_trigger_us(),
        Some(second_fire_us)
    );
    // Immediately suppressed again at +11 ms after second trigger.
    assert!(!feed_congested(&mut joiner, 8, second_fire_us + 11_000).urgent_bitrate_update);

    // 2. Custom 300 ms cooldown.
    let cfg_300 = TelemetryConfig {
        urgent_bitrate_cooldown_us: 300_000,
        congestion_spike_frames: 1,
        ..TelemetryConfig::default()
    };
    let mut det_300 = SliceCongestionDetector::new();
    assert!(det_300.observe(10_000, 500_000, &cfg_300));
    assert!(!det_300.observe(10_000, 799_999, &cfg_300));
    assert!(det_300.observe(10_000, 800_000, &cfg_300));
    assert!(!det_300.observe(10_000, 811_000, &cfg_300));

    // 3. cooldown_us = 0 disables suppression completely.
    let cfg_zero = TelemetryConfig {
        urgent_bitrate_cooldown_us: 0,
        congestion_spike_frames: 1,
        ..TelemetryConfig::default()
    };
    let mut det_zero = SliceCongestionDetector::new();
    assert!(det_zero.observe(5_000, 1_000, &cfg_zero));
    assert!(det_zero.observe(5_000, 1_000, &cfg_zero));
    assert!(det_zero.observe(5_000, 1_001, &cfg_zero));
    assert_eq!(det_zero.cooldown_remaining_us(1_001, &cfg_zero), 0);

    // 4. Non-monotonic timestamps & u64::MAX boundary must never underflow or panic.
    let cfg_mono = TelemetryConfig {
        urgent_bitrate_cooldown_us: 250_000,
        congestion_spike_frames: 1,
        ..TelemetryConfig::default()
    };
    let mut det_mono = SliceCongestionDetector::new();
    assert!(det_mono.observe(8_000, 1_000_000, &cfg_mono));
    // Backward clock jump (500_000 < 1_000_000): saturates to 0 elapsed -> safely suppressed.
    assert!(!det_mono.observe(8_000, 500_000, &cfg_mono));
    assert_eq!(det_mono.cooldown_remaining_us(500_000, &cfg_mono), 250_000);
    // Near u64::MAX: elapsed >= cooldown triggers cleanly without overflow.
    assert!(det_mono.observe(8_000, u64::MAX, &cfg_mono));
    assert!(!det_mono.observe(8_000, u64::MAX, &cfg_mono));
}

#[cfg(feature = "c-api")]
#[test]
fn c_api_layout_bitrate_and_null_guard_roundtrip() {
    use alvr_slice_stream::c_api::{
        AlvrSliceBitrateUpdateC, AlvrSliceConfigC, AlvrSlicePlanRequestC, AlvrSliceStatus,
        alvr_slice_active_mask, alvr_slice_distribute_bitrate, alvr_slice_plan_layout,
    };

    assert_eq!(alvr_slice_active_mask(0), 0);
    assert_eq!(alvr_slice_active_mask(4), 0b1111);
    assert_eq!(alvr_slice_active_mask(32), u32::MAX);

    let req = AlvrSlicePlanRequestC {
        frame_width: 4128,
        frame_height: 2208,
        mode: 1, // FullFrameHorizontalStrips
        cols: 1,
        rows: 2,
        color_space: 0, // Bt709Full
        align_px: 32,
        overlap_px: 16,
        reserved: 0,
        min_encoded_width: 16,
        min_encoded_height: 16,
        max_encoded_width: 8192,
        max_encoded_height: 8192,
    };
    let mut cfg = AlvrSliceConfigC::default();
    let mut update = AlvrSliceBitrateUpdateC::default();

    // Null pointer guards.
    unsafe {
        assert_eq!(
            alvr_slice_plan_layout(std::ptr::null(), &mut cfg),
            AlvrSliceStatus::ErrNullPtr as i32
        );
        assert_eq!(
            alvr_slice_plan_layout(&req, std::ptr::null_mut()),
            AlvrSliceStatus::ErrNullPtr as i32
        );
        assert_eq!(
            alvr_slice_distribute_bitrate(std::ptr::null(), 100_000_000, 500_000, &mut update),
            AlvrSliceStatus::ErrNullPtr as i32
        );

        // Invalid enum discriminant.
        let mut bad_req = req;
        bad_req.mode = 99;
        assert_eq!(
            alvr_slice_plan_layout(&bad_req, &mut cfg),
            AlvrSliceStatus::ErrInvalidArg as i32
        );

        // Valid round-trip.
        assert_eq!(
            alvr_slice_plan_layout(&req, &mut cfg),
            AlvrSliceStatus::Ok as i32
        );
        assert!(cfg.enabled);
        assert_eq!(cfg.slice_count, 2);
        assert_eq!(cfg.slices[0].overlap_band_px[3], 16);
        assert_eq!(cfg.slices[1].overlap_band_px[1], 16);

        assert_eq!(
            alvr_slice_distribute_bitrate(&cfg, 200_000_000, 500_000, &mut update),
            AlvrSliceStatus::Ok as i32
        );
        assert_eq!(update.slice_count, 2);
        assert_eq!(update.reconfigure_mask, 0b11);
        assert_eq!(update.target_bps[0], 100_000_000);
        assert_eq!(update.target_bps[1], 100_000_000);
    }
}
