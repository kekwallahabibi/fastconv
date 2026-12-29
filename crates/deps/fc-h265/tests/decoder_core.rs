//! Slice-1 integration tests for `fc-h265` decoder core: CABAC, slice header
//! parsing on a real libx265 I+P+B Annex-B stream, POC wrap-around, RPS and
//! reference-picture-list derivation, tile grids, DPB reordering, memory
//! budget enforcement, and hostile/truncated input rejection.

#![cfg(feature = "decoder")]

use fc_h265::dec::cabac::{CabacContexts, CabacDecoder};
use fc_h265::dec::dpb::{Dpb, Picture};
use fc_h265::dec::slice::{
    NalHeader, NalUnitType, SliceType, TileGrid, apply_rps, build_ref_pic_lists, derive_poc,
    parse_slice_header, peek_slice_pps_id,
};
use fc_h265::dec::{DecodeError, DecodeResult};
use fc_h265::nal::{annex_b_nalus, rbsp_from_nal};
use fc_h265::ps::{Pps, Sps, parse_pps, parse_sps, parse_vps};

const IPB_STREAM: &[u8] = include_bytes!("fixtures/libx265_ipb_128x96.bin");

#[test]
fn parses_all_param_sets_and_slice_headers_from_libx265_ipb_stream() -> DecodeResult<()> {
    let nalus = annex_b_nalus(IPB_STREAM);
    assert!(nalus.len() >= 9, "expected VPS/SPS/PPS + 6 VCL slices");

    let mut sps_slots: [Option<Sps>; 16] = std::array::from_fn(|_| None);
    let mut pps_slots: [Option<Pps>; 64] = std::array::from_fn(|_| None);
    let mut slice_types = Vec::new();
    let mut pocs = Vec::new();
    let (mut prev_low, mut prev_high) = (0_u32, 0_i32);

    for nalu in nalus {
        let nh = NalHeader::parse(nalu)?;
        let rbsp = rbsp_from_nal(nalu)?;
        match nh.nal_unit_type {
            NalUnitType::VpsNut => {
                let vps = parse_vps(&rbsp)?;
                assert_eq!(vps.ptl.profile_idc(), 1);
            }
            NalUnitType::SpsNut => {
                let sps = parse_sps(&rbsp)?;
                assert_eq!((sps.width, sps.height), (128, 96));
                assert_eq!(sps.chroma_format_idc, 1);
                let id = usize::from(sps.id);
                sps_slots[id] = Some(sps);
            }
            NalUnitType::PpsNut => {
                let pps = parse_pps(&rbsp)?;
                let id = usize::from(pps.id);
                pps_slots[id] = Some(pps);
            }
            t if t.is_vcl() => {
                let pps_id = peek_slice_pps_id(&rbsp, t)?;
                let pps = pps_slots[usize::from(pps_id)]
                    .as_ref()
                    .ok_or(DecodeError::MissingParameterSet)?;
                let sps = sps_slots[usize::from(pps.sps_id)]
                    .as_ref()
                    .ok_or(DecodeError::MissingParameterSet)?;
                let mut sh = parse_slice_header(&rbsp, nh, sps, pps, None)?;
                let (poc, next_low, next_high) = derive_poc(
                    nh.nal_unit_type,
                    nh.temporal_id,
                    sh.slice_pic_order_cnt_lsb,
                    sps.log2_max_poc_lsb,
                    prev_low,
                    prev_high,
                    false,
                );
                sh.poc = poc;
                prev_low = next_low;
                prev_high = next_high;
                assert!(sh.data_byte_offset <= rbsp.len());
                // CABAC initialization succeeds on every real slice payload.
                let slice_data = &rbsp[sh.data_byte_offset..];
                let _cabac = CabacDecoder::new(slice_data)?;
                let _ctxs = CabacContexts::init(
                    sh.slice_type.cabac_init_type(sh.cabac_init_flag),
                    sh.slice_qp_y,
                );
                // First CTB bin decode stays within range invariant.
                let mut cabac = CabacDecoder::new(slice_data)?;
                let mut ctxs = CabacContexts::init(
                    sh.slice_type.cabac_init_type(sh.cabac_init_flag),
                    sh.slice_qp_y,
                );
                let _bin = cabac.decode_bin(&mut ctxs.models[0])?;
                assert!((256..=510).contains(&cabac.range()));
                assert!(cabac.offset() < cabac.range());
                slice_types.push(sh.slice_type);
                pocs.push(poc);
            }
            _ => {}
        }
    }

    assert_eq!(slice_types.len(), 6);
    assert_eq!(slice_types[0], SliceType::I);
    assert!(slice_types.contains(&SliceType::P));
    assert!(slice_types.contains(&SliceType::B));
    assert_eq!(pocs[0], 0);
    let mut sorted = pocs.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5]);
    Ok(())
}

#[test]
fn poc_derivation_handles_wrap_and_negative_delta() {
    // log2_max_poc_lsb = 4 -> MaxPicOrderCntLsb = 16, half = 8.
    let (poc, lsb, msb) = derive_poc(NalUnitType::IdrWRadl, 0, 0, 4, 14, 16, true);
    assert_eq!((poc, lsb, msb), (0, 0, 0));

    // Advance from 14 -> 2 (wrap forward: 14 - 2 = 12 >= 8 -> msb += 16).
    let (poc, lsb, msb) = derive_poc(NalUnitType::TrailR, 0, 2, 4, 14, 0, false);
    assert_eq!((poc, lsb, msb), (18, 2, 16));

    // Step backward from 2 -> 14 (wrap backward: 14 - 2 = 12 > 8 -> msb -= 16).
    let (poc, lsb, msb) = derive_poc(NalUnitType::TrailN, 1, 14, 4, 2, 16, false);
    assert_eq!(poc, 14);
    // Temporal sub-layer > 0 must not overwrite prev_tid0_lsb/msb.
    assert_eq!((lsb, msb), (2, 16));
}

#[test]
fn dpb_reorders_b_frames_and_enforces_memory_budget() -> DecodeResult<()> {
    let mut dpb = Dpb::new();
    let pic_bytes = Picture::estimate_bytes(16, 16, 1, 16)?;
    assert!(pic_bytes > 0);

    // Zero budget rejects even a tiny picture (R-MEM-02).
    dpb.set_memory_budget_bytes(0);
    assert_eq!(
        dpb.check_budget_for_new_picture(pic_bytes),
        Err(DecodeError::MemoryLimitExceeded)
    );

    // Budget allowing exactly 2 pictures admits 2 and rejects a 3rd.
    let actual_bytes =
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 0, Some(0))?.byte_footprint();
    dpb.set_memory_budget_bytes(actual_bytes * 2);
    dpb.insert_and_bump(
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 0, Some(0))?,
        true,
        2,
        4,
    )?;
    dpb.insert_and_bump(
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 3, Some(90))?,
        true,
        2,
        4,
    )?;
    assert_eq!(
        dpb.check_budget_for_new_picture(actual_bytes),
        Err(DecodeError::MemoryLimitExceeded)
    );

    // Lift budget, insert B-frames 1 & 2 out of order, verify ascending POC output.
    dpb.set_memory_budget_bytes(actual_bytes * 8);
    dpb.insert_and_bump(
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 1, Some(30))?,
        false,
        2,
        4,
    )?;
    // Hold onto the emitted Frame for POC 0 (Arc refcount > 1) and verify
    // reference marking + eviction still releases the DPB slot cleanly.
    let held_poc0 = dpb.pop_frame();
    assert_eq!(held_poc0.as_ref().map(|f| f.poc), Some(0));
    dpb.mark_references(&[3], &[]);
    dpb.evict_unused();
    assert!(dpb.find_by_poc(0).is_none());
    drop(held_poc0);
    dpb.insert_and_bump(
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 2, Some(60))?,
        false,
        2,
        4,
    )?;
    assert_eq!(dpb.pop_frame().map(|f| f.poc), Some(1));
    dpb.flush_all_pending();
    assert_eq!(dpb.pop_frame().map(|f| (f.poc, f.pts)), Some((2, Some(60))));
    assert_eq!(dpb.pop_frame().map(|f| (f.poc, f.pts)), Some((3, Some(90))));
    assert!(dpb.pop_frame().is_none());
    Ok(())
}

#[test]
fn rps_and_ref_pic_lists_build_l0_and_l1_for_b_slice() -> DecodeResult<()> {
    let mut dpb = Dpb::new();
    dpb.insert_and_bump(
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 0, None)?,
        true,
        4,
        4,
    )?;
    dpb.insert_and_bump(
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 4, None)?,
        true,
        4,
        4,
    )?;
    let sps = Sps {
        log2_max_poc_lsb: 4,
        ..Sps::default()
    };
    let mut sh = fc_h265::dec::SliceHeader {
        nal_unit_type: NalUnitType::TrailR,
        slice_type: SliceType::B,
        poc: 2,
        num_ref_idx_l0_active: 2,
        num_ref_idx_l1_active: 2,
        ..fc_h265::dec::SliceHeader::default()
    };
    sh.st_rps.neg = vec![(-2, true)];
    sh.st_rps.pos = vec![(2, true)];
    let rps = apply_rps(&sh, &sps, &mut dpb);
    assert_eq!(rps.st_curr_before, vec![0]);
    assert_eq!(rps.st_curr_after, vec![4]);
    let lists = build_ref_pic_lists(&sh, &rps, &dpb)?;
    assert_eq!(
        lists.l0.iter().map(|e| e.poc).collect::<Vec<_>>(),
        vec![0, 4]
    );
    assert_eq!(
        lists.l1.iter().map(|e| e.poc).collect::<Vec<_>>(),
        vec![4, 0]
    );
    Ok(())
}

#[test]
fn tile_grid_uniform_nonuniform_and_rejections() -> DecodeResult<()> {
    let sps = Sps {
        pic_width_in_ctbs: 5,
        pic_height_in_ctbs: 4,
        pic_size_in_ctbs: 20,
        ..Sps::default()
    };
    let pps = Pps {
        tiles_enabled: true,
        num_tile_columns: 2,
        num_tile_rows: 2,
        uniform_spacing: true,
        ..Pps::default()
    };
    let grid = TileGrid::from_params(&sps, &pps)?;
    assert_eq!(grid.col_bd, vec![0, 2, 5]);
    assert_eq!(grid.row_bd, vec![0, 2, 4]);
    assert_eq!(grid.tile_id_for_rs(0), Some(0));
    assert_eq!(grid.tile_id_for_rs(2), Some(1));
    assert_eq!(grid.tile_id_for_rs(10), Some(2));
    assert_eq!(grid.tile_id_for_rs(19), Some(3));

    // Explicit widths summing >= pic_width_in_ctbs must be rejected.
    let bad = Pps {
        tiles_enabled: true,
        num_tile_columns: 2,
        num_tile_rows: 1,
        uniform_spacing: false,
        column_widths: vec![5],
        ..Pps::default()
    };
    assert!(matches!(
        TileGrid::from_params(&sps, &bad),
        Err(DecodeError::Invalid(_))
    ));
    Ok(())
}

#[test]
fn hostile_and_truncated_inputs_fail_cleanly() {
    assert!(matches!(
        NalHeader::parse(&[]),
        Err(DecodeError::Truncated(_))
    ));
    assert!(matches!(
        NalHeader::parse(&[0x80, 0x01]),
        Err(DecodeError::Invalid(_))
    ));
    assert!(matches!(
        NalHeader::parse(&[0x00, 0x00]),
        Err(DecodeError::Invalid(_))
    ));
    assert!(matches!(
        peek_slice_pps_id(&[], NalUnitType::IdrWRadl),
        Err(DecodeError::Truncated(_))
    ));
    assert!(matches!(
        Picture::try_new(16, 16, (0, 0, 0, 0), 2, 8, 8, 16, 0, None),
        Err(DecodeError::Unsupported(_))
    ));
    assert!(matches!(
        Picture::try_new(16, 16, (0, 0, 0, 0), 1, 12, 12, 16, 0, None),
        Err(DecodeError::Unsupported(_))
    ));
    assert!(matches!(
        Picture::try_new(0, 16, (0, 0, 0, 0), 1, 8, 8, 16, 0, None),
        Err(DecodeError::Invalid(_))
    ));
    assert!(matches!(
        Picture::try_new(16, 16, (8, 0, 8, 0), 1, 8, 8, 16, 0, None),
        Err(DecodeError::Invalid(_))
    ));
    let dpb = Dpb::new();
    assert!(dpb.find_lt_by_lsb(0, 0).is_none());
    assert!(dpb.find_lt_by_lsb(0, -16).is_none());
}

#[test]
fn dpb_retained_bytes_charges_evicted_output_queue_frames() -> DecodeResult<()> {
    let mut dpb = Dpb::new();
    let pic = Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 0, Some(0))?;
    let pic_bytes = pic.byte_footprint();
    dpb.insert_and_bump(pic, false, 0, 4)?;
    // Frame was bumped to output_queue and evicted from slots, yet stays live.
    assert!(dpb.slots().is_empty());
    assert_eq!(dpb.retained_bytes(), pic_bytes);
    assert!(dpb.pop_frame().is_some());
    assert_eq!(dpb.retained_bytes(), 0);
    Ok(())
}

#[test]
fn cabac_align_for_pcm_skips_terminated_state_bytes() -> DecodeResult<()> {
    let mut dec = CabacDecoder::new(&[0xFE, 0x00, 0xAA, 0xBB])?;
    assert_eq!(dec.decode_terminate()?, 1);
    assert_eq!(dec.align_for_pcm(), 2);
    Ok(())
}

#[test]
fn poc_reserved_non_ref_and_dependent_pps_mismatch() -> DecodeResult<()> {
    let (poc, lsb, msb) = derive_poc(NalUnitType::Other(10), 0, 6, 4, 2, 16, false);
    assert_eq!(poc, 22);
    assert_eq!((lsb, msb), (2, 16));

    // Minimal SPS/PPS to reject mismatched dependent-slice pps_id.
    let sps = Sps {
        pic_size_in_ctbs: 4,
        ..Sps::default()
    };
    let pps = Pps {
        id: 1,
        dependent_slice_segments_enabled: true,
        ..Pps::default()
    };
    let prev = fc_h265::dec::SliceHeader {
        pps_id: 0,
        ..fc_h265::dec::SliceHeader::default()
    };
    // first_slice=0, pps_id=ue(1)=010, dependent=1, slice_addr(2 bits)=01, pad=0 -> 0010_1010 = 0x2A
    let nh = NalHeader::parse(&[0x02, 0x01])?;
    assert_eq!(
        parse_slice_header(&[0x2A], nh, &sps, &pps, Some(&prev))
            .err()
            .map(|e| e.reason()),
        Some("dependent slice pps_id differs from preceding independent slice")
    );
    Ok(())
}

#[test]
fn long_term_msb_cycle_accumulates_across_absent_entry() -> DecodeResult<()> {
    let mut dpb = Dpb::new();
    let sps = Sps {
        pic_size_in_ctbs: 4,
        log2_max_poc_lsb: 4,
        long_term_ref_pics_present: true,
        qp_bd_offset_y: 0,
        st_rps: vec![fc_h265::ps::ShortTermRps::default()],
        ..Sps::default()
    };
    let pps = Pps {
        id: 0,
        init_qp: 26,
        ..Pps::default()
    };
    // Build slice header bits for TRAIL_R (non-IDR, non-IRAP), slice_type=I:
    // first_slice=1, pps_id=ue(0)=1, slice_type=ue(2)=011, poc_lsb(4)=0000,
    // st_rps_sps_flag=1 (1 entry -> 0 bits),
    // num_lt_pics=ue(3)=00100,
    // entry 0: lsb(4)=0000, used=1, delta_present=1, delta=ue(2)=011
    // entry 1: lsb(4)=0001, used=1, delta_present=0
    // entry 2: lsb(4)=0010, used=1, delta_present=1, delta=ue(1)=010
    // slice_qp_delta=se(0)=1, byte_alignment=1...
    let bits = concat!(
        "1", "1", "011", "0000", "1", "00100", "0000", "1", "1", "011", "0001", "1", "0", "0010",
        "1", "1", "010", "1", "1"
    );
    let mut rbsp = Vec::new();
    let mut cur = 0_u8;
    let mut n = 0_u8;
    for ch in bits.bytes() {
        cur = (cur << 1) | u8::from(ch == b'1');
        n += 1;
        if n == 8 {
            rbsp.push(cur);
            cur = 0;
            n = 0;
        }
    }
    if n > 0 {
        rbsp.push(cur << (8 - n));
    }
    let nh = NalHeader::parse(&[0x02, 0x01])?;
    let mut sh = parse_slice_header(&rbsp, nh, &sps, &pps, None)?;
    assert_eq!(sh.lt_refs.len(), 3);
    assert_eq!(sh.lt_refs[0].delta_poc_msb_cycle, 2);
    assert_eq!(sh.lt_refs[1].delta_poc_msb_cycle, 2);
    assert_eq!(sh.lt_refs[2].delta_poc_msb_cycle, 3);
    sh.poc = 64;
    let rps = apply_rps(&sh, &sps, &mut dpb);
    assert_eq!(rps.lt_curr, vec![32, 1, 18]);

    // Max-cycle entry must wrap cleanly without debug overflow or silent zeroing.
    sh.lt_refs = vec![fc_h265::dec::slice::LongTermRefEntry {
        poc_lsb: 0,
        used_by_curr_pic: true,
        delta_poc_msb_present: true,
        delta_poc_msb_cycle: 1_u32 << 28,
    }];
    let wrapped = apply_rps(&sh, &sps, &mut dpb);
    assert_eq!(wrapped.lt_curr, vec![64]);
    Ok(())
}

#[test]
fn deblock_info_has_requires_all_requested_bits() {
    use fc_h265::dec::dpb::{DBF_HORIZ_TU_EDGE, DBF_VERT_TU_EDGE, DeblockInfo};
    let mut info = DeblockInfo::default();
    info.set(DBF_VERT_TU_EDGE);
    assert!(info.has(DBF_VERT_TU_EDGE));
    assert!(!info.has(DBF_VERT_TU_EDGE | DBF_HORIZ_TU_EDGE));
    info.set(DBF_HORIZ_TU_EDGE);
    assert!(info.has(DBF_VERT_TU_EDGE | DBF_HORIZ_TU_EDGE));
}

#[test]
fn dpb_evicts_bumped_non_ref_before_rechecking_slot_limit() -> DecodeResult<()> {
    let mut dpb = Dpb::new();
    let mk = |poc: i32| Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, poc, None);
    // max_num_reorder_pics = 2, max_dec_pic_buffering_minus1 = 2 (max_dpb = 3).
    dpb.insert_and_bump(mk(8)?, true, 2, 2)?;
    dpb.insert_and_bump(mk(10)?, false, 2, 2)?;
    dpb.insert_and_bump(mk(16)?, true, 2, 2)?;
    dpb.insert_and_bump(mk(12)?, true, 2, 2)?;
    dpb.mark_references(&[12, 16], &[]);
    dpb.evict_unused();
    dpb.insert_and_bump(mk(13)?, false, 2, 2)?;
    dpb.flush_all_pending();
    let mut order = Vec::new();
    while let Some(frame) = dpb.pop_frame() {
        order.push(frame.poc);
    }
    assert_eq!(order, vec![8, 10, 12, 13, 16]);
    Ok(())
}

#[test]
fn dpb_charges_caller_retained_frames_and_budgeted_allocation() -> DecodeResult<()> {
    let sps = Sps {
        width: 16,
        height: 16,
        chroma_format_idc: 1,
        sub_width_c: 2,
        sub_height_c: 2,
        bit_depth_luma: 8,
        bit_depth_chroma: 8,
        ctb_size: 16,
        ..Sps::default()
    };
    let est = Picture::estimate_bytes(16, 16, 1, 16)?;
    let mut dpb = Dpb::new();

    // Zero budget and 1-byte-under budgets reject before allocating.
    dpb.set_memory_budget_bytes(0);
    assert_eq!(
        dpb.allocate_picture_from_sps(&sps, 0, None).err(),
        Some(DecodeError::MemoryLimitExceeded)
    );
    dpb.set_memory_budget_bytes(est - 1);
    assert_eq!(
        dpb.allocate_picture_from_sps(&sps, 0, None).err(),
        Some(DecodeError::MemoryLimitExceeded)
    );

    // Exact-fit one-picture budget admits POC 0, emits it, and keeps charging
    // while the caller retains the popped Frame.
    dpb.set_memory_budget_bytes(est);
    let pic0 = dpb.allocate_picture_from_sps(&sps, 0, Some(0))?;
    dpb.insert_and_bump(pic0, false, 0, 4)?;
    let held = dpb.pop_frame();
    assert!(held.is_some());
    // Callers access `&Picture` via accessor and clone handles without
    // detaching the tracked `Weak<Picture>` via `Arc::make_mut`.
    let held_clone = held.clone();
    assert_eq!(held_clone.as_ref().map(|f| f.picture().poc), Some(0));
    drop(held);
    assert!(dpb.slots().is_empty());
    assert_eq!(dpb.retained_bytes(), est);
    assert_eq!(
        dpb.check_budget_for_new_picture(est),
        Err(DecodeError::MemoryLimitExceeded)
    );
    assert_eq!(
        dpb.allocate_picture_from_sps(&sps, 1, Some(30)).err(),
        Some(DecodeError::MemoryLimitExceeded)
    );
    let pic1 = Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, 1, Some(30))?;
    assert_eq!(
        dpb.insert_and_bump(pic1, false, 0, 4),
        Err(DecodeError::MemoryLimitExceeded)
    );

    // Dropping the last caller-retained Frame handle releases the budget charge.
    drop(held_clone);
    dpb.evict_unused();
    assert_eq!(dpb.retained_bytes(), 0);
    let pic1_ok = dpb.allocate_picture_from_sps(&sps, 1, Some(30))?;
    dpb.insert_and_bump(pic1_ok, false, 0, 4)?;
    assert_eq!(dpb.pop_frame().map(|f| f.poc), Some(1));
    Ok(())
}

#[test]
fn apply_rps_clears_prior_refs_for_idr_and_bla() -> DecodeResult<()> {
    let sps = Sps {
        log2_max_poc_lsb: 4,
        ..Sps::default()
    };
    let mk = |poc: i32| Picture::try_new(16, 16, (0, 0, 0, 0), 1, 8, 8, 16, poc, None);

    // IDR clears prior reference markings and returns empty RPS.
    let mut dpb = Dpb::new();
    dpb.insert_and_bump(mk(4)?, true, 4, 4)?;
    let idr = fc_h265::dec::SliceHeader {
        nal_unit_type: NalUnitType::IdrWRadl,
        poc: 0,
        ..fc_h265::dec::SliceHeader::default()
    };
    let rps = apply_rps(&idr, &sps, &mut dpb);
    assert_eq!(rps, fc_h265::dec::RefPicSet::default());
    assert!(dpb.find_by_poc(4).is_none());

    // BLA clears prior references before resolving signaled entries and never
    // restores a prior picture whose POC collides with a signaled entry.
    let mut dpb = Dpb::new();
    dpb.insert_and_bump(mk(4)?, true, 4, 4)?;
    let mut bla = fc_h265::dec::SliceHeader {
        nal_unit_type: NalUnitType::BlaWLp,
        poc: 8,
        ..fc_h265::dec::SliceHeader::default()
    };
    bla.st_rps.neg = vec![(-4, true)]; // POC 4 collides with pre-BLA picture
    let rps = apply_rps(&bla, &sps, &mut dpb);
    assert_eq!(rps.st_curr_before, vec![4]);
    assert!(dpb.find_by_poc(4).is_none());
    Ok(())
}

#[test]
fn build_ref_pic_lists_rejects_inconsistent_rps_without_hanging() {
    let dpb = Dpb::new();
    let mut sh = fc_h265::dec::SliceHeader {
        nal_unit_type: NalUnitType::TrailR,
        slice_type: SliceType::P,
        poc: 2,
        num_ref_idx_l0_active: 1,
        ..fc_h265::dec::SliceHeader::default()
    };
    sh.st_rps.neg = vec![(-2, true)];
    let empty_rps = fc_h265::dec::RefPicSet::default();
    assert!(matches!(
        build_ref_pic_lists(&sh, &empty_rps, &dpb),
        Err(DecodeError::Invalid(_))
    ));
}

#[test]
fn tile_grid_enforces_shared_budget_even_without_tiles() -> DecodeResult<()> {
    let sps = Sps {
        pic_width_in_ctbs: 5,
        pic_height_in_ctbs: 4,
        pic_size_in_ctbs: 20,
        ..Sps::default()
    };
    let pps = Pps {
        tiles_enabled: false,
        ..Pps::default()
    };
    let est = TileGrid::estimate_bytes(&sps, &pps)?;
    assert!(est > 0);
    assert!(matches!(
        TileGrid::from_params_budgeted(&sps, &pps, 0),
        Err(DecodeError::MemoryLimitExceeded)
    ));
    assert!(matches!(
        TileGrid::from_params_budgeted(&sps, &pps, est - 1),
        Err(DecodeError::MemoryLimitExceeded)
    ));
    let grid = TileGrid::from_params_budgeted(&sps, &pps, est)?;
    assert_eq!(grid.byte_footprint(), est);
    assert_eq!(grid.num_cols, 1);
    assert_eq!(grid.num_rows, 1);
    Ok(())
}
