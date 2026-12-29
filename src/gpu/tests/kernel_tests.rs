//! The post-filters on random frames, with parameters no stream here has
//! (super-resolution above all, which this crate's encoder does not code),
//! and the transforms on random coefficients, against the software
//! decoder's.

use super::super::Gpu;
use super::super::device::{Device, HostDevice, Kernel, bytes_of};
use super::super::kernels::*;
use crate::consts::round2;
use crate::consts::*;
use crate::decoder::postfilter::tests::{Rng, random_frame};
use crate::decoder::{FrameCtx, LrPlane, filter_frame};

/// Random CDEF, super-resolution and restoration parameters for a frame.
fn more_filters(f: &mut FrameCtx, r: &mut Rng, case: usize) {
    let seq = std::sync::Arc::make_mut(&mut f.seq);
    seq.enable_cdef = case % 4 != 3;
    let h = &mut f.hdr;
    if case.is_multiple_of(5) {
        h.loop_filter_level = [0; 4];
    }
    h.cdef_damping = 3 + r.rnd(4) as i32;
    let sec = |r: &mut Rng| [0, 1, 2, 4][r.rnd(4) as usize];
    for i in 0..8 {
        h.cdef_y_pri_strength[i] = r.rnd(16) as i32 * r.rnd(2) as i32;
        h.cdef_uv_pri_strength[i] = r.rnd(16) as i32 * r.rnd(2) as i32;
        h.cdef_y_sec_strength[i] = sec(r);
        h.cdef_uv_sec_strength[i] = sec(r);
    }
    f.cdef_stride = (f.mi_cols >> 4) + 2;
    f.cdef_idx = (0..f.cdef_stride * ((f.mi_rows >> 4) + 2))
        .map(|_| r.rnd(9) as i8 - 1)
        .collect();
    if case.is_multiple_of(2) {
        let denom = 9 + r.rnd(8) as u32;
        h.use_superres = true;
        h.superres_denom = denom;
        h.upscaled_width = h.frame_width * denom / 8;
    }
    h.uses_lr = case % 3 != 2;
    if !h.uses_lr {
        return;
    }
    let mut any = false;
    for p in 0..f.num_planes {
        if r.rnd(4) == 0 && (any || p + 1 < f.num_planes) {
            continue;
        }
        any = true;
        let (sx, sy) = if p == 0 {
            (0, 0)
        } else {
            (f.ssx as u32, f.ssy as u32)
        };
        let size = (64 >> r.rnd(1 + u64::from(sx.min(sy)))) << r.rnd(3);
        f.hdr.frame_restoration_type[p] = RESTORE_SWITCHABLE;
        f.hdr.loop_restoration_size[p] = size;
        let units = |n: i32| ((n as usize + (size >> 1)) / size).max(1);
        let unit_rows = units(round2(f.hdr.frame_height as i32, sy));
        let unit_cols = units(round2(f.hdr.upscaled_width as i32, sx));
        let n = unit_rows * unit_cols;
        f.lr[p] = LrPlane {
            unit_rows,
            unit_cols,
            lr_type: (0..n).map(|_| r.rnd(3) as u8).collect(),
            wiener: (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        let c0 = if p == 0 { r.rnd(16) as i32 - 5 } else { 0 };
                        [c0, r.rnd(32) as i32 - 23, r.rnd(64) as i32 - 17]
                    })
                })
                .collect(),
            sgr_set: (0..n).map(|_| r.rnd(16) as u8).collect(),
            sgr_xqd: (0..n)
                .map(|_| [r.rnd(128) as i32 - 96, r.rnd(128) as i32 - 32])
                .collect(),
        };
    }
}

#[test]
fn filters_match_on_random_frames() {
    let mut r = Rng(0x51_7cc1_b727_2202);
    let mut g = Gpu::new(Box::new(HostDevice::new(3)));
    for case in 0..240 {
        let (ss, num_planes) = [((1, 1), 3), ((0, 0), 3), ((1, 0), 3), ((1, 1), 1)][case % 4];
        let bit_depth = [8, 10, 12][case % 3];
        let w = [64, 65, 100, 129, 200, 36, 16][r.rnd(7) as usize];
        let h = [64, 72, 90, 130, 37, 16][r.rnd(6) as usize];
        let mut f = random_frame(&mut r, (w, h), ss, num_planes, bit_depth, false);
        let which = r.rnd(60) as usize;
        more_filters(&mut f, &mut r, which);
        g.preset = Some(f.cur.clone());
        let pool = f.pool.clone();
        let d = g.run(&mut f, false).unwrap();
        let got = g.receive(&d, &pool).unwrap();
        let want = filter_frame(&mut f, 1);
        for p in 0..num_planes {
            let (sx, sy) = f.plane_ss(p);
            let pw = round2(f.hdr.upscaled_width as i32, sx as u32) as usize;
            let ph = round2(f.hdr.frame_height as i32, sy as u32) as usize;
            for y in 0..ph {
                for x in 0..pw {
                    assert_eq!(
                        got.planes[p].get(x, y),
                        want.planes[p].get(x, y),
                        "case {case}: {w}x{h} {ss:?} {bit_depth} bits, plane {p} ({x}, {y})"
                    );
                }
            }
        }
    }
    for kernel in ["av1_upscale", "av1_restore", "av1_cdef", "av1_deblock"] {
        assert!(g.coverage[kernel] > 1000, "{kernel}");
    }
}

/// Every transform size with every type it may have, on coefficients up to
/// the largest there are, at every bit depth.
#[test]
fn transforms_match_on_random_coefficients() {
    unsafe fn rows(p: *const u8, i: u32) {
        unsafe { av1_tx_rows(&*p.cast(), i) }
    }
    unsafe fn columns(p: *const u8, i: u32) {
        unsafe { av1_tx_columns(&*p.cast(), i) }
    }
    use crate::tables::{TX_HEIGHT_LOG2, TX_WIDTH_LOG2};
    let mut r = Rng(0x0bad_cafe_1234_5678);
    let mut dev = HostDevice::new(1);
    let buf = |d: &mut HostDevice, len: usize| d.alloc(len).unwrap();
    let coefs = buf(&mut dev, 32 * 32 * 4);
    let residual = buf(&mut dev, 64 * 64 * 4);
    let (txs, items, params) = (
        buf(&mut dev, size_of::<Tx>()),
        buf(&mut dev, 8 * size_of::<Piece>()),
        buf(&mut dev, size_of::<Picture>()),
    );
    let lines: Vec<Piece> = (0..8).map(|i| Piece { cmd: 0, x: i, y: i }).collect();
    // SAFETY: (here and below) plain values without padding.
    dev.upload(items, 0, unsafe { bytes_of(&lines) }).unwrap();
    // SAFETY: a parameter block of zeros is null pointers and zeros.
    let mut p: Picture = unsafe { std::mem::zeroed() };
    p.txs = txs.ptr as *const Tx;
    p.row_items = items.ptr as *const Piece;
    p.column_items = items.ptr as *const Piece;
    p.coefs = coefs.ptr as *const i32;
    p.residual = residual.ptr as *mut i32;
    for case in 0..6000 {
        let bd = [8, 10, 12][case % 3];
        let tx_sz = case % 19;
        let (log2w, log2h) = (TX_WIDTH_LOG2[tx_sz], TX_HEIGHT_LOG2[tx_sz]);
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let big = log2w.max(log2h);
        let lossless = tx_sz == 0 && r.rnd(4) == 0;
        // DCT alone at 64; DCT and identity at 32; all of them below.
        let tx_type = match big {
            _ if lossless => 0,
            6 => 0,
            5 => [0, 9][r.rnd(2) as usize],
            _ => r.rnd(16) as usize,
        };
        let (cols, nrows) = (
            1 + r.rnd(w.min(32) as u64) as usize,
            1 + r.rnd(h.min(32) as u64) as usize,
        );
        let top = 1i64 << [3, 7, bd + 4, bd + 7][r.rnd(4) as usize];
        let dense = r.rnd(2) == 0;
        let mut wide = vec![0i32; 64 * 64];
        let mut compact = Vec::new();
        for i in 0..nrows {
            for j in 0..cols {
                let v = if dense || r.rnd(8) == 0 {
                    i64::from(r.signed(top)).clamp(-top, top - 1) as i32
                } else {
                    0
                };
                wide[i * 64 + j] = v;
                compact.push(v);
            }
        }
        let mut want = vec![0i32; 64 * 64];
        crate::dsp::itx::inverse_transform_2d_scalar(
            &wide, tx_sz, tx_type, lossless, bd as u32, &mut want,
        );
        let tx = Tx {
            tx_sz: tx_sz as u8,
            log2w: log2w as u8,
            log2h: log2h as u8,
            tx_type: tx_type as u8,
            rows: nrows as u8,
            cols: cols as u8,
            lossless: u8::from(lossless),
            ..Default::default()
        };
        p.bit_depth = bd as u32;
        dev.fill(residual, 0, residual.len, 0xA5).unwrap();
        dev.upload(coefs, 0, unsafe { bytes_of(&compact) }).unwrap();
        let (tx, p) = ([tx], [p]);
        dev.upload(txs, 0, unsafe { bytes_of(&tx) }).unwrap();
        dev.upload(params, 0, unsafe { bytes_of(&p) }).unwrap();
        for (host, n) in [(rows as unsafe fn(_, _), nrows), (columns, w)] {
            let k = Kernel { name: "", host };
            dev.run(&k, params, 0, n.div_ceil(8) as u32).unwrap();
        }
        let mut got = vec![0u8; w * h * 4];
        dev.download(residual, 0, &mut got).unwrap();
        let (ud, lr) = (
            matches!(tx_type, 4 | 6 | 8 | 14),
            matches!(tx_type, 5 | 6 | 7 | 15),
        );
        for (i, b) in got.as_chunks::<4>().0.iter().enumerate() {
            let (y, x) = (i / w, i % w);
            let from_y = if ud { h - 1 - y } else { y };
            let from_x = if lr { w - 1 - x } else { x };
            let from = from_y * w + from_x;
            assert_eq!(
                i32::from_ne_bytes(*b),
                want[from],
                "case {case}: size {tx_sz} type {tx_type}, {bd} bits, ({x}, {y})"
            );
        }
    }
}
