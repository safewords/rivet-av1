//! Intra prediction: the modes estimated against the source, and the
//! blocks reconstructed, each once its neighbours are.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::av1_dec::{
    Clip, DR_INTRA_DERIVATIVE, HAVE_ABOVE, HAVE_LEFT, INTRA_CFL, INTRA_DC, INTRA_DIRECTIONAL,
    INTRA_PAETH, INTRA_SMOOTH, INTRA_SMOOTH_H, INTRA_SMOOTH_V, Intra, NO_RESIDUAL, UPSAMPLE_ABOVE,
    UPSAMPLE_LEFT, get, intra_piece, load, luma_at, round2, smooth_weight,
};
use super::transform::{
    Lines, block_out, ending, forward_column, forward_row, inverse_column, inverse_row, keep_row,
    lines_of, part_levels, round_row,
};
use super::{Cand, EncPicture, KIND_INTRA, MODES, TxInfo, UV_CFL, satd, satd4};

/// `Mode_To_Angle`.
pub(crate) const MODE_TO_ANGLE: [i16; 13] = [0, 90, 180, 45, 135, 113, 157, 203, 67, 0, 0, 0, 0];

/// The transform type of an intra block of a mode (`Mode_To_Txfm`), where
/// its size has one.
const MODE_TO_TXFM: [u8; 14] = [0, 1, 2, 0, 3, 1, 2, 2, 1, 3, 1, 2, 3, 0];

#[inline(always)]
pub(crate) fn directional(mode: u8) -> bool {
    (1..=8).contains(&mode)
}

/// The type of an intra predicted transform block: of its mode's, up to
/// 16x16.
#[inline(always)]
pub(crate) fn intra_tx_type(t: &TxInfo, mode: u8) -> u8 {
    if t.log2w.max(t.log2h) > 4 {
        0
    } else {
        get(&MODE_TO_TXFM, mode as usize)
    }
}

/// The intra edge filter strength selection process (7.11.2.9).
pub(crate) fn edge_strength(size: i32, smooth: bool, delta: i32) -> u8 {
    /// No difference of angles reaches this.
    const NO: i32 = 1 << 16;
    let d = delta.abs();
    let pick = |a: i32, b: i32, c: i32| {
        if d >= c {
            3
        } else if d >= b {
            2
        } else {
            u8::from(d >= a)
        }
    };
    if smooth {
        match size {
            ..=8 => pick(40, 64, NO),
            9..=16 => pick(20, 48, NO),
            17..=24 => pick(NO, NO, 4),
            _ => 3,
        }
    } else {
        match size {
            ..=8 => pick(56, NO, NO),
            9..=16 => pick(40, NO, NO),
            17..=24 => pick(8, 16, 32),
            25..=32 => pick(0, 4, 32),
            _ => 3,
        }
    }
}

/// The intra edge upsample selection process (7.11.2.10).
pub(crate) fn edge_upsampled(size: i32, smooth: bool, delta: i32) -> bool {
    let d = delta.abs();
    d > 0 && d < 40 && size <= if smooth { 8 } else { 16 }
}

/// Whether the unit `(x, y)` of a 64x64, counted in it, is decoded before
/// the unit `(ox, oy)`: they go in the order of their bits interleaved.
#[inline(always)]
fn before([x, y]: [u32; 2], [ox, oy]: [u32; 2]) -> bool {
    let place = |x: u32, y: u32| {
        (x & 1) | (x & 2) << 1 | (x & 4) << 2 | (y & 1) << 1 | (y & 2) << 2 | (y & 4) << 3
    };
    place(x, y) < place(ox, oy)
}

/// The first and last-plus-one units of the tile `(ux, uy)` is in:
/// `[x0, x1, y0, y1]`.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn tile_of(e: &EncPicture, ux: u32, uy: u32) -> [u32; 4] {
    // SAFETY: the unit's column and row are in the array.
    let at = |i: u32| u32::from(unsafe { load(e.tiles, i) });
    let row = 2 * (e.gw + uy);
    [at(2 * ux), at(2 * ux + 1), at(row), at(row + 1)]
}

/// The prediction of a block of a plane as the decoder's kernel takes it:
/// its edges as the walker will find them (5.11.35 and 7.11.2). `smooth`
/// as `get_filter_type()` has it.
///
/// # Safety
/// See [`EncPicture`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn intra_command(
    e: &EncPicture,
    plane: usize,
    level: u32,
    [ux, uy]: [u32; 2],
    mode: u8,
    delta: i8,
    alpha: i8,
    smooth: bool,
) -> Intra {
    // SAFETY: the table, and the unit's tile.
    let (t, tile) = unsafe {
        (
            &(*e.fixed).tx[usize::from(plane > 0)][(level & 3) as usize],
            tile_of(e, ux, uy),
        )
    };
    let n = 1u32 << level;
    let (lw, lh) = e.unit_shift(plane);
    let (x, y) = (ux << lw, uy << lh);
    let (w, h) = (1u32 << t.log2w, 1u32 << t.log2h);
    let (left, above) = (ux > tile[0], uy > tile[2]);
    let (cx, cy) = (ux & 7, uy & 7);
    // `BlockDecoded` above and to the right, and below and to the left.
    let above_right = if cy == 0 {
        ux + n < tile[1]
    } else {
        cx + n < 8 && before([cx + n, cy - 1], [cx, cy])
    };
    let below_left = if cy + n >= 8 {
        false
    } else if cx == 0 {
        uy + n < tile[3]
    } else {
        before([cx - 1, cy + n], [cx, cy])
    };
    let mut c = Intra {
        x: x as u16,
        y: y as u16,
        log2w: t.log2w as u8,
        log2h: t.log2h as u8,
        plane: plane as u8,
        flags: if left { HAVE_LEFT } else { 0 } | if above { HAVE_ABOVE } else { 0 },
        residual: NO_RESIDUAL,
        ..Intra::default()
    };
    let (mut na, mut nl) = (w, h);
    let (max_x, max_y) = (get(&e.pic.mi_w, plane), get(&e.pic.mi_h, plane));
    if directional(mode) {
        let angle = get(&MODE_TO_ANGLE, mode as usize) + i16::from(delta) * 3;
        c.mode = INTRA_DIRECTIONAL;
        c.angle = angle;
        (na, nl) = match angle {
            ..90 => (w + h, 0),
            90 => (w, 0),
            91..180 => (w, h),
            180 => (0, h),
            _ => (0, w + h),
        };
        if angle != 90 && angle != 180 {
            c.aux = 1;
            let size = (w + h) as i32;
            let angle = i32::from(angle);
            if angle < 180 {
                if above {
                    c.strength_above = edge_strength(size, smooth, angle - 90);
                    let past = if angle < 90 { h } else { 0 };
                    c.filter_above = (w.min(max_x - x) + past + 1) as u8;
                }
                if edge_upsampled(size, smooth, angle - 90) {
                    c.flags |= UPSAMPLE_ABOVE;
                }
            }
            if angle > 90 {
                if left {
                    c.strength_left = edge_strength(size, smooth, angle - 180);
                    let past = if angle > 180 { w } else { 0 };
                    c.filter_left = (h.min(max_y - y) + past + 1) as u8;
                }
                if edge_upsampled(size, smooth, angle - 180) {
                    c.flags |= UPSAMPLE_LEFT;
                }
            }
        }
    } else {
        c.mode = match mode {
            0 => INTRA_DC,
            9 => INTRA_SMOOTH,
            10 => INTRA_SMOOTH_V,
            11 => INTRA_SMOOTH_H,
            UV_CFL => INTRA_CFL,
            _ => INTRA_PAETH,
        };
    }
    if above {
        c.above = na.min(if above_right { 2 * w } else { w }.min(max_x - x)) as u8;
    }
    if left {
        c.left = nl.min(if below_left { 2 * h } else { h }.min(max_y - y)) as u8;
    }
    if mode == UV_CFL {
        c.alpha = i16::from(alpha);
        c.px = ((ux + n) * 8) as u16;
        c.py = ((uy + n) * 8) as u16;
    }
    c
}

/// Two sums a prediction has once a block: of the edges, averaged, and for
/// chroma from luma of luma.
#[derive(Clone, Copy)]
struct Averages {
    dc: i32,
    luma: i32,
}

/// The sample `(x, y)` of a prediction from the source's own samples:
/// [`intra_piece`] but for the filters of the edges, which are not
/// applied, so that nothing need be kept of the edges and every sample can
/// be read where it is.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn roughly(e: &EncPicture, c: &Intra, s: &Averages, [x, y]: [i32; 2]) -> i32 {
    let p = &e.est;
    let plane = c.plane.min(2) as usize;
    let (bx, by) = (i32::from(c.x), i32::from(c.y));
    let (w, h) = (1i32 << c.log2w, 1i32 << c.log2h);
    let (above, left) = (c.flags & HAVE_ABOVE != 0, c.flags & HAVE_LEFT != 0);
    let base = 1i32 << (p.bit_depth - 1);
    // SAFETY: (of the calls) a sample of the source beside the block.
    let px = |x: i32, y: i32| i32::from(unsafe { *p.at(plane, x as u32, y as u32) });
    let a = |i: i32| {
        if above {
            // (The corner is the one to the left.)
            let first = if left { -1 } else { 0 };
            px(bx + i.min(i32::from(c.above) - 1).max(first), by - 1)
        } else if left {
            px(bx - 1, by)
        } else {
            base - i32::from(i >= 0)
        }
    };
    let l = |i: i32| {
        if left {
            let first = if above { -1 } else { 0 };
            px(bx - 1, by + i.min(i32::from(c.left) - 1).max(first))
        } else if above {
            px(bx, by - 1)
        } else {
            base + i32::from(i >= 0)
        }
    };
    let mix = |s: i32, t: i32, at: i32| round2(s * (32 - at) + t * at, 5);
    match c.mode {
        INTRA_DC => s.dc,
        INTRA_CFL => {
            // SAFETY: the luma of the block.
            let v = unsafe { luma_at(p, c, x as u32, y as u32) } - s.luma;
            let v = i32::from(c.alpha) * v;
            let v = if v < 0 { -round2(-v, 6) } else { round2(v, 6) };
            (s.dc + v).clip(0, p.max())
        }
        INTRA_SMOOTH | INTRA_SMOOTH_V | INTRA_SMOOTH_H => {
            let (wy, wx) = (
                smooth_weight(c.log2h, y as u32),
                smooth_weight(c.log2w, x as u32),
            );
            let mut v = 0;
            if c.mode != INTRA_SMOOTH_H {
                v += wy * a(x) + (256 - wy) * l(h - 1);
            }
            if c.mode != INTRA_SMOOTH_V {
                v += wx * l(y) + (256 - wx) * a(w - 1);
            }
            round2(v, 8 + u32::from(c.mode == INTRA_SMOOTH))
        }
        INTRA_PAETH => {
            let (t, s, c) = (a(x), l(y), a(-1));
            let (dl, dt, dc) = ((t - c).abs(), (s - c).abs(), (t + s - 2 * c).abs());
            if dl <= dt && dl <= dc {
                s
            } else if dt <= dc {
                t
            } else {
                c
            }
        }
        _ => {
            let angle = i32::from(c.angle);
            let step = |a: i32| get(&DR_INTRA_DERIVATIVE, a as usize);
            match angle {
                90 => a(x),
                180 => l(y),
                ..90 => {
                    let at = (y + 1) * step(angle);
                    let first = x + (at >> 6);
                    let last = w + h - 1;
                    mix(a(first.min(last)), a((first + 1).min(last)), (at >> 1) & 31)
                }
                91..180 => {
                    let at = (x << 6) - (y + 1) * step(180 - angle);
                    if at >= -64 {
                        mix(a(at >> 6), a((at >> 6) + 1), (at >> 1) & 31)
                    } else {
                        let at = (y << 6) - (x + 1) * step(angle - 90);
                        mix(l(at >> 6), l((at >> 6) + 1), (at >> 1) & 31)
                    }
                }
                _ => {
                    let at = (x + 1) * step(270 - angle);
                    let first = y + (at >> 6);
                    mix(l(first), l(first + 1), (at >> 1) & 31)
                }
            }
        }
    }
}

/// [`Averages`] of a block; `luma` is luma's where the caller knows it.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn averages(e: &EncPicture, c: &Intra, luma: i32) -> Averages {
    let mut s = Averages { dc: 0, luma };
    if c.mode != INTRA_DC && c.mode != INTRA_CFL {
        return s;
    }
    let plane = c.plane.min(2) as usize;
    let (x, y) = (u32::from(c.x), u32::from(c.y));
    let (w, h) = (1u32 << c.log2w, 1u32 << c.log2h);
    let (mut sum, mut n) = (0i32, 0u32);
    let mut i = 0;
    // SAFETY: the source's samples.
    unsafe {
        while c.flags & HAVE_ABOVE != 0 && i < w {
            sum += i32::from(*e.est.at(plane, x + i.min(u32::from(c.above) - 1), y - 1));
            i += 1;
        }
        n += i;
        i = 0;
        while c.flags & HAVE_LEFT != 0 && i < h {
            sum += i32::from(*e.est.at(plane, x - 1, y + i.min(u32::from(c.left) - 1)));
            i += 1;
        }
        n += i;
    }
    s.dc = if n == 0 {
        1 << (e.est.bit_depth - 1)
    } else {
        ((sum as u32 + (n >> 1)) / n.max(1)) as i32
    };
    s
}

/// The differences of a unit's samples of a prediction and the source's,
/// as [`pairs`] has them: eight a row, or four of each of the chroma
/// planes `c` and `v`.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn estimate(
    e: &EncPicture,
    c: &Intra,
    v: Option<&Intra>,
    [ux, uy]: [u32; 2],
    luma: i32,
) -> [[i32; 4]; 8] {
    let plane = c.plane.min(2) as usize;
    let (lw, lh) = e.unit_shift(plane);
    let (x0, y0) = (ux << lw, uy << lh);
    let mut d = [[0i32; 4]; 8];
    // SAFETY: the caller's.
    unsafe {
        let s = averages(e, c, luma);
        let t = match v {
            Some(v) => averages(e, v, luma),
            None => s,
        };
        let at = |c: &Intra, s: &Averages, x: u32, y: u32| {
            i32::from(*e.est.at(c.plane.min(2) as usize, x, y))
                - roughly(
                    e,
                    c,
                    s,
                    [(x - u32::from(c.x)) as i32, (y - u32::from(c.y)) as i32],
                )
        };
        let mut i = 0;
        while i < 4 << lh {
            let (x, y) = (x0 + (i & 3), y0 + (i >> 2));
            let low = at(c, &s, x, y);
            let high = match v {
                Some(v) => at(v, &t, x, y),
                None => at(c, &s, x + 4, y),
            };
            d[(i >> 2) as usize & 7][i as usize & 3] = low.wrapping_add(high << 16);
            i += 1;
        }
    }
    d
}

/// The phases of [`av1_enc_modes`]: luma's modes, the angles about the
/// best, chroma's modes.
pub const MODE_PHASES: u32 = 3;
const ANGLES: u32 = 1;

/// The chroma modes compared: these, luma's, and chroma from luma.
const UV_MODES: [u8; 5] = [0, 1, 2, 9, 12];
const UV_TRIES: u32 = 7;

#[inline(always)]
fn uv_try(c: &Cand, i: u32) -> (u8, i8) {
    match i {
        0..=4 => (get(&UV_MODES, i as usize), 0),
        5 => (c.mode, c.angle),
        _ => (UV_CFL, 0),
    }
}

/// `(phase, level, try, unit)` of an item.
#[inline(always)]
fn mode_item(e: &EncPicture, item: u32) -> (u32, u32, u32, u32) {
    let units = e.units();
    let level = (units * MODES).max(1);
    let phase = (level * (e.top_intra + 1)).max(1);
    (
        item / phase,
        item % phase / level,
        item % level / units,
        item % units,
    )
}

/// One intra mode of a block over one unit of it, estimated from the
/// source around the block, transformed.
///
/// # Safety
/// See [`EncPicture`]; the phase before is done.
pub unsafe fn av1_enc_modes(e: &EncPicture, item: u32) {
    let (phase, level, i, u) = mode_item(e, item);
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    let (bx, by) = (ux & !(n - 1), uy & !(n - 1));
    if !e.fits(level, bx, by) {
        return;
    }
    // SAFETY: the caller's.
    let cost = unsafe {
        let cand = load(e.intra, e.block(level, ux, uy));
        if phase < 2 {
            let (mode, angle) = if phase == 0 {
                (i as u8, 0)
            } else if i < 7 && directional(cand.mode) {
                (cand.mode, i as i8 - 3)
            } else {
                return;
            };
            let c = intra_command(e, 0, level, [bx, by], mode, angle, 0, false);
            satd(estimate(e, &c, None, [ux, uy], 0))
        } else {
            if i >= UV_TRIES || e.pic.num_planes == 1 {
                return;
            }
            let (mode, angle) = uv_try(&cand, i);
            let of = |plane: usize| {
                let alpha = get(&cand.cfl, plane - 1);
                intra_command(e, plane, level, [bx, by], mode, angle, alpha, false)
            };
            // (What luma averages, the choice of the angle left there.)
            let luma = cand.mv[0] as i32;
            let (c, v) = (of(1), of(2));
            if e.pic.ssx != 0 {
                2 * satd4(estimate(e, &c, Some(&v), [ux, uy], luma))
            } else {
                satd(estimate(e, &c, None, [ux, uy], luma))
                    + satd(estimate(e, &v, None, [ux, uy], luma))
            }
        }
    };
    let at = (level * e.units() + u) * MODES + i;
    // SAFETY: this item's.
    unsafe { *e.modes.add(at as usize) = cost };
}

/// The best of a phase's modes for a block.
///
/// # Safety
/// See [`EncPicture`]; the phase's estimates are done.
pub unsafe fn av1_enc_mode_pick(e: &EncPicture, item: u32) {
    let units = e.units();
    let per = (units * (e.top_intra + 1)).max(1);
    let (phase, level, u) = (item / per, item % per / units, item % units);
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    if (ux | uy) & (n - 1) != 0 || !e.fits(level, ux, uy) {
        return;
    }
    // SAFETY: this block's, and the costs.
    let (cand, cost, costs) = unsafe {
        let b = (level * units + u) as usize;
        (&mut *e.intra.add(b), &mut *e.cost.add(b), &*e.costs)
    };
    if phase == 0 {
        *cand = Cand::default();
    }
    let tries = match phase {
        0 => MODES,
        ANGLES if directional(cand.mode) => 7,
        ANGLES => 0,
        _ if e.pic.num_planes > 1 => UV_TRIES,
        _ => 0,
    };
    let mut best = (f32::MAX, 0u32, 0f32);
    let mut i = 0;
    while i < tries {
        let mut s = 0u32;
        let mut k = 0;
        while k < n * n {
            let at = level * units + e.unit(ux + k % n, uy + k / n);
            // SAFETY: a unit's estimate.
            s += unsafe { load(e.modes, at * MODES + i) };
            k += 1;
        }
        let bits = match phase {
            0 => get(&costs.y_mode, i as usize),
            ANGLES => get(&costs.y_mode, cand.mode as usize) + get(&costs.angle, i as usize),
            _ => {
                let (mode, angle) = uv_try(cand, i);
                let mut b = get(&costs.uv_mode[(cand.mode as usize).min(12)], mode as usize);
                if directional(mode) {
                    b += get(&costs.angle, (angle + 3) as usize);
                }
                if mode == UV_CFL {
                    b += 6.0;
                    if cand.cfl[0] | cand.cfl[1] == 0 {
                        // (There is no such thing.)
                        b = 1e9;
                    }
                }
                b
            }
        };
        let j = s as f32 + e.lambda_satd * bits;
        if j < best.0 {
            best = (j, i, bits);
        }
        i += 1;
    }
    match phase {
        0 => {
            cand.mode = best.1 as u8;
            cand.bits = best.2;
            *cost = best.0;
        }
        ANGLES => {
            if tries > 0 {
                cand.angle = best.1 as i8 - 3;
                cand.bits = best.2;
                *cost = best.0;
            }
            if e.pic.num_planes > 1 {
                // SAFETY: the source is there.
                let ((u, luma), (v, _)) =
                    unsafe { (alpha(e, 1, level, [ux, uy]), alpha(e, 2, level, [ux, uy])) };
                cand.cfl = [u, v];
                cand.mv[0] = luma;
            }
            // SAFETY: the table.
            let t = unsafe { &(*e.fixed).tx[0][(level & 3) as usize] };
            cand.tx_type = intra_tx_type(t, cand.mode);
        }
        _ => {
            cand.mv[0] = 0;
            if tries > 0 {
                (cand.uv_mode, cand.uv_angle) = uv_try(cand, best.1);
                cand.bits += best.2;
            }
        }
    }
}

/// The multiple of luma's variation that chroma's is nearest, in a block
/// of the source: `CflAlphaU` or `CflAlphaV`; and luma's average.
///
/// # Safety
/// See [`EncPicture`].
unsafe fn alpha(e: &EncPicture, plane: usize, level: u32, [ux, uy]: [u32; 2]) -> (i8, u32) {
    // SAFETY: the caller's.
    let c = unsafe { intra_command(e, plane, level, [ux, uy], UV_CFL, 0, 0, false) };
    let (w, h) = (1u32 << c.log2w, 1u32 << c.log2h);
    let n = (w * h) as f32;
    let (mut sl, mut sc, mut sll, mut slc) = (0f32, 0f32, 0f32, 0f32);
    let mut i = 0;
    while i < w * h {
        let (x, y) = (i & (w - 1), i >> c.log2w);
        // SAFETY: samples of the source's block.
        let (l, v) = unsafe {
            (
                luma_at(&e.est, &c, x, y) as f32,
                f32::from(*e.est.at(plane, u32::from(c.x) + x, u32::from(c.y) + y)),
            )
        };
        sl += l;
        sc += v;
        sll += l * l;
        slc += l * v;
        i += 1;
    }
    let average = (sl / n + 0.5) as u32;
    let (var, cov) = (sll - sl * sl / n, slc - sl * sc / n);
    if var < 1.0 {
        return (0, average);
    }
    let a = 64.0 * cov / var;
    let a = ((a + if a < 0.0 { -0.5 } else { 0.5 }) as i32).clip(-16, 16);
    (a as i8, average)
}

/// Whether the neighbours above and to the left of a block predict
/// smoothly (`get_filter_type()`, 7.11.2.8).
///
/// # Safety
/// The blocks around are decided.
unsafe fn smooth_around(e: &EncPicture, plane: usize, [ux, uy]: [u32; 2], c: &Intra) -> bool {
    let smooth = |x: u32, y: u32| {
        // SAFETY: a unit of the picture, and its block.
        let b = unsafe {
            let level = u32::from(*e.map.add(e.unit(x, y) as usize));
            load(e.blocks, e.block(level, x, y) - level * e.units())
        };
        let m = if plane == 0 { b.mode } else { b.uv_mode };
        b.kind == KIND_INTRA && (9..=11).contains(&m)
    };
    (c.flags & HAVE_ABOVE != 0 && smooth(ux, uy - 1))
        || (c.flags & HAVE_LEFT != 0 && smooth(ux - 1, uy))
}

/// The prediction of an intra block's plane.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn block_command(
    e: &EncPicture,
    b: &Cand,
    plane: usize,
    level: u32,
    at: [u32; 2],
    smooth: bool,
) -> Intra {
    let (mode, angle, alpha) = if plane == 0 {
        (b.mode, b.angle, 0)
    } else {
        (b.uv_mode, b.uv_angle, get(&b.cfl, plane - 1))
    };
    // SAFETY: the caller's.
    unsafe { intra_command(e, plane, level, at, mode, angle, alpha, smooth) }
}

/// One round over the intra blocks of the picture, a block an item: those
/// whose neighbours were all taken in the rounds before are this round's
/// wave, and their units put on its list. The kernels that follow
/// reconstruct them.
///
/// A block's word in [`EncPicture::done`] is the round it was taken in, 0
/// for one that was there before; what a block taken in this round has,
/// before or after, is no round before it.
///
/// # Safety
/// See [`EncPicture`]; the blocks that are not intra predicted are
/// reconstructed, and the kernels of the wave before ran.
pub unsafe fn av1_enc_ready(e: &EncPicture, item: u32) {
    let units = e.units();
    let (round, u) = (item / units + 1, item % units);
    let (ux, uy) = e.place(u);
    if ux >= e.uw || uy >= e.uh {
        return;
    }
    // SAFETY: (of this and the calls) an aligned word, only used so while
    // the rounds run.
    let word = |at: u32| unsafe { AtomicU32::from_ptr(e.done.add(at as usize)) };
    // SAFETY: a unit of the picture.
    let level = u32::from(unsafe { *e.map.add(u as usize) });
    if (ux | uy) & ((1 << level) - 1) != 0 || word(u).load(Ordering::Relaxed) != u32::MAX {
        return;
    }
    let ready = |x: u32, y: u32| {
        // SAFETY: a unit of the picture.
        let level = u32::from(unsafe { *e.map.add(e.unit(x, y) as usize) });
        let first = !((1u32 << level) - 1);
        word(e.unit(x & first, y & first)).load(Ordering::Relaxed) < round
    };
    // SAFETY: the unit's block.
    let block = unsafe { load(e.blocks, u) };
    let planes = e.pic.num_planes as usize;
    // (V's edges are U's.)
    let mut plane = 0;
    while plane < planes.min(2) {
        // SAFETY: the caller's.
        let c = unsafe { block_command(e, &block, plane, level, [ux, uy], false) };
        let (lw, lh) = e.unit_shift(plane);
        let (above, left) = (c.flags & HAVE_ABOVE != 0, c.flags & HAVE_LEFT != 0);
        if above && left && !ready(ux - 1, uy - 1) {
            return;
        }
        let n = if above {
            u32::from(c.above).div_ceil(1 << lw).max(1)
        } else {
            0
        };
        let mut i = 0;
        while i < n {
            if !ready(ux + i, uy - 1) {
                return;
            }
            i += 1;
        }
        let n = if left {
            u32::from(c.left).div_ceil(1 << lh).max(1)
        } else {
            0
        };
        i = 0;
        while i < n {
            if !ready(ux - 1, uy + i) {
                return;
            }
            i += 1;
        }
        plane += 1;
    }
    word(u).store(round, Ordering::Relaxed);
    let n = 1u32 << level;
    // SAFETY: words only used so while the rounds run; and places of the
    // list that are this item's.
    unsafe {
        AtomicU32::from_ptr(&raw mut (*e.state).waiting).fetch_sub(1, Ordering::Relaxed);
        AtomicU32::from_ptr(&raw mut (*e.state).rounds).fetch_max(round, Ordering::Relaxed);
        let wave = e.waves.add(round as usize * 2);
        let to = *wave + AtomicU32::from_ptr(wave.add(1)).fetch_add(n * n, Ordering::Relaxed);
        let mut i = 0;
        while i < n * n {
            let at = (to + i).min(units - 1);
            *e.list.add(at as usize) = e.unit(ux + i % n, uy + i / n);
            i += 1;
        }
    }
}

/// The part of a wave that is an item's of the kernels below: some lines
/// of a block. The items of a round are its wave's units, for luma, then
/// the wave's before it, for each chroma plane (whose prediction may be
/// from luma); the rest, to as many as there could be, are none.
///
/// # Safety
/// See [`EncPicture`]; [`av1_enc_ready`] ran for the round.
#[inline(always)]
unsafe fn wave_item(e: &EncPicture, item: u32, per: fn(&TxInfo) -> u32) -> Option<Lines<'_>> {
    let all = (e.pic.num_planes * e.units()).max(1);
    let (round, mut i) = (item / all + 1, item % all);
    // SAFETY: the waves, their lists, and what is known of a unit.
    unsafe {
        let mut wave = round * 2;
        let mut count = load(e.waves, wave + 1);
        let mut plane = 0;
        if i >= count {
            i -= count;
            wave -= 2;
            count = load(e.waves, wave + 1);
            if i >= count * (e.pic.num_planes - 1) {
                return None;
            }
            plane = 1;
            if i >= count {
                i -= count;
                plane = 2;
            }
        }
        let u = load(e.list, load(e.waves, wave) + i);
        let level = u32::from(load(e.map, u)).min(3);
        let (ux, uy) = e.place(u);
        let first = !((1u32 << level) - 1);
        let block = load(e.blocks, e.unit(ux & first, uy & first));
        lines_of(e, plane, level, [ux, uy], block, per)
    }
}

/// Some columns of the blocks of a wave: predicted into the picture, and
/// what is left of the source transformed.
///
/// # Safety
/// See [`wave_item`].
pub unsafe fn av1_enc_wave_columns(e: &EncPicture, item: u32) {
    let all = (e.pic.num_planes * e.units()).max(1);
    if item.is_multiple_of(all) {
        // The next wave starts where this one ends.
        // SAFETY: words nothing else uses in this launch.
        unsafe {
            let wave = e.waves.add((item / all + 1) as usize * 2);
            *wave.add(2) = *wave + *wave.add(1);
            *wave.add(3) = 0;
        }
    }
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = wave_item(e, item, |t| 1 << t.log2w) else {
            return;
        };
        let (lw, lh) = e.unit_shift(l.plane);
        let at = [l.at[0] >> lw, l.at[1] >> lh];
        let mut c = block_command(e, &l.block, l.plane, l.level, at, false);
        if c.mode == INTRA_DIRECTIONAL && smooth_around(e, l.plane, at, &c) {
            c = block_command(e, &l.block, l.plane, l.level, at, true);
        }
        let to = e.pic.at(l.plane, l.at[0], l.at[1]);
        let stride = get(&e.pic.stride, l.plane);
        let max = e.pic.max();
        intra_piece(
            &e.pic,
            &c,
            [l.first, 0, l.first + l.count, 1 << l.t.log2h],
            |i, j, v| {
                *to.add((j * stride + i) as usize) = v.clip(0, max) as u16;
            },
        );
        let mut i = l.first;
        while i < l.first + l.count {
            forward_column(e, l.plane, l.level, l.t, l.at, l.tx_type, i, to, stride);
            i += 1;
        }
    }
}

/// Rows of the blocks of a wave: transformed, and rounded to levels.
///
/// # Safety
/// See [`wave_item`]; the columns are done.
pub unsafe fn av1_enc_wave_rows(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = wave_item(e, item, |t| 1 << t.log2h.min(5)) else {
            return;
        };
        let mut i = l.first;
        while i < l.first + l.count {
            forward_row(e, l.plane, l.level, l.t, l.at, l.tx_type, i);
            round_row(e, &l, i);
            i += 1;
        }
    }
}

/// The levels of some of the coefficients of the blocks of a wave.
///
/// # Safety
/// See [`wave_item`]; the rows are done.
pub unsafe fn av1_enc_wave_levels(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        if let Some(l) = wave_item(e, item, |t| 1 << (t.log2w.min(5) + t.log2h.min(5))) {
            part_levels(e, &l);
        }
    }
}

/// Where the blocks of a wave end, and rows of their residuals.
///
/// # Safety
/// See [`wave_item`]; the levels are chosen.
pub unsafe fn av1_enc_wave_inverse_rows(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = wave_item(e, item, |t| 1 << t.log2h.min(5)) else {
            return;
        };
        let out = ending(e, &l);
        if l.first == 0 {
            *block_out(e, &l) = out;
        }
        if out.eob == 0 {
            return;
        }
        let mut i = l.first;
        while i < l.first + l.count {
            keep_row(e, &l, i, out.eob);
            inverse_row(e, l.plane, l.level, l.t, l.at, l.tx_type, i);
            i += 1;
        }
    }
}

/// Columns of the residuals of the blocks of a wave, added to their
/// predictions.
///
/// # Safety
/// See [`wave_item`]; the rows are done.
pub unsafe fn av1_enc_wave_inverse_columns(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = wave_item(e, item, |t| 1 << t.log2w) else {
            return;
        };
        if (*block_out(e, &l)).eob == 0 {
            return;
        }
        let mut i = l.first;
        while i < l.first + l.count {
            inverse_column(e, l.plane, l.level, l.t, l.at, l.tx_type, i);
            i += 1;
        }
    }
}
