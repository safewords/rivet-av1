//! The in-loop filters: the decoder's, told what to do by the blocks the
//! encoder has decided, and the search of CDEF's strengths.

use super::super::av1_dec::{
    CDEF_DIRECTIONS, CDEF_PRI_TAPS, CDEF_UV_DIR, Clip, Edge, cdef_direction, cdef_plane, constrain,
    deblock_edge, floor_log2, get, load,
};
use super::{CDEF_SETS, CDEF_UV, CDEF_Y, EncPicture};

/// The edges a block has with the one to its left (the first pass of
/// items) or above it, those of one unit, in every plane (7.14.2). Blocks
/// have one transform a plane, so there are no others.
///
/// # Safety
/// See [`EncPicture`]; the picture is reconstructed, or its vertical edges
/// are done.
pub unsafe fn av1_enc_deblock(e: &EncPicture, item: u32) {
    let (pass, u) = (item / e.units(), item % e.units());
    let (ux, uy) = e.place(u);
    if ux >= e.uw || uy >= e.uh {
        return;
    }
    // SAFETY: a unit of the picture.
    let level = |x: u32, y: u32| u32::from(unsafe { load(e.map, e.unit(x, y)) });
    let here = level(ux, uy);
    let (at, before) = if pass == 0 {
        (ux, (ux.wrapping_sub(1), uy))
    } else {
        (uy, (ux, uy.wrapping_sub(1)))
    };
    if at == 0 || at & ((1 << here) - 1) != 0 {
        return;
    }
    let there = level(before.0, before.1);
    let mut plane = 0;
    while plane < e.pic.num_planes as usize {
        let lvl = get(&e.filter, plane);
        let (lw, lh) = e.unit_shift(plane);
        // SAFETY: the table.
        let side = |level: u32| unsafe {
            let t = &(*e.fixed).tx[usize::from(plane > 0)][level as usize & 3];
            1u32 << if pass == 0 { t.log2w } else { t.log2h }
        };
        let size = side(here)
            .min(side(there))
            .min(if plane == 0 { 16 } else { 8 });
        // On screen: the plane's 4x4 units that have a sample of the
        // picture.
        let (cols, rows) = (get(&e.w, plane).div_ceil(4), get(&e.h, plane).div_ceil(4));
        let (x4, y4) = (ux << lw >> 2, uy << lh >> 2);
        let count = if pass == 0 {
            1 << lh >> 2
        } else {
            1 << lw >> 2
        };
        let mut i = 0;
        while i < count && lvl != 0 {
            let (x4, y4) = if pass == 0 {
                (x4, y4 + i)
            } else {
                (x4 + i, y4)
            };
            if x4 < cols && y4 < rows {
                let edge = Edge {
                    x4: x4 as u16,
                    y4: y4 as u16,
                    plane: plane as u8,
                    pass: pass as u8,
                    size: size as u8,
                    level: lvl as u8,
                };
                // SAFETY: an edge of two blocks of the picture.
                unsafe { deblock_edge(&e.pic, &edge) };
            }
            i += 1;
        }
        plane += 1;
    }
}

/// The strengths tried: primaries, each with each secondary (and as their
/// filter takes them, a secondary of 3 being 4).
const Y_PRI: [u8; 6] = [0, 1, 2, 4, 7, 11];
const UV_PRI: [u8; 4] = [0, 1, 2, 4];

/// The header's `cdef_y_pri_strength` and `cdef_y_sec_strength` of the
/// luma strength number `i`.
pub fn cdef_y_strength(i: u32) -> [u8; 2] {
    [get(&Y_PRI, i as usize / 4), (i % 4) as u8]
}

/// The same for chroma's.
pub fn cdef_uv_strength(i: u32) -> [u8; 2] {
    [get(&UV_PRI, i as usize / 3), (i % 3) as u8]
}

/// `[ y primary, y secondary, uv primary, uv secondary ]` at the picture's
/// depth.
#[inline(always)]
fn strengths(e: &EncPicture, y: u32, uv: u32) -> [i32; 4] {
    let ([a, b], [c, d]) = (cdef_y_strength(y), cdef_uv_strength(uv));
    let sec = |s: u8| if s == 3 { 4 } else { i32::from(s) };
    let shift = e.pic.bit_depth - 8;
    [
        i32::from(a) << shift,
        sec(b) << shift,
        i32::from(c) << shift,
        sec(d) << shift,
    ]
}

/// Whether CDEF passes the unit by: it is outside the picture, or its
/// block has no residual.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn passed_by(e: &EncPicture, ux: u32, uy: u32) -> bool {
    if ux >= e.uw || uy >= e.uh {
        return true;
    }
    // SAFETY: a unit of the picture and its block.
    unsafe {
        let level = u32::from(load(e.map, e.unit(ux, uy)));
        let first = !((1u32 << level) - 1);
        load(e.blocks, e.unit(ux & first, uy & first)).skip != 0
    }
}

/// The primaries an item of [`av1_enc_cdef_try`] is one of: luma's, then
/// chroma's.
pub const CDEF_GROUPS: u32 = (Y_PRI.len() + UV_PRI.len()) as u32;

/// The squared error of a unit's luma or chroma under one primary strength
/// with each of the secondaries, whose taps are the same samples. Every
/// other unit is tried, as the black fields of a chessboard are.
///
/// # Safety
/// See [`EncPicture`]; the loop filter is done.
pub unsafe fn av1_enc_cdef_try(e: &EncPicture, item: u32) {
    let half = (e.units() / 2).max(1);
    let (group, u) = (item / half, item % half);
    let row = (e.gw / 2).max(1);
    let uy = u / row;
    let ux = u % row * 2 + (uy & 1);
    let luma = Y_PRI.len() as u32;
    let (first, count, planes) = if group < luma {
        (group * 4, 4, 0..1)
    } else {
        let first = CDEF_Y + (group - luma) * 3;
        (first, 3, 1..e.pic.num_planes.max(1) as usize)
    };
    let mut err = [0f32; 4];
    // SAFETY: the caller's.
    if !unsafe { passed_by(e, ux, uy) } {
        let dir = cdef_direction(&e.pic, ux * 8, uy * 8);
        let mut plane = planes.start;
        while plane < planes.end {
            let pri = if plane == 0 {
                get(&Y_PRI, group as usize)
            } else {
                get(&UV_PRI, (group - luma) as usize)
            };
            let sums = cdef_errors(e, plane, [ux, uy], i32::from(pri), dir);
            #[cfg(debug_assertions)]
            check_errors(e, plane, [ux, uy], i32::from(pri), dir, sums);
            let mut i = 0;
            while i < 4 {
                err[i] += sums[i] as f32 * get(&e.weight, plane);
                i += 1;
            }
            plane += 1;
        }
    }
    let mut i = 0;
    while i < count {
        let at = (first + i) * e.units() + e.unit(ux, uy);
        // SAFETY: this item's.
        unsafe { *e.cdef_err.add(at as usize) = get(&err, i as usize) };
        i += 1;
    }
}

/// The squared errors of a unit of a plane under the primary strength
/// `pri` and secondaries of 0, 1, 2 and 4, where [`cdef_plane`] filters it
/// with one of them.
#[inline(always)]
fn cdef_errors(
    e: &EncPicture,
    plane: usize,
    [ux, uy]: [u32; 2],
    pri: i32,
    (y_dir, var): (usize, i32),
) -> [u32; 4] {
    let p = &e.pic;
    let shift = p.bit_depth - 8;
    let (pri, dir) = (pri << shift, if pri == 0 { 0 } else { y_dir });
    let (pri, dir) = if plane == 0 {
        let scale = if var >> 6 != 0 {
            floor_log2((var >> 6) as u32).min(12)
        } else {
            0
        };
        let pri = if var != 0 {
            (pri * (4 + scale) + 8) >> 4
        } else {
            0
        };
        (pri, dir)
    } else if pri == 0 {
        (pri, 0)
    } else {
        let t = get(&CDEF_UV_DIR, p.ssx as usize);
        (pri, get(&get(&t, p.ssy as usize), dir))
    };
    let damping = p.cdef_damping + shift as i32 - i32::from(plane > 0);
    let adjust = |s: i32| (damping - floor_log2(s.max(1) as u32)).max(0);
    let pri_adjust = adjust(pri);
    let sec = [1 << shift, 2 << shift, 4 << shift];
    let sec_adjust = [adjust(sec[0]), adjust(sec[1]), adjust(sec[2])];
    let kind = ((pri >> shift) & 1) as usize;
    let (lw, lh) = e.unit_shift(plane);
    let (x0, y0) = ((ux << lw) as i32, (uy << lh) as i32);
    let (xlim, ylim) = (get(&p.mi_w, plane) as i32, get(&p.mi_h, plane) as i32);
    // The taps' offsets: the primary's two, then the secondaries' four.
    let way = |d: usize, k: usize| {
        let [dy, dx] = get(&CDEF_DIRECTIONS[d & 7], k);
        [dy, dx]
    };
    let ways = [
        way(dir, 0),
        way(dir, 1),
        way(dir + 6, 0),
        way(dir + 2, 0),
        way(dir + 6, 1),
        way(dir + 2, 1),
    ];
    let mut err = [0u32; 4];
    let mut i = 0;
    while i < 1 << (lw + lh) {
        let (px, py) = (x0 + (i & ((1 << lw) - 1)), y0 + (i >> lw));
        // SAFETY: samples of the unit.
        let (x, want) = unsafe {
            (
                i32::from(*p.at(plane, px as u32, py as u32)),
                i32::from(*e.est.at(plane, px as u32, py as u32)),
            )
        };
        let mut sums = [0i32; 4];
        let (mut lo, mut hi) = (x, x);
        let (mut lo2, mut hi2) = (x, x);
        let mut t = if pri == 0 { 4 } else { 0 };
        while t < 12 {
            let [dy, dx] = ways[(t >> 1) % 6];
            let sign = 1 - 2 * (t as i32 & 1);
            let (tx, ty) = (px + sign * dx, py + sign * dy);
            if tx >= 0 && tx < xlim && ty >= 0 && ty < ylim {
                // SAFETY: a sample of the frame.
                let v = i32::from(unsafe { *p.at(plane, tx as u32, ty as u32) });
                if t < 4 {
                    let w = get(&get(&CDEF_PRI_TAPS, kind), t >> 1);
                    let c = w * constrain(v - x, pri, pri_adjust);
                    sums[0] += c;
                    sums[1] += c;
                    sums[2] += c;
                    sums[3] += c;
                    lo = lo.min(v);
                    hi = hi.max(v);
                } else {
                    // (Of 2 and 1, whatever the primary.)
                    let w = if t < 8 { 2 } else { 1 };
                    sums[1] += w * constrain(v - x, sec[0], sec_adjust[0]);
                    sums[2] += w * constrain(v - x, sec[1], sec_adjust[1]);
                    sums[3] += w * constrain(v - x, sec[2], sec_adjust[2]);
                    lo2 = lo2.min(v);
                    hi2 = hi2.max(v);
                }
            }
            t += 1;
        }
        let (lo2, hi2) = (lo.min(lo2), hi.max(hi2));
        let of = |sum: i32, lo: i32, hi: i32| {
            let d = (x + ((8 + sum - i32::from(sum < 0)) >> 4)).clip(lo, hi) - want;
            (d * d) as u32
        };
        err[0] += of(sums[0], lo, hi);
        err[1] += of(sums[1], lo2, hi2);
        err[2] += of(sums[2], lo2, hi2);
        err[3] += of(sums[3], lo2, hi2);
        i += 1;
    }
    err
}

/// That [`cdef_errors`] are those of the filter itself.
#[cfg(debug_assertions)]
fn check_errors(
    e: &EncPicture,
    plane: usize,
    at: [u32; 2],
    pri: i32,
    dir: (usize, i32),
    sums: [u32; 4],
) {
    let shift = e.pic.bit_depth - 8;
    let mut i = 0;
    while i < 4 {
        let (pri, sec) = (pri << shift, [0, 1, 2, 4][i] << shift);
        let mut sum = 0;
        let s = [pri, sec, pri, sec];
        cdef_plane(&e.pic, plane, at, s, e.pic.cdef_damping, dir, |x, y, v| {
            // SAFETY: a sample of the source.
            let d = i32::from(unsafe { *e.est.at(plane, x, y) }) - v;
            sum += (d * d) as u32;
        });
        debug_assert_eq!(sum, sums[i]);
        i += 1;
    }
}

/// 64x64 blocks across and in all.
#[inline(always)]
fn blocks64(e: &EncPicture) -> (u32, u32) {
    ((e.gw / 8).max(1), (e.units() / 64).max(1))
}

/// The errors of a 64x64 under one strength.
///
/// # Safety
/// See [`EncPicture`]; its units' are there.
pub unsafe fn av1_enc_cdef_sum(e: &EncPicture, item: u32) {
    let (cols, n) = blocks64(e);
    let (i, b) = (item / n, item % n);
    let mut s = 0f32;
    let mut k = 0;
    while k < 32 {
        let (x, y) = (k % 4 * 2 + ((k / 4) & 1), k / 4);
        let u = e.unit(b % cols * 8 + x, b / cols * 8 + y);
        // SAFETY: a tried unit's error, for its neighbour's too.
        s += 2.0 * unsafe { load(e.cdef_err, i * e.units() + u) };
        k += 1;
    }
    // SAFETY: this item's.
    unsafe { *e.cdef_sum.add(item as usize) = s };
}

/// The error of the 64x64 `b` under a pair of strengths.
///
/// # Safety
/// The sums are there.
#[inline(always)]
unsafe fn cdef_error(e: &EncPicture, b: u32, y: u32, uv: u32) -> f32 {
    let n = blocks64(e).1;
    // SAFETY: the caller's.
    unsafe { load(e.cdef_sum, y * n + b) + load(e.cdef_sum, (CDEF_Y + uv) * n + b) }
}

/// The best of the first `sets` strengths chosen for a 64x64: which, and
/// its error.
///
/// # Safety
/// The sums and the choices are there.
#[inline(always)]
unsafe fn cdef_best(e: &EncPicture, b: u32, sets: u32) -> (u32, f32) {
    let mut best = (0, f32::MAX);
    let mut s = 0;
    while s < sets {
        // SAFETY: the caller's.
        let err = unsafe {
            let st = &*e.state;
            cdef_error(
                e,
                b,
                get(&st.cdef_y, s as usize),
                get(&st.cdef_uv, s as usize),
            )
        };
        if err < best.1 {
            best = (s, err);
        }
        s += 1;
    }
    best
}

/// The picture's error with one more pair of strengths beside those
/// chosen.
///
/// # Safety
/// See [`EncPicture`]; the choices before are made.
pub unsafe fn av1_enc_cdef_cost(e: &EncPicture, item: u32) {
    let pairs = CDEF_Y * CDEF_UV;
    let (sets, pair) = (item / pairs, item % pairs);
    let n = blocks64(e).1;
    let mut s = 0f32;
    let mut b = 0;
    while b < n {
        // SAFETY: the caller's.
        unsafe {
            let have = cdef_best(e, b, sets).1;
            s += have.min(cdef_error(e, b, pair / CDEF_UV, pair % CDEF_UV));
        }
        b += 1;
    }
    // SAFETY: this item's.
    unsafe { *e.cdef_total.add(pair as usize) = s };
}

/// Takes the pair of strengths that leaves the least error, and the
/// number of them that is worth its bits so far.
///
/// # Safety
/// See [`EncPicture`]; the pairs' errors are there, and one item runs.
pub unsafe fn av1_enc_cdef_pick(e: &EncPicture, item: u32) {
    let mut best = (f32::MAX, 0u32);
    let mut pair = 0;
    // SAFETY: the errors, and the picture's state, which is this item's.
    unsafe {
        while pair < CDEF_Y * CDEF_UV {
            let s = load(e.cdef_total, pair);
            if s < best.0 {
                best = (s, pair);
            }
            pair += 1;
        }
        let st = &mut *e.state;
        st.cdef_y[item as usize % CDEF_SETS] = best.1 / CDEF_UV;
        st.cdef_uv[item as usize % CDEF_SETS] = best.1 % CDEF_UV;
        let sets = item + 1;
        if sets.is_power_of_two() {
            // An index for each 64x64, and the strengths themselves.
            let bits = sets.trailing_zeros() * blocks64(e).1 + 12 * sets;
            let cost = best.0 + e.lambda * bits as f32;
            if sets == 1 || cost < st.cdef_cost {
                st.cdef_cost = cost;
                st.cdef_sets = sets;
            }
        }
    }
}

/// The strengths a unit's 64x64 takes, of those chosen.
///
/// # Safety
/// See [`EncPicture`]; the strengths are chosen.
#[inline(always)]
pub(crate) unsafe fn cdef_set(e: &EncPicture, ux: u32, uy: u32) -> u32 {
    // SAFETY: the caller's.
    unsafe { cdef_best(e, uy / 8 * (e.gw / 8) + ux / 8, (*e.state).cdef_sets).0 }
}

/// CDEF of one unit, from the reconstruction to the picture that is kept
/// (7.15), or a copy where there is none.
///
/// # Safety
/// See [`EncPicture`]; the strengths are chosen.
pub unsafe fn av1_enc_cdef(e: &EncPicture, item: u32) {
    let (ux, uy) = e.place(item);
    if ux >= e.uw || uy >= e.uh {
        return;
    }
    // SAFETY: the caller's.
    let s = unsafe {
        if passed_by(e, ux, uy) {
            [0; 4]
        } else {
            let set = cdef_set(e, ux, uy) as usize;
            let st = &*e.state;
            strengths(e, get(&st.cdef_y, set), get(&st.cdef_uv, set))
        }
    };
    let dir = if s[0] | s[2] != 0 {
        cdef_direction(&e.pic, ux * 8, uy * 8)
    } else {
        (0, 0)
    };
    let mut plane = 0;
    while plane < e.pic.num_planes as usize {
        let to = get(&e.pic.cdef, plane);
        let stride = get(&e.pic.stride, plane);
        cdef_plane(
            &e.pic,
            plane,
            [ux, uy],
            s,
            e.pic.cdef_damping,
            dir,
            // SAFETY: the unit's own sample.
            |x, y, v| unsafe { *to.add((y * stride + x) as usize) = v as u16 },
        );
        plane += 1;
    }
}
