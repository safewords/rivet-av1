//! Residuals: the forward transforms, the choice of the levels, and the
//! decoder's own inverse.
//!
//! A line (a column, then a row) of a block is a function here, for
//! the kernels to spread over items: an item is a unit of the picture at a level, and takes the lines
//! its place in its block says, so that every unit has some.

use super::super::av1_dec::{
    Clip, KIND_ADST, KIND_DCT, KIND_IDENTITY, floor_log2, get, kinds, load, own, round2, transform,
};
use super::{Cand, CoefCosts, EncPicture, KIND_INTRA, LEVELS, TxInfo, TxOut, intra_tx_type};

/// The forward transform of `1 << n` values into the first `keep`
/// coefficients, by the weights of [`Fixed::weights`].
///
/// # Safety
/// The weights are there.
#[inline(never)]
unsafe fn forward(weights: *const f32, kind: u32, n: u32, x: &[f32; 64], out: &mut [f32; 32]) {
    let size = 1usize << n;
    let keep = size.min(32);
    // SAFETY: (of the calls) a weight of the transform.
    let weight = |i: usize| unsafe { *weights.add(i) };
    if kind == KIND_DCT {
        let half = size / 2;
        let base = 2 * ((1usize << (2 * (n - 1))) - 4) / 3;
        for v in out.iter_mut() {
            *v = 0.0;
        }
        let mut i = 0;
        while i < half {
            let (a, b) = (get(x, i), get(x, size - 1 - i));
            let (s, d) = (a + b, a - b);
            let (even, odd) = (base + i * half, base + half * half + i * half);
            let mut k = 0;
            while k < keep / 2 {
                out[(2 * k) & 31] += s * weight(even + k);
                out[(2 * k + 1) & 31] += d * weight(odd + k);
                k += 1;
            }
            i += 1;
        }
    } else if kind == KIND_ADST {
        let base = 2728 + ((1usize << (2 * n)) - 16) / 3;
        let mut k = 0;
        while k < keep {
            let mut s = 0.0;
            let mut i = 0;
            while i < size {
                s += get(x, i) * weight(base + i * size + k);
                i += 1;
            }
            out[k & 31] = s;
            k += 1;
        }
    } else {
        // (The encoder has no use of the identity.)
        debug_assert!(kind != KIND_IDENTITY);
    }
}

/// Column `i` of a block's residual (the source less `from`), transformed.
///
/// # Safety
/// See [`EncPicture`]; the block is the caller's.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn forward_column(
    e: &EncPicture,
    plane: usize,
    level: u32,
    t: &TxInfo,
    [x0, y0]: [u32; 2],
    tx_type: u8,
    i: u32,
    from: *const u16,
    stride: u32,
) {
    let h = 1u32 << t.log2h;
    let mut x = [0f32; 64];
    let mut out = [0f32; 32];
    let mut k = 0;
    while k < h {
        // SAFETY: samples of the block.
        let d = unsafe {
            i32::from(*e.est.at(plane, x0 + i, y0 + k))
                - i32::from(*from.add((k * stride + i) as usize))
        };
        x[(k & 63) as usize] = d as f32;
        k += 1;
    }
    let (_, kind) = kinds(tx_type);
    // SAFETY: the weights; and a column of the block's coefficients.
    unsafe {
        forward((*e.fixed).weights.as_ptr(), kind, t.log2h, &x, &mut out);
        let to = get(&e.coef, plane).add(e.at(plane, level, x0 + i, y0));
        let stride = get(&e.stride, plane);
        k = 0;
        while k < h.min(32) {
            *to.add((k * stride) as usize) = out[(k & 31) as usize];
            k += 1;
        }
    }
}

/// Row `i` of what [`forward_column`] left, transformed into
/// coefficients as `Dequant` has them.
///
/// # Safety
/// See [`EncPicture`]; the block is the caller's, its columns done.
#[inline(always)]
pub(crate) unsafe fn forward_row(
    e: &EncPicture,
    plane: usize,
    level: u32,
    t: &TxInfo,
    [x0, y0]: [u32; 2],
    tx_type: u8,
    i: u32,
) {
    let w = 1u32 << t.log2w;
    let mut x = [0f32; 64];
    let mut out = [0f32; 32];
    let (kind, _) = kinds(tx_type);
    // SAFETY: a row of the block's coefficients, and the weights.
    unsafe {
        let row = get(&e.coef, plane).add(e.at(plane, level, x0, y0 + i));
        let mut k = 0;
        while k < w {
            x[(k & 63) as usize] = *row.add(k as usize);
            k += 1;
        }
        forward((*e.fixed).weights.as_ptr(), kind, t.log2w, &x, &mut out);
        k = 0;
        while k < w.min(32) {
            *row.add(k as usize) = out[(k & 31) as usize] * t.gain;
            k += 1;
        }
    }
}

/// `Sig_Ref_Diff_Offset` and `Mag_Ref_Offset_With_Tx_Class` of the two
/// dimensional class, as rows and columns.
const NEAR: [[u32; 2]; 5] = [[0, 1], [1, 0], [1, 1], [0, 2], [2, 0]];

/// The largest level: they are kept in 16 bits.
const LARGEST: i32 = 32767;

/// The dequantiser of a plane: the steps of DC and the others, by the
/// size's divisor.
#[inline(always)]
fn steps(e: &EncPicture, plane: usize) -> (u32, u32) {
    (if plane == 0 { e.dc_q } else { e.dc_q_uv }, e.ac_q)
}

/// What the end of a block costs, in 1/256 bits.
#[inline(always)]
fn end_bits(costs: &CoefCosts, eob: u32) -> u32 {
    let pt = if eob <= 2 {
        eob
    } else {
        floor_log2(eob - 1) as u32 + 2
    };
    let mut r = u32::from(get(&costs.eob_pt, pt as usize - 1));
    if pt >= 3 {
        let rest = eob - ((1 << (pt - 2)) + 1);
        let extra = get(&costs.eob_extra, pt as usize - 3);
        r += u32::from(extra[((rest >> (pt - 3)) & 1) as usize]) + 256 * (pt - 3);
    }
    r
}

/// What a level's sign and its size past 2 cost, in 1/256 bits.
#[inline(always)]
fn size_bits(br: &[u16; 4], l: u32) -> u32 {
    let mut r = 256;
    if l > 2 {
        let mut rem = l - 3;
        let mut k = 0;
        while k < 4 {
            let s = rem.min(3);
            r += u32::from(br[s as usize & 3]);
            rem -= s;
            if s < 3 {
                break;
            }
            k += 1;
        }
        if l > 14 {
            r += (2 * floor_log2(l - 14) as u32 + 1) * 256;
        }
    }
    r
}

/// The context of a level (`coeff_base`), by the levels around it.
#[inline(always)]
fn context(t: &TxInfo, level_at: &impl Fn(u32, u32) -> u32, c: u32, row: u32, col: u32) -> usize {
    if c == 0 {
        return 0;
    }
    let mut near = 0;
    for [r, s] in NEAR {
        near += level_at(row + r, col + s).min(3);
    }
    near.div_ceil(2).min(4) as usize + get(&t.ctx, (row.min(4) * 5 + col.min(4)) as usize) as usize
}

/// The context of a level's size past 2 (`coeff_br`).
#[inline(always)]
fn size_context(level_at: &impl Fn(u32, u32) -> u32, c: u32, row: u32, col: u32) -> usize {
    let m = level_at(row, col + 1).min(15)
        + level_at(row + 1, col).min(15)
        + level_at(row + 1, col + 1).min(15);
    let far = if c == 0 {
        0
    } else if row < 2 && col < 2 {
        7
    } else {
        14
    };
    (m.div_ceil(2).min(6) + far) as usize
}

/// The context of the last level (`coeff_base_eob`) of `count`.
#[inline(always)]
fn end_context(c: u32, count: u32) -> usize {
    usize::from(c != 0) + usize::from(c > count / 8) + usize::from(c > count / 4)
}

/// Of a dequantiser's step and a size: what a coefficient is multiplied
/// by to be in steps, and the squared error of a step.
#[inline(always)]
fn scale(t: &TxInfo, q: u32) -> (f32, f32) {
    let denom = (1u32 << t.q_shift) as f32;
    (
        denom / q as f32,
        q as f32 * q as f32 * t.energy / (denom * denom),
    )
}

/// Chooses the levels of a transformed block by rate and distortion.
///
/// The coefficients are taken in the order they are coded, from the last
/// the dead zone leaves to the first, so that the levels a context is
/// made of are decided: each is the nearest level, the one below or zero,
/// whichever costs least. The same pass finds the best end of block: what
/// ending after a coefficient costs differs from the whole by what the
/// ones past it cost over leaving them zero, which it has added up.
///
/// # Safety
/// See [`EncPicture`]; the block is the caller's, transformed.
#[inline(never)]
pub(crate) unsafe fn quantise(
    e: &EncPicture,
    plane: usize,
    level: u32,
    t: &TxInfo,
    [x0, y0]: [u32; 2],
) -> TxOut {
    let stride = get(&e.stride, plane) as usize;
    let at = e.at(plane, level, x0, y0);
    // SAFETY: the block's coefficients and levels, and the tables.
    let (coef, lev, scan, costs) = unsafe {
        (
            get(&e.coef, plane).add(at),
            get(&e.lev, plane).add(at),
            (&raw const (*e.fixed).scan)
                .cast::<u16>()
                .add(t.scan as usize),
            &(*e.costs).coef[usize::from(plane > 0)][(level & 3) as usize],
        )
    };
    let (bwl, bhl) = (t.log2w.min(5), t.log2h.min(5));
    let (tw, th) = (1u32 << bwl, 1u32 << bhl);
    let count = tw * th;
    let place = |c: u32| {
        // SAFETY: a place of the block's scan.
        let p = u32::from(unsafe { load(scan, c) });
        (p >> bwl, p & (tw - 1))
    };
    let (dc_q, ac_q) = steps(e, plane);
    let (dc, ac) = (scale(t, dc_q), scale(t, ac_q));
    let weight = get(&e.weight, plane);
    // Bits come in 1/256.
    let bit = e.lambda / 256.0;

    // The energy, and the last coefficient the dead zone leaves.
    let mut energy = 0f32;
    let mut last = 0;
    let mut c = 0;
    while c < count {
        let (row, col) = place(c);
        let i = row as usize * stride + col as usize;
        // SAFETY: a coefficient of the block, and its level.
        let f = unsafe {
            *lev.add(i) = 0;
            *coef.add(i)
        };
        energy += f * f;
        if f.abs() * (if c == 0 { dc.0 } else { ac.0 }) >= 0.6 {
            last = c + 1;
        }
        c += 1;
    }
    energy *= t.energy * weight;
    let none = energy + bit * f32::from(costs.skip[1]);
    let mut out = TxOut {
        cost: none,
        zero: energy,
        eob: 0,
    };
    if last == 0 {
        return out;
    }

    // SAFETY: (of the calls) a level of the block.
    let level_at = |row: u32, col: u32| {
        if row < th && col < tw {
            (unsafe { *lev.add(row as usize * stride + col as usize) }) as u32
        } else {
            0
        }
    };
    // What the coefficients past the one at hand cost over being zero, and
    // the best end so far.
    let mut past = 0f32;
    let mut best = (f32::MAX, 0u32);
    c = last;
    while c > 0 {
        c -= 1;
        let (row, col) = place(c);
        let i = row as usize * stride + col as usize;
        let (inv, unit) = if c == 0 { dc } else { ac };
        let unit = unit * weight;
        // SAFETY: a coefficient of the block.
        let v = unsafe { *coef.add(i) }.abs() * inv;
        let ctx = context(t, &level_at, c, row, col);
        let base = get(&costs.base, ctx);
        let base_end = get(&costs.base_eob, end_context(c, count));
        let nearest = ((v + 0.5) as i32).min(LARGEST) as u32;
        let is_last = c + 1 == last;
        let dropped = v * v * unit;
        let zero = if is_last {
            f32::MAX
        } else {
            dropped + bit * f32::from(base[0])
        };
        let (mut cost, mut chosen, mut as_last) = (zero, 0u32, 0f32);
        if nearest > 0 {
            let br = if nearest > 2 {
                get(&costs.br, size_context(&level_at, c, row, col))
            } else {
                [0; 4]
            };
            let mut l = nearest;
            let mut tries = 0;
            while l > 0 && tries < 2 {
                let r = size_bits(&br, l);
                let here = f32::from(base[l.min(3) as usize]);
                let end = f32::from(base_end[l.min(3) as usize - 1]);
                let d = v - l as f32;
                let j = d * d * unit + bit * (r as f32 + if is_last { end } else { here });
                if j < cost {
                    (cost, chosen) = (j, l);
                    as_last = if is_last { 0.0 } else { bit * (end - here) };
                }
                l -= 1;
                tries += 1;
            }
        }
        // SAFETY: a level of the block.
        unsafe { *lev.add(i) = chosen as i16 };
        if chosen > 0 {
            // Ending here: this one's cost for being the last, and the ones
            // past it zero.
            let j = as_last - past + bit * end_bits(costs, c + 1) as f32;
            if j < best.0 {
                best = (j, c + 1);
            }
        }
        past += cost - dropped;
    }
    // `past` is now over every coefficient: what they cost over being zero.
    let coded = energy + past + best.0 + bit * f32::from(costs.skip[0]);
    if coded < none {
        out.cost = coded;
        out.eob = best.1;
    }
    // The signs, and nothing past the end.
    c = 0;
    while c < last {
        let (row, col) = place(c);
        let i = row as usize * stride + col as usize;
        // SAFETY: a coefficient of the block, and its level.
        unsafe {
            let l = if c < out.eob { *lev.add(i) } else { 0 };
            *lev.add(i) = if *coef.add(i) < 0.0 { -l } else { l };
        }
        c += 1;
    }
    out
}

/// Row `i` of a block of a wave rounded to levels: what the choice of
/// each takes the ones around it to be, so that all are chosen at once.
/// (Below the middle: a level a little over it is mostly not worth it.)
///
/// # Safety
/// See [`EncPicture`]; the block is the caller's, transformed.
#[inline(always)]
pub(crate) unsafe fn round_row(e: &EncPicture, l: &Lines, i: u32) {
    let (dc_q, ac_q) = steps(e, l.plane);
    let (dc, ac) = (scale(l.t, dc_q).0, scale(l.t, ac_q).0);
    // SAFETY: a row of the block's coefficients and levels.
    unsafe {
        let at = e.at(l.plane, l.level, l.at[0], l.at[1] + i);
        let (coef, lev) = (get(&e.coef, l.plane).add(at), get(&e.lev, l.plane).add(at));
        let mut k = 0;
        while k < 1usize << l.t.log2w.min(5) {
            let v = (*coef.add(k)).abs() * if i == 0 && k == 0 { dc } else { ac };
            *lev.add(k) = ((v + 0.4) as i32).min(LARGEST) as i16;
            k += 1;
        }
    }
}

/// What the levels of a part of a block come to, by the words of
/// [`EncPicture::modes`] (whose use is over): what they cost over being
/// zero; the least of what those up to one cost if the block ends with it,
/// and which; and the energy of all.
const PART: u32 = 4;

/// Chooses the levels of the coefficients `l` says, in the order they are
/// coded: [`quantise`], but that the levels around one are taken as
/// [`round_row`] left them. The choice is kept where the trial's
/// prediction was.
///
/// # Safety
/// See [`EncPicture`]; the block's rows are done.
#[inline(always)]
pub(crate) unsafe fn part_levels(e: &EncPicture, l: &Lines) {
    let (t, plane) = (l.t, l.plane);
    let stride = get(&e.stride, plane) as usize;
    let at = e.at(plane, l.level, l.at[0], l.at[1]);
    // SAFETY: the block's coefficients and levels, and the tables.
    let (coef, lev, to, scan, costs) = unsafe {
        (
            get(&e.coef, plane).add(at),
            get(&e.lev, plane).add(at),
            get(&e.pred, plane).add(at),
            (&raw const (*e.fixed).scan)
                .cast::<u16>()
                .add(t.scan as usize),
            &(*e.costs).coef[usize::from(plane > 0)][(l.level & 3) as usize],
        )
    };
    let (bwl, bhl) = (t.log2w.min(5), t.log2h.min(5));
    let (tw, th) = (1u32 << bwl, 1u32 << bhl);
    let (dc_q, ac_q) = steps(e, plane);
    let (dc, ac) = (scale(t, dc_q), scale(t, ac_q));
    let weight = get(&e.weight, plane);
    let bit = e.lambda / 256.0;
    // SAFETY: (of the calls) a level of the block.
    let level_at = |row: u32, col: u32| {
        if row < th && col < tw {
            (unsafe { *lev.add(row as usize * stride + col as usize) }) as u32
        } else {
            0
        }
    };
    let (mut sum, mut energy) = (0f32, 0f32);
    let mut best = (f32::MAX, 0u32);
    let mut c = l.first;
    while c < l.first + l.count {
        // SAFETY: a place of the block's scan, and its coefficient.
        let (p, f) = unsafe {
            let p = u32::from(load(scan, c));
            (
                p,
                *coef.add((p >> bwl) as usize * stride + (p & (tw - 1)) as usize),
            )
        };
        let (row, col) = (p >> bwl, p & (tw - 1));
        let (inv, unit) = if c == 0 { dc } else { ac };
        let unit = unit * weight;
        energy += f * f;
        let v = f.abs() * inv;
        let dropped = v * v * unit;
        let base = get(&costs.base, context(t, &level_at, c, row, col));
        let (mut cost, mut chosen, mut as_last) = (dropped + bit * f32::from(base[0]), 0u32, 0f32);
        let nearest = ((v + 0.5) as i32).min(LARGEST) as u32;
        if nearest > 0 {
            let base_end = get(&costs.base_eob, end_context(c, tw * th));
            let br = if nearest > 2 {
                get(&costs.br, size_context(&level_at, c, row, col))
            } else {
                [0; 4]
            };
            let mut k = nearest;
            while k > 0 && k + 2 > nearest {
                let here = f32::from(base[k.min(3) as usize]);
                let d = v - k as f32;
                let j = d * d * unit + bit * (size_bits(&br, k) as f32 + here);
                if j < cost {
                    (cost, chosen) = (j, k);
                    as_last = bit * (f32::from(base_end[k.min(3) as usize - 1]) - here);
                }
                k -= 1;
            }
        }
        sum += cost - dropped;
        if chosen > 0 {
            let j = sum + as_last + bit * end_bits(costs, c + 1) as f32;
            if j < best.0 {
                best = (j, c + 1);
            }
        }
        let signed = if f < 0.0 {
            -(chosen as i32)
        } else {
            chosen as i32
        };
        // SAFETY: a place of the block's.
        unsafe { *to.add(row as usize * stride + col as usize) = signed as u16 };
        c += 1;
    }
    // SAFETY: the part's words.
    unsafe {
        let to = part(e, l, l.first / l.count.max(1));
        *to = sum.to_bits();
        *to.add(1) = best.0.to_bits();
        *to.add(2) = best.1;
        *to.add(3) = (energy * t.energy * weight).to_bits();
    }
}

/// The words of part `i` of a block.
///
/// # Safety
/// The block has the part.
#[inline(always)]
unsafe fn part(e: &EncPicture, l: &Lines, i: u32) -> *mut u32 {
    let (lw, lh) = e.unit_shift(l.plane);
    let n = 1u32 << l.level;
    let u = e.unit((l.at[0] >> lw) + i % n, (l.at[1] >> lh) + i / n);
    // SAFETY: the caller's; there are 39 words a unit.
    unsafe {
        e.modes
            .add(((l.plane as u32 * e.units() + u) * PART) as usize)
    }
}

/// Where a block of a wave ends, and what it costs, by what its parts do.
///
/// # Safety
/// See [`EncPicture`]; the parts are done.
#[inline(always)]
pub(crate) unsafe fn ending(e: &EncPicture, l: &Lines) -> TxOut {
    // SAFETY: the table.
    let costs = unsafe { &(*e.costs).coef[usize::from(l.plane > 0)][(l.level & 3) as usize] };
    let bit = e.lambda / 256.0;
    let coefs = 1u32 << (l.t.log2w.min(5) + l.t.log2h.min(5));
    let parts = (1u32 << (2 * l.level)).min(coefs);
    let (mut sum, mut energy, mut best) = (0f32, 0f32, (f32::MAX, 0u32));
    let mut i = 0;
    while i < parts {
        // SAFETY: a part's words.
        let [s, j, end, all] = unsafe {
            let p = part(e, l, i);
            [*p, *p.add(1), *p.add(2), *p.add(3)]
        };
        let j = sum + f32::from_bits(j);
        if end != 0 && j < best.0 {
            best = (j, end);
        }
        sum += f32::from_bits(s);
        energy += f32::from_bits(all);
        i += 1;
    }
    let none = energy + bit * f32::from(costs.skip[1]);
    let coded = energy + best.0 + bit * f32::from(costs.skip[0]);
    let some = best.1 != 0 && coded < none;
    TxOut {
        cost: if some { coded } else { none },
        zero: energy,
        eob: if some { best.1 } else { 0 },
    }
}

/// What became of a block of the picture.
///
/// # Safety
/// It is a block of its level.
#[inline(always)]
pub(crate) unsafe fn block_out(e: &EncPicture, l: &Lines) -> *mut TxOut {
    let (lw, lh) = e.unit_shift(l.plane);
    let b = (l.plane as u32 * LEVELS + l.level) * e.units();
    // SAFETY: the caller's.
    unsafe {
        e.txs
            .add((b + e.unit(l.at[0] >> lw, l.at[1] >> lh)) as usize)
    }
}

/// Row `i` of the levels [`part_levels`] chose, up to the block's end.
///
/// # Safety
/// See [`EncPicture`]; the block is the caller's.
#[inline(always)]
pub(crate) unsafe fn keep_row(e: &EncPicture, l: &Lines, i: u32, eob: u32) {
    let bwl = l.t.log2w.min(5);
    // SAFETY: a row of the block's levels, and its places in the scan.
    unsafe {
        let at = e.at(l.plane, l.level, l.at[0], l.at[1] + i);
        let (from, to) = (get(&e.pred, l.plane).add(at), get(&e.lev, l.plane).add(at));
        let rank = (&raw const (*e.fixed).rank).cast::<u16>();
        let mut k = 0;
        while k < 1u32 << bwl {
            let c = u32::from(load(rank, l.t.scan + (i << bwl) + k));
            *to.add(k as usize) = if c < eob {
                *from.add(k as usize) as i16
            } else {
                0
            };
            k += 1;
        }
    }
}

/// Row `i` of a block's levels, dequantised (7.12.3) and through the
/// inverse row transform (7.13.3), left where the coefficients were.
///
/// # Safety
/// See [`EncPicture`]; the block is the caller's.
#[inline(always)]
pub(crate) unsafe fn inverse_row(
    e: &EncPicture,
    plane: usize,
    level: u32,
    t: &TxInfo,
    [x0, y0]: [u32; 2],
    tx_type: u8,
    i: u32,
) {
    let w = 1u32 << t.log2w;
    let (dc_q, ac_q) = steps(e, plane);
    let limit = 1i32 << (7 + e.pic.bit_depth);
    let rect = t.log2w.abs_diff(t.log2h) == 1;
    let (kind, _) = kinds(tx_type);
    let mut x = [0i32; 64];
    let mut any = false;
    // SAFETY: a row of the block.
    unsafe {
        let at = e.at(plane, level, x0, y0 + i);
        let lev = get(&e.lev, plane).add(at);
        let to = get(&e.coef, plane).add(at).cast::<i32>();
        let mut j = 0;
        while j < w.min(32) {
            let l = i32::from(*lev.add(j as usize));
            if l != 0 {
                let q = if i == 0 && j == 0 { dc_q } else { ac_q };
                let m = ((l.unsigned_abs().wrapping_mul(q) & 0xFF_FFFF) >> t.q_shift) as i32;
                let v = (if l < 0 { -m } else { m }).clip(-limit, limit - 1);
                x[(j & 63) as usize] = if rect {
                    ((i64::from(v) * 2896 + 2048) >> 12) as i32
                } else {
                    v
                };
                any = true;
            }
            j += 1;
        }
        if any {
            transform(&mut x, kind, t.log2w, own(e.pic.bit_depth + 8, x0));
        }
        j = 0;
        while j < w {
            *to.add(j as usize) = round2(x[(j & 63) as usize], t.row_shift);
            j += 1;
        }
    }
}

/// Column `i` of what [`inverse_row`] left, through the inverse column
/// transform and added to the picture.
///
/// # Safety
/// See [`EncPicture`]; the block is the caller's, its rows done.
#[inline(always)]
pub(crate) unsafe fn inverse_column(
    e: &EncPicture,
    plane: usize,
    level: u32,
    t: &TxInfo,
    [x0, y0]: [u32; 2],
    tx_type: u8,
    i: u32,
) {
    let h = 1u32 << t.log2h;
    let (_, kind) = kinds(tx_type);
    let r = own((e.pic.bit_depth + 6).max(16), x0);
    let (lo, hi) = (-(1i32 << (r - 1)), (1i32 << (r - 1)) - 1);
    let max = e.pic.max();
    let mut x = [0i32; 64];
    // SAFETY: a column of the block.
    unsafe {
        let from = get(&e.coef, plane)
            .add(e.at(plane, level, x0 + i, y0))
            .cast::<i32>();
        let stride = get(&e.stride, plane);
        let mut j = 0;
        while j < h.min(32) {
            x[(j & 63) as usize] = (*from.add((j * stride) as usize)).clip(lo, hi);
            j += 1;
        }
        transform(&mut x, kind, t.log2h, r);
        j = 0;
        while j < h {
            let to = e.pic.at(plane, x0 + i, y0 + j);
            *to = (i32::from(*to) + round2(x[(j & 63) as usize], 4)).clip(0, max) as u16;
            j += 1;
        }
    }
}

/// What an item of the kernels below works on: a block and the lines of
/// it that are the item's.
pub(crate) struct Lines<'a> {
    pub t: &'a TxInfo,
    pub plane: usize,
    pub level: u32,
    /// The block's first sample, and its place among its plane's blocks by
    /// level.
    pub at: [u32; 2],
    pub block: Cand,
    pub tx_type: u8,
    pub first: u32,
    pub count: u32,
}

/// The items of these kernels are the units of [`EncPicture::todo`], for
/// each plane: those of the blocks that may be, or in a second pass those
/// to be done again ([`av1_enc_convert`]). `per` picks the lines a block
/// has for its units to share: its columns or its rows.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn trial_item(e: &EncPicture, item: u32, per: fn(&TxInfo) -> u32) -> Option<Lines<'_>> {
    let all = e.tried(false).max(1);
    let again = item >= 3 * all;
    let (i, all) = if again {
        (item - 3 * all, e.units().max(1))
    } else {
        (item, all)
    };
    // SAFETY: the list, and a block of the level.
    unsafe {
        let (level, u) = e.todo_item(again, i % all)?;
        let (ux, uy) = e.place(u);
        let block = load(e.cands, e.block(level, ux, uy));
        lines_of(e, (i / all) as usize, level, [ux, uy], block, per)
    }
}

/// The lines, of those `per` says a block has, that are a unit's.
///
/// # Safety
/// See [`EncPicture`]; the block is the unit's.
#[inline(always)]
pub(crate) unsafe fn lines_of(
    e: &EncPicture,
    plane: usize,
    level: u32,
    [ux, uy]: [u32; 2],
    block: Cand,
    per: fn(&TxInfo) -> u32,
) -> Option<Lines<'_>> {
    let n = 1u32 << level;
    let (bx, by) = (ux & !(n - 1), uy & !(n - 1));
    // SAFETY: the table.
    let t = unsafe { &(*e.fixed).tx[usize::from(plane > 0)][(level & 3) as usize] };
    let lines = per(t);
    let share = (lines >> (2 * level)).max(1);
    let first = ((uy - by) * n + ux - bx) * share;
    if first >= lines {
        return None;
    }
    let tx_type = match (block.kind, plane) {
        (KIND_INTRA, 1..) => intra_tx_type(t, block.uv_mode),
        (KIND_INTRA, _) => block.tx_type,
        _ => 0,
    };
    let (lw, lh) = e.unit_shift(plane);
    Some(Lines {
        t,
        plane,
        level,
        at: [bx << lw, by << lh],
        block,
        tx_type,
        first,
        count: share,
    })
}

/// The column transforms of the trial predictions' residuals.
///
/// # Safety
/// See [`EncPicture`]; the predictions are made.
pub unsafe fn av1_enc_columns(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = trial_item(e, item, |t| 1 << t.log2w) else {
            return;
        };
        let from = get(&e.pred, l.plane).add(e.at(l.plane, l.level, l.at[0], l.at[1]));
        let stride = get(&e.stride, l.plane);
        let mut i = l.first;
        while i < l.first + l.count {
            forward_column(e, l.plane, l.level, l.t, l.at, l.tx_type, i, from, stride);
            i += 1;
        }
    }
}

/// The row transforms after [`av1_enc_columns`].
///
/// # Safety
/// See [`EncPicture`]; the columns are done.
pub unsafe fn av1_enc_rows(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = trial_item(e, item, |t| 1 << t.log2h.min(5)) else {
            return;
        };
        let mut i = l.first;
        while i < l.first + l.count {
            forward_row(e, l.plane, l.level, l.t, l.at, l.tx_type, i);
            i += 1;
        }
    }
}

/// The levels of a trial's transform block.
///
/// # Safety
/// See [`EncPicture`]; the rows are done.
pub unsafe fn av1_enc_quantise(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = trial_item(e, item, |_| 1) else {
            return;
        };
        let mut out = quantise(e, l.plane, l.level, l.t, l.at);
        if l.t.log2w.max(l.t.log2h) == 6 {
            // Of 64 coefficients the last 32 are not coded: their energy is
            // the residual's own less the others'.
            let (w, h) = (1u32 << l.t.log2w, 1u32 << l.t.log2h);
            let from = get(&e.pred, l.plane).add(e.at(l.plane, l.level, l.at[0], l.at[1]));
            let mut s = 0f32;
            let mut i = 0;
            while i < w * h {
                let (x, y) = (i % w, i / w);
                let d = i32::from(*e.est.at(l.plane, l.at[0] + x, l.at[1] + y))
                    - i32::from(*from.add((y * get(&e.stride, l.plane) + x) as usize));
                s += (d * d) as f32;
                i += 1;
            }
            let lost = (s * get(&e.weight, l.plane) - out.zero).max(0.0);
            out.zero += lost;
            out.cost += lost;
        }
        // (The item of a block's first line has its first unit.)
        let (lw, lh) = e.unit_shift(l.plane);
        let u = e.unit(l.at[0] >> lw, l.at[1] >> lh);
        *e.txs
            .add(((l.plane as u32 * LEVELS + l.level) * e.units() + u) as usize) = out;
    }
}

/// The lines of a block of the picture as it is decided that are an
/// item's: the units of each plane, for all blocks and again for those
/// done again. Only blocks predicted from other pictures, with a residual.
///
/// # Safety
/// See [`EncPicture`]; the blocks are decided.
#[inline(always)]
unsafe fn final_item(e: &EncPicture, item: u32, per: fn(&TxInfo) -> u32) -> Option<Lines<'_>> {
    let units = e.units();
    let (again, plane, u) = (item / (3 * units).max(1), item / units % 3, item % units);
    let (ux, uy) = e.place(u);
    // SAFETY: a unit of the grid.
    unsafe {
        let level = u32::from(load(e.map, u)).min(3);
        let first = !((1u32 << level) - 1);
        if plane >= e.pic.num_planes || !e.fits(level, ux & first, uy & first) {
            return None;
        }
        let block = load(e.cands, e.block(level, ux, uy));
        if again != 0 && block.redo == 0 {
            return None;
        }
        let l = lines_of(e, plane as usize, level, [ux, uy], block, per)?;
        let eob = load(e.txs, plane * LEVELS * units + e.block(level, ux, uy)).eob;
        (l.block.kind != KIND_INTRA && eob > 0).then_some(l)
    }
}

/// The inverse row transforms of the inter blocks' residuals.
///
/// # Safety
/// See [`EncPicture`]; the blocks are decided.
pub unsafe fn av1_enc_inverse_rows(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = final_item(e, item, |t| 1 << t.log2h.min(5)) else {
            return;
        };
        let mut i = l.first;
        while i < l.first + l.count {
            inverse_row(e, l.plane, l.level, l.t, l.at, l.tx_type, i);
            i += 1;
        }
    }
}

/// The inverse column transforms of the inter blocks' residuals, added to
/// their predictions in the picture.
///
/// # Safety
/// See [`EncPicture`]; the rows are done, and the predictions there.
pub unsafe fn av1_enc_inverse_columns(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let Some(l) = final_item(e, item, |t| 1 << t.log2w) else {
            return;
        };
        let mut i = l.first;
        while i < l.first + l.count {
            inverse_column(e, l.plane, l.level, l.t, l.at, l.tx_type, i);
            i += 1;
        }
    }
}
