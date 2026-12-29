//! What each block is: the best prediction of each size, tried with its
//! residual, then the sizes, from the smallest up.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::av1_dec::{Clip, INTRA_CFL, Intra, at_mut, get, intra_piece, load};
use super::motion::{average_of, best_mvs, pair_of, pred_from};
use super::{
    Cand, EncPicture, KIND_COMPOUND, KIND_INTRA, KIND_SINGLE, LEVELS, SEARCH_STAGES, intra_command,
    predict_unit,
};

/// The prediction of each block that its luma, transformed, and its bits
/// say is best: from one reference, from two, or intra.
///
/// # Safety
/// See [`EncPicture`]; the searches are done.
pub unsafe fn av1_enc_choose(e: &EncPicture, item: u32) {
    let units = e.units();
    let (level, u) = (item / units, item % units);
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    if (ux | uy) & (n - 1) != 0 || !e.fits(level, ux, uy) {
        return;
    }
    let b = level * units + u;
    // SAFETY: the costs, and this block's of the arrays by level.
    unsafe {
        let costs = &*e.costs;
        let intra = level <= e.top_intra;
        if e.refs == 0 {
            *e.cands.add(b as usize) = load(e.intra, b);
            return;
        }
        let l = e.lambda_satd;
        let mut inter = Cand {
            kind: KIND_SINGLE,
            ..Cand::default()
        };
        let mut best = f32::MAX;
        let mut k = 0;
        while k < e.refs {
            let bits = get(&costs.reference, k as usize) + costs.compound[0];
            let j = load(e.best, k * LEVELS * units + b) + l * bits;
            if j < best {
                best = j;
                inter.refs = [k as u8, 0];
            }
            k += 1;
        }
        inter.mv = [best_mvs(e, level, ux, uy, inter.refs)[0], 0];
        inter.bits = costs.inter[1]
            + get(&costs.reference, inter.refs[0] as usize)
            + costs.compound[0]
            + search_bits(e, u32::from(inter.refs[0]), level, [ux, uy], inter.mv[0]);
        if e.pairs != 0 {
            let refs = pair_of(e, level, ux, uy);
            let mut s = 0u32;
            let mut i = 0;
            while i < n * n {
                s += load(e.pair, level * units + e.unit(ux + i % n, uy + i / n));
                i += 1;
            }
            let v = best_mvs(e, level, ux, uy, refs);
            let bits = costs.compound[1]
                + get(&costs.reference, refs[0] as usize)
                + get(&costs.reference, refs[1] as usize)
                + search_bits(e, u32::from(refs[0]), level, [ux, uy], v[0])
                + search_bits(e, u32::from(refs[1]), level, [ux, uy], v[1]);
            let j = s as f32 + l * bits;
            if j < best {
                best = j;
                inter = Cand {
                    kind: KIND_COMPOUND,
                    refs,
                    mv: v,
                    bits: costs.inter[1] + bits,
                    ..Cand::default()
                };
            }
        }
        *e.inter.add(b as usize) = inter;
        let mut chosen = inter;
        let mut all = best + l * costs.inter[1];
        if intra {
            let mut c = load(e.intra, b);
            c.bits += costs.inter[0];
            let j = load(e.cost, b) * e.intra_look + l * costs.inter[0];
            if j < all {
                chosen = c;
                all = j;
            }
        }
        *e.cost.add(b as usize) = all;
        *e.cands.add(b as usize) = chosen;
    }
}

/// Which blocks of a 64x64 are worth working out the residual of: not one
/// that looks much worse than what it can be split in, nor what is in one
/// that looks much better than that.
///
/// # Safety
/// See [`EncPicture`]; the predictions are chosen.
pub unsafe fn av1_enc_prune(e: &EncPicture, item: u32) {
    /// Where each level starts in `least`.
    const FROM: [u32; 4] = [0, 64, 80, 84];
    let across = (e.gw / 8).max(1);
    let (sx, sy) = (item % across * 8, item / across * 8);
    // The least a block looks to cost whole or split, the levels one after
    // the other.
    let mut least = [0f32; 85];
    // Whether a block is worth trying, and whether splitting it is.
    let mut whole = [0u32; 3];
    let mut split = [0u32; 3];
    let mut level = 0;
    while level < LEVELS {
        let side = 8u32 >> level;
        let mut i = 0;
        while i < side * side {
            let (x, y) = (i % side, i / side);
            let (ux, uy) = (sx + (x << level), sy + (y << level));
            let at = get(&FROM, level as usize) + i;
            let (word, bit) = (at as usize >> 5, 1u32 << (at & 31));
            let mut parts = f32::MAX;
            if level > 0 {
                let below = get(&FROM, level as usize - 1);
                let first = below + (y * 2) * side * 2 + x * 2;
                parts = get(&least, first as usize)
                    + get(&least, first as usize + 1)
                    + get(&least, (first + side * 2) as usize)
                    + get(&least, (first + side * 2) as usize + 1);
            }
            let mut j = f32::MAX;
            if ux >= e.uw || uy >= e.uh {
                (j, parts) = (0.0, 0.0);
            } else if e.fits(level, ux, uy) {
                // SAFETY: a block's cost.
                j = unsafe { load(e.cost, level * e.units() + e.unit(ux, uy)) };
                if j <= parts * get(&e.slack, level as usize) {
                    *at_mut(&mut whole, word) |= bit;
                }
            }
            if parts <= j * e.slack[0] {
                *at_mut(&mut split, word) |= bit;
            }
            *at_mut(&mut least, at as usize) = j.min(parts);
            i += 1;
        }
        level += 1;
    }
    // From the largest down, those not in a block that is left whole.
    let mut open = [0u32; 3];
    *at_mut(&mut open, 2) = 1 << 20;
    let mut level = LEVELS;
    while level > 0 {
        level -= 1;
        let side = 8u32 >> level;
        let mut i = 0;
        while i < side * side {
            let (x, y) = (i % side, i / side);
            let (ux, uy) = (sx + (x << level), sy + (y << level));
            let at = get(&FROM, level as usize) + i;
            let (word, bit) = (at as usize >> 5, 1u32 << (at & 31));
            let is_open = get(&open, word) & bit != 0;
            let tried = is_open && get(&whole, word) & bit != 0;
            // SAFETY: a block's of the arrays by level.
            unsafe {
                if tried {
                    e.put_to_do(false, level, ux, uy);
                } else if ux < e.uw && uy < e.uh {
                    let b = level * e.units() + e.unit(ux, uy);
                    (*e.txs.add(b as usize)).cost = f32::MAX;
                }
            }
            if is_open && level > 0 && get(&split, word) & bit != 0 {
                let below = get(&FROM, level as usize - 1);
                let mut k = 0;
                while k < 4 {
                    let at = below + (y * 2 + k / 2) * side * 2 + x * 2 + k % 2;
                    *at_mut(&mut open, at as usize >> 5) |= 1 << (at & 31);
                    k += 1;
                }
            }
            i += 1;
        }
    }
}

/// The bits of a block's vector among the ones the search ended with.
///
/// # Safety
/// The search is done.
#[inline(always)]
unsafe fn search_bits(e: &EncPicture, k: u32, level: u32, at: [u32; 2], v: u32) -> f32 {
    let from = get(&e.mvs, (SEARCH_STAGES as usize - 1) & 1);
    // SAFETY: the caller's.
    unsafe { super::motion::vector_bits(e, from, k, level, at, v) }
}

/// The unit's part of the prediction of the block of a level it is in, in
/// every plane: from the references, as it will be; or from the source
/// around the block, about as it will be.
///
/// # Safety
/// See [`EncPicture`]; the predictions are chosen.
pub unsafe fn av1_enc_predict(e: &EncPicture, item: u32) {
    let all = e.tried(false);
    let again = item >= all;
    // SAFETY: the list.
    let Some((level, u)) = (unsafe { e.todo_item(again, if again { item - all } else { item }) })
    else {
        return;
    };
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    let (bx, by) = (ux & !(n - 1), uy & !(n - 1));
    // SAFETY: a block of the level.
    let c = unsafe { load(e.cands, e.block(level, ux, uy)) };
    let max = e.pic.max();
    let mut plane = 0;
    while plane < e.pic.num_planes as usize {
        let (lw, lh) = e.unit_shift(plane);
        let (w, h) = (1u32 << lw, 1u32 << lh);
        let (x, y) = (ux << lw, uy << lh);
        let stride = get(&e.stride, plane);
        // SAFETY: the unit's own samples of the predictions by level.
        unsafe {
            let to = get(&e.pred, plane).add(e.at(plane, level, x, y));
            if c.kind == KIND_INTRA {
                let (mode, angle, alpha) = if plane == 0 {
                    (c.mode, c.angle, 0)
                } else {
                    (c.uv_mode, c.uv_angle, get(&c.cfl, plane - 1))
                };
                let command: Intra =
                    intra_command(e, plane, level, [bx, by], mode, angle, alpha, false);
                debug_assert!(command.mode != INTRA_CFL || plane > 0);
                let (ox, oy) = (x - u32::from(command.x), y - u32::from(command.y));
                intra_piece(&e.est, &command, [ox, oy, ox + w, oy + h], |i, j, v| {
                    *to.add(((j - oy) * stride + i - ox) as usize) = v.clip(0, max) as u16;
                });
            } else {
                // (A side of 4 has filters of its own.)
                let small = [n * w == 4, n * h == 4];
                let mut d = [0i32; 64];
                if c.kind == KIND_COMPOUND {
                    average_of(e, plane, [x, y], c.refs, c.mv, small, [w, h], &mut d);
                } else {
                    let p = pred_from(e, plane, [x, y], c.refs[0], c.mv[0], small);
                    predict_unit(e, plane, &p, false, [w, h], &mut d);
                }
                let mut i = 0;
                while i < w * h {
                    let (i0, j0) = (i % w, i / w);
                    *to.add((j0 * stride + i0) as usize) =
                        d[(j0 * 8 + i0) as usize & 63].clip(0, max) as u16;
                    i += 1;
                }
            }
        }
        plane += 1;
    }
}

/// Whether a block is best left whole or split, and what that costs; and
/// whether its residual is worth its bits at all. The items of a level run
/// after those of the level below.
///
/// # Safety
/// See [`EncPicture`]; the levels' residuals are quantised.
pub unsafe fn av1_enc_partition(e: &EncPicture, item: u32) {
    let units = e.units();
    let (level, u) = (item / units, item % units);
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    if (ux | uy) & (n - 1) != 0 {
        return;
    }
    let b = level * units + u;
    // SAFETY: the costs, this block's of the arrays by level, and those of
    // the blocks a level below in it.
    unsafe {
        let costs = &*e.costs;
        let mut parts = 0f32;
        if level > 0 {
            let half = n / 2;
            let mut i = 0;
            while i < 4 {
                let (x, y) = (ux + (i & 1) * half, uy + (i >> 1) * half);
                if x < e.uw && y < e.uh {
                    parts += load(e.cost, (level - 1) * units + e.unit(x, y));
                }
                i += 1;
            }
            parts += e.lambda * costs.split[level as usize & 3];
        }
        let mut whole = f32::MAX;
        // (One not tried is not in the running.)
        #[allow(
            clippy::float_cmp,
            reason = "the value itself, stored as the mark of a block not tried"
        )]
        if e.fits(level, ux, uy) && load(e.txs, b).cost != f32::MAX {
            let c = &mut *e.cands.add(b as usize);
            let (mut coded, mut zero) = (0f32, 0f32);
            let mut plane = 0;
            while plane < e.pic.num_planes {
                let t = load(e.txs, plane * LEVELS * units + b);
                coded += t.cost;
                zero += t.zero;
                plane += 1;
            }
            coded += e.lambda * costs.skip[0];
            zero += e.lambda * costs.skip[1];
            c.skip = u8::from(zero <= coded);
            whole = coded.min(zero) + e.lambda * (c.bits + costs.whole[level as usize & 3]);
        }
        if level == 0 {
            parts = f32::MAX;
        }
        let split = level > 0 && parts < whole;
        *e.split.add(b as usize) = u8::from(split);
        *e.cost.add(b as usize) = parts.min(whole);
    }
}

/// The level of the block a unit is in, as the sizes were decided; and at
/// a block's first unit the block.
///
/// # Safety
/// See [`EncPicture`]; every level is decided.
pub unsafe fn av1_enc_map(e: &EncPicture, item: u32) {
    let units = e.units();
    let (ux, uy) = e.place(item);
    let mut level = LEVELS - 1;
    // SAFETY: this unit's, and its blocks' of the arrays by level.
    unsafe {
        while level > 0 {
            let first = !((1u32 << level) - 1);
            let b = e.block(level, ux, uy);
            if e.fits(level, ux & first, uy & first) && load(e.split, b) == 0 {
                break;
            }
            level -= 1;
        }
        *e.map.add(item as usize) = level as u8;
        if item == 0 {
            // (No wave yet, and the first starts the list.)
            let mut i = 0;
            while i < 4 {
                *e.waves.add(i) = 0;
                i += 1;
            }
        }
        let n = 1u32 << level;
        if (ux | uy) & (n - 1) != 0 || !e.fits(level, ux, uy) {
            return;
        }
        let b = level * units + item;
        let c = load(e.cands, b);
        *e.blocks.add(item as usize) = c;
        *e.done.add(item as usize) = if c.kind == KIND_INTRA { u32::MAX } else { 0 };
        if c.kind == KIND_INTRA {
            AtomicU32::from_ptr(&raw mut (*e.state).waiting).fetch_add(1, Ordering::Relaxed);
        } else if c.skip != 0 {
            no_residual(e, b);
        }
    }
}

/// A block's residual dropped.
///
/// # Safety
/// The block is the caller's.
#[inline(always)]
unsafe fn no_residual(e: &EncPicture, b: u32) {
    let mut plane = 0;
    while plane < e.pic.num_planes {
        // SAFETY: the block's.
        unsafe { (*e.txs.add((plane * LEVELS * e.units() + b) as usize)).eob = 0 };
        plane += 1;
    }
}

/// A unit's prediction from other pictures, of the block it is in, into
/// the picture.
///
/// # Safety
/// See [`EncPicture`]; the blocks are decided.
pub unsafe fn av1_enc_copy(e: &EncPicture, item: u32) {
    let units = e.units();
    let (again, plane, u) = (
        item / (3 * units).max(1) != 0,
        (item / units % 3) as usize,
        item % units,
    );
    let (ux, uy) = e.place(u);
    if plane >= e.pic.num_planes as usize {
        return;
    }
    // SAFETY: the unit's level and block, and its samples.
    unsafe {
        let level = u32::from(load(e.map, u));
        let first = !((1u32 << level) - 1);
        if !e.fits(level, ux & first, uy & first) {
            return;
        }
        let c = load(e.cands, e.block(level, ux, uy));
        if c.kind == KIND_INTRA || (again && c.redo == 0) {
            return;
        }
        let (lw, lh) = e.unit_shift(plane);
        let (x, y) = (ux << lw, uy << lh);
        let from = get(&e.pred, plane).add(e.at(plane, level, x, y));
        let mut i = 0;
        while i < 1 << (lw + lh) {
            let (i0, j0) = (i & ((1 << lw) - 1), i >> lw);
            *e.pic.at(plane, x + i0, y + j0) =
                *from.add((j0 * get(&e.stride, plane) + i0) as usize);
            i += 1;
        }
    }
}

/// The intra blocks of an inter picture whose turn did not come in the
/// rounds it has: made the best inter prediction found for them, to be
/// done again. (No block done depends on one that is not.)
///
/// # Safety
/// See [`EncPicture`]; the rounds are over.
pub unsafe fn av1_enc_convert(e: &EncPicture, item: u32) {
    let (ux, uy) = e.place(item);
    // SAFETY: the unit's level, and its block if it is its first.
    unsafe {
        let level = u32::from(load(e.map, item));
        if (ux | uy) & ((1 << level) - 1) != 0 || !e.fits(level, ux, uy) {
            return;
        }
        let b = (level * e.units() + item) as usize;
        let c = &mut *e.cands.add(b);
        c.redo = 0;
        if *e.done.add(item as usize) != u32::MAX {
            return;
        }
        *c = load(e.inter, b as u32);
        c.redo = 1;
        e.put_to_do(true, level, ux, uy);
        AtomicU32::from_ptr(&raw mut (*e.state).waiting).fetch_sub(1, Ordering::Relaxed);
        AtomicU32::from_ptr(&raw mut (*e.state).rounds).fetch_max(u32::MAX, Ordering::Relaxed);
        *e.blocks.add(item as usize) = *c;
    }
}

/// A block's `skip`, once all its residual is known.
///
/// # Safety
/// See [`EncPicture`]; the picture is reconstructed.
pub unsafe fn av1_enc_finish(e: &EncPicture, item: u32) {
    let units = e.units();
    let (ux, uy) = e.place(item);
    // SAFETY: the unit's level, and its block if it is its first.
    unsafe {
        let level = u32::from(load(e.map, item));
        if (ux | uy) & ((1 << level) - 1) != 0 || !e.fits(level, ux, uy) {
            return;
        }
        let mut any = 0;
        let mut plane = 0;
        while plane < e.pic.num_planes {
            any |= load(e.txs, (plane * LEVELS + level) * units + item).eob;
            plane += 1;
        }
        (*e.blocks.add(item as usize)).skip = u8::from(any == 0);
    }
}
