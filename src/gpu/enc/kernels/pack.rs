//! What the CPU is told: the blocks and their levels, as short as they
//! are few.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::av1_dec::{at_mut, get, load};
use super::filter::cdef_set;
use super::{EncPicture, LEVELS, RECORD};

/// Puts a block out, at the next place there is: [`RECORD`] words of what
/// it is, then for each plane with a residual a bit for each coefficient
/// up to its end that says whether it is zero, and the ones that are not.
/// The order the blocks come in is no order, and each says where it is.
///
/// # Safety
/// See [`EncPicture`]; the picture is done.
pub unsafe fn av1_enc_pack(e: &EncPicture, item: u32) {
    let units = e.units();
    let (ux, uy) = e.place(item);
    // SAFETY: the unit's level, and its block if it is its first; the
    // words at the place it is given.
    unsafe {
        let level = u32::from(load(e.map, item));
        if (ux | uy) & ((1 << level) - 1) != 0 || !e.fits(level, ux, uy) {
            return;
        }
        let c = load(e.blocks, item);
        let mut words = RECORD;
        let mut ends = [0u32; 3];
        let mut plane = 0;
        while plane < e.pic.num_planes as usize {
            let eob = load(e.txs, (plane as u32 * LEVELS + level) * units + item).eob;
            *at_mut(&mut ends, plane) = eob;
            words += eob.div_ceil(16);
            let mut i = 0;
            while i < eob {
                words += u32::from(level_at(e, plane, level, [ux, uy], i) != 0);
                i += 1;
            }
            plane += 1;
        }
        let at = AtomicU32::from_ptr(&raw mut (*e.state).words).fetch_add(words, Ordering::Relaxed);
        let out = e.out.add(at as usize);
        let set = if c.skip == 0 { cdef_set(e, ux, uy) } else { 0 };
        let head: [u32; RECORD as usize] = [
            item,
            item >> 16,
            level
                | u32::from(c.kind) << 2
                | u32::from(c.skip) << 4
                | set << 5
                | u32::from(c.tx_type) << 8,
            u32::from(c.refs[0]) | u32::from(c.refs[1]) << 8,
            u32::from(c.mode) | ((c.angle + 3) as u32) << 8,
            u32::from(c.uv_mode) | ((c.uv_angle + 3) as u32) << 8,
            u32::from(c.cfl[0] as u8) | u32::from(c.cfl[1] as u8) << 8,
            c.mv[0],
            c.mv[0] >> 16,
            c.mv[1],
            c.mv[1] >> 16,
            ends[0],
            ends[1],
            ends[2],
        ];
        let mut i = 0;
        while i < RECORD {
            *out.add(i as usize) = get(&head, i as usize) as u16;
            i += 1;
        }
        plane = 0;
        while plane < 3 {
            let mask = i;
            i += ends[plane].div_ceil(16);
            let mut bits = 0u16;
            let mut k = 0;
            while k < ends[plane] {
                let l = level_at(e, plane, level, [ux, uy], k);
                if l != 0 {
                    bits |= 1 << (k & 15);
                    *out.add(i as usize) = l as u16;
                    i += 1;
                }
                if k & 15 == 15 || k + 1 == ends[plane] {
                    *out.add((mask + k / 16) as usize) = bits;
                    bits = 0;
                }
                k += 1;
            }
            plane += 1;
        }
    }
}

/// The level at a place of a block's scan.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn level_at(e: &EncPicture, plane: usize, level: u32, [ux, uy]: [u32; 2], i: u32) -> i16 {
    let (lw, lh) = e.unit_shift(plane);
    // SAFETY: the caller's.
    unsafe {
        let t = &(*e.fixed).tx[usize::from(plane > 0)][level as usize & 3];
        let p = u32::from(load((&raw const (*e.fixed).scan).cast::<u16>(), t.scan + i));
        let bwl = t.log2w.min(5);
        let (row, col) = (p >> bwl, p & ((1 << bwl) - 1));
        *get(&e.lev, plane).add(e.at(plane, level, (ux << lw) + col, (uy << lh) + row))
    }
}
