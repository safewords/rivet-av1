//! The source, the small pictures, and the motion search.

use super::super::av1_dec::{Clip, Pred, SUBPEL_FILTERS, at_mut, get, load, predict, round2};
use super::{EncPicture, LEVELS, SIDES, TRIES, difference_bits, mv, mv_yx, pairs, satd};

/// One unit of one plane of the source, from the caller's samples to 16
/// bits, the last row and column repeated past the picture's edge.
///
/// # Safety
/// See [`EncPicture`]: its addresses hold what they are named for.
pub unsafe fn av1_enc_source(e: &EncPicture, item: u32) {
    let (plane, u) = ((item / e.units()) as usize, item % e.units());
    let (lw, lh) = e.unit_shift(plane);
    let (ux, uy) = e.place(u);
    let (x0, y0) = (ux << lw, uy << lh);
    let (w, h) = (get(&e.w, plane), get(&e.h, plane));
    let raw = get(&e.raw, plane);
    let mut y = y0;
    while y < y0 + (1 << lh) {
        let row = y.min(h - 1) * get(&e.raw_stride, plane);
        let mut x = x0;
        while x < x0 + (1 << lw) {
            let at = (row + x.min(w - 1) * e.raw_bytes) as usize;
            // SAFETY: a sample of the caller's, and one of the plane.
            unsafe {
                let mut v = u16::from(*raw.add(at));
                if e.raw_bytes == 2 {
                    v |= u16::from(*raw.add(at + 1)) << 8;
                }
                *e.est.at(plane, x, y) = v;
            }
            x += 1;
        }
        y += 1;
    }
}

/// A unit of luma at half and a quarter of its size: the source's, or in
/// the second picture of items the reconstruction's.
///
/// # Safety
/// See [`EncPicture`].
pub unsafe fn av1_enc_small(e: &EncPicture, item: u32) {
    let (which, u) = (item / e.units(), item % e.units());
    let (ux, uy) = e.place(u);
    let (from, to) = if which == 0 {
        (e.est.cur[0], &e.src_small)
    } else {
        (e.pic.cdef[0], &e.cur_small)
    };
    let mut size = 0;
    while size < 2 {
        let step = 2u32 << size;
        let n = 8 / step;
        let mut i = 0;
        while i < n * n {
            let (x, y) = (ux * n + i % n, uy * n + i / n);
            let mut s = step * step / 2;
            let mut k = 0;
            while k < step * step {
                // SAFETY: a sample of the unit.
                s += u32::from(unsafe {
                    *from.add(
                        ((y * step + k / step) * e.pic.stride[0] + x * step + k % step) as usize,
                    )
                });
                k += 1;
            }
            // SAFETY: this unit's of the small picture.
            unsafe {
                *get(to, size).add((y * get(&e.small_stride, size) + x) as usize) =
                    (s / (step * step)) as u16;
            }
            i += 1;
        }
        size += 1;
    }
}

/// `Subpel_Filters` of a regular filter half way between two samples, of
/// samples `at` -2 to 3 of the first: rounded and not yet clamped.
#[inline(always)]
fn half_way(at: impl Fn(i32) -> i32) -> i32 {
    (2 * (at(-2) + at(3)) - 14 * (at(-1) + at(2)) + 76 * (at(0) + at(1)) + 64) >> 7
}

/// A unit of the reconstruction's luma half a sample to the right, or
/// below; then, in items after all of those, both. What the search
/// compares between samples: predictions are filtered from the samples
/// themselves.
///
/// # Safety
/// See [`EncPicture`]; the picture is filtered, and for both the first of
/// these planes is made.
pub unsafe fn av1_enc_halves(e: &EncPicture, item: u32) {
    let (which, u) = ((item / e.units()) as usize, item % e.units());
    let (ux, uy) = e.place(u);
    let (from, stride, to) = if which < 2 {
        (
            e.pic.cdef[0].cast_const(),
            e.pic.stride[0],
            get(&e.cur_half, which),
        )
    } else {
        (e.cur_half[0].cast_const(), e.stride[0], e.cur_half[2])
    };
    let (last_x, last_y) = (e.w[0] as i32 - 1, e.h[0] as i32 - 1);
    let mut i = 0;
    while i < 64u32 {
        let (x, y) = ((ux * 8 + (i & 7)) as i32, (uy * 8 + (i >> 3)) as i32);
        let (dx, dy) = if which == 0 { (1, 0) } else { (0, 1) };
        let v = half_way(|k| {
            let (x, y) = ((x + k * dx).clip(0, last_x), (y + k * dy).clip(0, last_y));
            // SAFETY: a sample of the picture, or of the plane before.
            unsafe { i32::from(load(from, y as u32 * stride + x as u32)) }
        });
        // SAFETY: the unit's own.
        unsafe {
            *to.add((y as u32 * e.stride[0] + x as u32) as usize) = v.clip(0, e.pic.max()) as u16;
        }
        i += 1;
    }
}

/// Luma of a reference, `v` away: its samples, those half way, and in
/// quarters the average of the two such nearest.
#[derive(Clone, Copy)]
struct Near {
    /// Two planes, and where the unit starts in each.
    from: [*const u16; 2],
    stride: [u32; 2],
    at: [[i32; 2]; 2],
    last: [i32; 2],
    two: bool,
}

/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn near(e: &EncPicture, k: u32, [x, y]: [u32; 2], v: u32) -> Near {
    let r = &e.pic.refs[(k & 7) as usize];
    let (my, mx) = mv_yx(v);
    // In halves, and what is left in quarters.
    let (hx, hy) = (mx >> 2, my >> 2);
    let (qx, qy) = (mx >> 1 & 1, my >> 1 & 1);
    // Of the four about a quarter both ways, the two on a side each.
    let (a, b) = if qx & qy == 1 {
        let odd = (hx ^ hy) & 1;
        ([hx + (1 - odd), hy], [hx + odd, hy + 1])
    } else {
        ([hx, hy], [hx + qx, hy + qy])
    };
    let plane = |[hx, hy]: [i32; 2]| match (hx & 1) | (hy & 1) << 1 {
        0 => (r.planes[0], r.stride[0]),
        i => (
            get(&get(&e.ref_half, k as usize), i as usize - 1),
            e.stride[0],
        ),
    };
    let place = |[hx, hy]: [i32; 2]| [x as i32 + (hx >> 1), y as i32 + (hy >> 1)];
    let ((p, sp), (q, sq)) = (plane(a), plane(b));
    Near {
        from: [p, q],
        stride: [sp, sq],
        at: [place(a), place(b)],
        last: [r.last_x[0], r.last_y[0]],
        two: qx | qy != 0,
    }
}

impl Near {
    /// Whether all of the unit's samples are the plane's own.
    #[inline(always)]
    fn inside(&self) -> bool {
        let one = |k: usize| {
            let [x, y] = self.at[k];
            x >= 0 && y >= 0 && x + 7 <= self.last[0] && y + 7 <= self.last[1]
        };
        one(0) & one(1)
    }

    /// Row `j` of the unit, as [`pairs`] has it, where they are.
    ///
    /// # Safety
    /// See [`near`]; [`Self::inside`] holds.
    #[inline(always)]
    unsafe fn row(&self, j: u32) -> [i32; 4] {
        let one = |k: usize| {
            let [x, y] = self.at[k];
            // SAFETY: eight samples of the plane.
            unsafe { row_of_pairs(self.from[k], (y as u32 + j) * self.stride[k] + x as u32) }
        };
        let a = one(0);
        if !self.two {
            return a;
        }
        let b = one(1);
        // (Sums of 11 bits: what crosses the halves is the bit masked.)
        let mean = |a: i32, b: i32| ((a as u32 + b as u32 + 0x1_0001) >> 1 & 0x7FFF_7FFF) as i32;
        [
            mean(a[0], b[0]),
            mean(a[1], b[1]),
            mean(a[2], b[2]),
            mean(a[3], b[3]),
        ]
    }

    /// The sample at `(i, j)` of the unit.
    ///
    /// # Safety
    /// See [`near`].
    #[inline(always)]
    unsafe fn get(&self, i: u32, j: u32) -> i32 {
        let one = |k: usize| {
            let x = (self.at[k][0] + i as i32).clip(0, self.last[0]) as u32;
            let y = (self.at[k][1] + j as i32).clip(0, self.last[1]) as u32;
            // SAFETY: a sample of the plane.
            unsafe { i32::from(load(self.from[k], y * self.stride[k] + x)) }
        };
        if self.two {
            (one(0) + one(1) + 1) >> 1
        } else {
            one(0)
        }
    }
}

/// Eight samples from element `at` of a plane on, as [`pairs`] has them.
/// They are read as the words of eight bytes they lie in: a card reads
/// those in the time of a sample each.
///
/// # Safety
/// The samples are the plane's, whose address is a multiple of eight, as
/// is that of the word its last sample is in.
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "the plane's address is a multiple of eight (see Safety)"
)]
unsafe fn row_of_pairs(plane: *const u16, at: u32) -> [i32; 4] {
    let shift = (at & 3) * 16;
    // SAFETY: words with a sample each of the eight.
    let (a, b, c) = unsafe {
        let words = plane.cast::<u64>();
        (
            *words.add((at >> 2) as usize),
            *words.add((at >> 2) as usize + 1),
            *words.add(((at + 7) >> 2) as usize),
        )
    };
    // (Shifted twice, so that never by 64.)
    let join = |a: u64, b: u64| (a >> shift) | ((b << 1) << (63 - shift));
    let (p, q) = if shift == 0 {
        (a, b)
    } else {
        (join(a, b), join(b, c))
    };
    let both = |p: u32, q: u32| {
        [
            (p & 0xFFFF | q << 16) as i32,
            (p >> 16 | q & 0xFFFF_0000) as i32,
        ]
    };
    let ([s, t], [u, v]) = (
        both(p as u32, q as u32),
        both((p >> 32) as u32, (q >> 32) as u32),
    );
    [s, t, u, v]
}

/// The absolute differences of two pairs of samples, together.
#[inline(always)]
fn apart(a: i32, b: i32) -> u32 {
    let low = (a & 0xFFFF).abs_diff(b & 0xFFFF);
    low + (a as u32 >> 16).abs_diff(b as u32 >> 16)
}

/// The unit's own samples of the source, as [`pairs`].
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn source_rows(e: &EncPicture, [ux, uy]: [u32; 2]) -> [[i32; 4]; 8] {
    // SAFETY: samples of the source.
    let at = |j: u32| unsafe {
        let at = (uy * 8 + j) * e.est.stride[0] + ux * 8;
        row_of_pairs(e.est.cur[0].cast_const(), at)
    };
    [at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)]
}

/// The transformed difference of the source and a prediction by its rows.
#[inline(always)]
fn against(s: &[[i32; 4]; 8], at: impl Fn(u32) -> [i32; 4]) -> u32 {
    let row = |j: u32, s: &[i32; 4]| {
        let p = at(j);
        [
            s[0].wrapping_sub(p[0]),
            s[1].wrapping_sub(p[1]),
            s[2].wrapping_sub(p[2]),
            s[3].wrapping_sub(p[3]),
        ]
    };
    satd([
        row(0, &s[0]),
        row(1, &s[1]),
        row(2, &s[2]),
        row(3, &s[3]),
        row(4, &s[4]),
        row(5, &s[5]),
        row(6, &s[6]),
        row(7, &s[7]),
    ])
}

/// The absolute differences of a window of a small picture, `(dx, dy)`
/// away in reference `k`: 8 samples wide, or 16 (`half` of 1 or 2), and
/// `rows` rows from `(x0, y0)`, every `step`th. The source's are `own`, or
/// read where they lie past its edges.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn small_sad(
    e: &EncPicture,
    size: usize,
    k: u32,
    [x0, y0, halves, rows, step]: [i32; 5],
    own: Option<&[[i32; 4]; 16]>,
    [dx, dy]: [i32; 2],
    bound: u32,
) -> u32 {
    let stride = get(&e.small_stride, size) as i32;
    let (last_x, last_y) = small_last(e, size);
    let (src, from) = (
        get(&e.src_small, size).cast_const(),
        get(&get(&e.ref_small, k as usize), size),
    );
    let (x, y) = (x0 + dx, y0 + dy);
    let w = halves * 8;
    let inside = x >= 0 && y >= 0 && x + w - 1 <= last_x && y + (rows - 1) * step <= last_y;
    let mut s = 0;
    let mut j = 0;
    while j < rows {
        match own {
            Some(own) if inside => {
                let mut i = 0;
                while i < halves {
                    let at = (y + j * step) * stride + x + i * 8;
                    // SAFETY: samples of the small picture.
                    let b = unsafe { row_of_pairs(from, at as u32) };
                    let a = get(own, (j * halves + i) as usize & 15);
                    s += apart(a[0], b[0]) + apart(a[1], b[1]);
                    s += apart(a[2], b[2]) + apart(a[3], b[3]);
                    i += 1;
                }
            }
            _ => {
                let row = |y: i32| y.clip(0, last_y) * stride;
                let (sy, ry) = (row(y0 + j * step), row(y + j * step));
                let mut i = 0;
                while i < w {
                    let (sx, rx) = ((x0 + i).clip(0, last_x), (x + i).clip(0, last_x));
                    // SAFETY: samples of the small pictures.
                    let (a, b) =
                        unsafe { (*src.add((sy + sx) as usize), *from.add((ry + rx) as usize)) };
                    s += u32::from(a.abs_diff(b));
                    i += 1;
                }
            }
        }
        if s >= bound {
            return s;
        }
        j += 1;
    }
    s
}

/// The last sample of a small picture's rows, and its last row.
#[inline(always)]
fn small_last(e: &EncPicture, size: usize) -> (i32, i32) {
    (
        ((e.uw * 4) >> size) as i32 - 1,
        ((e.uh * 4) >> size) as i32 - 1,
    )
}

/// The source's samples of a window of [`small_sad`], if they are all in
/// the picture.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn small_own(
    e: &EncPicture,
    size: usize,
    [x0, y0, halves, rows, step]: [i32; 5],
    own: &mut [[i32; 4]; 16],
) -> bool {
    let (last_x, last_y) = small_last(e, size);
    if x0 < 0 || y0 < 0 || x0 + halves * 8 - 1 > last_x || y0 + (rows - 1) * step > last_y {
        return false;
    }
    let src = get(&e.src_small, size).cast_const();
    let mut i = 0;
    while i < rows * halves {
        let halves = halves.max(1);
        let y = y0 + i / halves * step;
        let at = y * get(&e.small_stride, size) as i32 + x0 + i % halves * 8;
        // SAFETY: samples of the small picture.
        own[i as usize & 15] = unsafe { row_of_pairs(src, at as u32) };
        i += 1;
    }
    true
}

/// The whole search at a quarter of the size, for one 32x32 of luma and
/// one reference: a window twice as wide, moved into the picture where it
/// can be, and half as high again, every other row.
///
/// # Safety
/// See [`EncPicture`]; the small pictures are made.
pub unsafe fn av1_enc_coarse(e: &EncPicture, item: u32) {
    let (rw, rh) = ((e.gw / 4).max(1), e.gh / 4);
    let (k, r) = (item / (rw * rh).max(1), item % (rw * rh).max(1));
    let (rx, ry) = ((r % rw) as i32, (r / rw) as i32);
    let (last_x, last_y) = small_last(e, 1);
    let window = [
        (rx * 8 - 4).min(last_x - 15).max(0),
        (ry * 8 - 2).min(last_y - 10).max(0),
        2,
        6,
        2,
    ];
    let mut own = [[0i32; 4]; 16];
    // SAFETY: the caller's.
    let own = unsafe { small_own(e, 1, window, &mut own) }.then_some(&own);
    // 96 differences; a sample of a quarter of the size stands for 16.
    let bit = e.lambda_satd / 6.0 / 4.0;
    let mut best = (u32::MAX, 0u32);
    let try_at = |dx: i32, dy: i32, best: &mut (u32, u32)| {
        let toll = (bit * (dx.unsigned_abs() + dy.unsigned_abs()).min(8) as f32) as u32;
        // SAFETY: the caller's.
        let s = unsafe { small_sad(e, 1, k, window, own, [dx, dy], best.0) } + toll;
        if s < best.0 {
            *best = (s, mv(dy * 32, dx * 32));
        }
    };
    try_at(0, 0, &mut best);
    let mut dy = -e.reach[1];
    while dy <= e.reach[1] {
        let mut dx = -e.reach[0];
        while dx <= e.reach[0] {
            try_at(dx, dy, &mut best);
            dx += 1;
        }
        dy += 1;
    }
    // SAFETY: this region's.
    unsafe { *e.coarse.add(item as usize) = best.1 };
}

/// The search at half the size for one 16x16 of luma: around the coarse
/// vectors of the 32x32 it is in and of its neighbours, and around none.
///
/// # Safety
/// See [`EncPicture`]; the coarse search is done.
pub unsafe fn av1_enc_fine(e: &EncPicture, item: u32) {
    let (rw, rh) = ((e.gw / 2).max(1), e.gh / 2);
    let (k, r) = (item / (rw * rh).max(1), item % (rw * rh).max(1));
    let (rx, ry) = ((r % rw) as i32, (r / rw) as i32);
    let (cw, ch) = (e.gw as i32 / 4, e.gh as i32 / 4);
    let window = [rx * 8, ry * 8, 1, 8, 1];
    let mut own = [[0i32; 4]; 16];
    // SAFETY: the caller's.
    let own = unsafe { small_own(e, 0, window, &mut own) }.then_some(&own);
    let coarse = |dx: i32, dy: i32| {
        let (x, y) = ((rx / 2 + dx).clip(0, cw - 1), (ry / 2 + dy).clip(0, ch - 1));
        // SAFETY: a region of the coarse search.
        unsafe { load(e.coarse, k * (cw * ch) as u32 + (y * cw + x) as u32) }
    };
    let mut best = (u32::MAX, 0i32, 0i32);
    let mut c = 0;
    while c < 6 {
        let v = match c {
            0 => 0,
            1 => coarse(0, 0),
            // The neighbours on the side the 16x16 is on, first.
            2 => coarse((rx & 1) * 2 - 1, 0),
            3 => coarse(0, (ry & 1) * 2 - 1),
            4 => coarse(1 - (rx & 1) * 2, 0),
            _ => coarse(0, 1 - (ry & 1) * 2),
        };
        let (y, x) = mv_yx(v);
        let (y, x) = (y / 16, x / 16);
        // SAFETY: the caller's.
        let s = unsafe { small_sad(e, 0, k, window, own, [x, y], best.0) };
        if s < best.0 {
            best = (s, y, x);
        }
        c += 1;
    }
    let (cy, cx) = (best.1, best.2);
    let mut i = 0;
    while i < 25 {
        let (y, x) = (cy + i / 5 - 2, cx + i % 5 - 2);
        // SAFETY: the caller's.
        let s = unsafe { small_sad(e, 0, k, window, own, [x, y], best.0) };
        if s < best.0 {
            best = (s, y, x);
        }
        i += 1;
    }
    // SAFETY: this region's.
    unsafe { *e.fine.add(item as usize) = mv(best.1 * 16, best.2 * 16) };
}

/// The stages of the search at full size.
const FIRST: u32 = 0;
pub const WHOLE: u32 = 1;
const QUARTER: u32 = 3;

/// Which stage, reference, level and unit an item of the search is.
#[inline(always)]
fn search_item(e: &EncPicture, item: u32) -> (u32, u32, u32, u32) {
    let units = e.units();
    let levels = (units * LEVELS).max(1);
    let refs = (levels * e.refs).max(1);
    (
        item / refs,
        item % refs / levels,
        item % levels / units,
        item % units,
    )
}

/// The `c`th vector a stage compares for a block; `None` past its last.
///
/// # Safety
/// The stage before is done.
#[inline(always)]
#[allow(
    clippy::match_same_arms,
    reason = "an arm for each candidate, in the order they are tried"
)]
unsafe fn try_mv(
    e: &EncPicture,
    stage: u32,
    k: u32,
    level: u32,
    [ux, uy]: [u32; 2],
    c: u32,
) -> Option<u32> {
    let n = 1u32 << level;
    let (ux, uy) = (ux & !(n - 1), uy & !(n - 1));
    if stage == FIRST {
        let (rw, rh) = (e.gw as i32 / 2, e.gh as i32 / 2);
        let (rx, ry) = (ux as i32 / 2, uy as i32 / 2);
        let fine = |dx: i32, dy: i32| {
            let (x, y) = ((rx + dx).clip(0, rw - 1), (ry + dy).clip(0, rh - 1));
            // SAFETY: a region of the search before.
            unsafe { load(e.fine, k * (rw * rh) as u32 + (y * rw + x) as u32) }
        };
        let coarse = |dx: i32, dy: i32| {
            let (cw, ch) = (rw / 2, rh / 2);
            let (x, y) = ((rx / 2 + dx).clip(0, cw - 1), (ry / 2 + dy).clip(0, ch - 1));
            // SAFETY: as above.
            unsafe { load(e.coarse, k * (cw * ch) as u32 + (y * cw + x) as u32) }
        };
        return Some(match (c, level) {
            (0, _) => 0,
            (1, 0..=2) => fine(0, 0),
            (2, 0..=1) => fine(-1, 0),
            (3, 0..=1) => fine(1, 0),
            (4, 0..=1) => fine(0, -1),
            (5, 0..=1) => fine(0, 1),
            (2, 2) => fine(1, 0),
            (3, 2) => fine(0, 1),
            (4, 2) => fine(1, 1),
            (5, 2) => fine(-1, 0),
            (1, _) => fine(1, 1),
            (2, _) => fine(2, 1),
            (3, _) => fine(1, 2),
            (4, _) => fine(2, 2),
            (5, _) => coarse(1, 1),
            (6, _) => coarse(0, 0),
            _ => return None,
        });
    }
    let units = e.units();
    let was = get(&e.mvs, (stage as usize + 1) & 1);
    let of = |level: u32, x: u32, y: u32| {
        // SAFETY: a block of the stage before.
        unsafe { load(was, k * units * LEVELS + e.block(level, x, y)) }
    };
    if stage <= QUARTER {
        // Whole samples, halves, quarters: the centre and those around it.
        let (y, x) = mv_yx(of(level, ux, uy));
        let step = 16 >> stage;
        let (c, limit) = (c as i32, (1 << 14) - 64);
        return Some(mv(
            (y + (c / 3 - 1) * step).clip(-limit, limit),
            (x + (c % 3 - 1) * step).clip(-limit, limit),
        ));
    }
    // The vectors of the blocks around, which cost little.
    Some(match c {
        0 => of(level, ux, uy),
        1 if ux > 0 => of(level, ux - 1, uy),
        2 if uy > 0 => of(level, ux, uy - 1),
        3 if uy > 0 && ux + n < e.gw => of(level, ux + n, uy - 1),
        4 if ux + n < e.gw => of(level, ux + n, uy),
        5 if uy + n < e.gh => of(level, ux, uy + n),
        6 if level < e.top => of(level + 1, ux, uy),
        7 => 0,
        _ => return None,
    })
}

/// Where a prediction of the block at `(x, y)` of a plane comes from
/// (7.11.3.3, for a reference of the picture's size), `small` if the
/// block's side there is 4.
#[inline(always)]
pub(crate) fn pred_from(
    e: &EncPicture,
    plane: usize,
    [x, y]: [u32; 2],
    k: u8,
    v: u32,
    small: [bool; 2],
) -> Pred {
    let (sx, sy) = e.pic.sub(plane);
    let (my, mx) = mv_yx(v);
    let at = |p: u32, m: i32, s: u32| ((((p << 4) as i32) + ((2 * m) >> s)) << 6) + 32;
    Pred {
        x: at(x, mx, sx),
        y: at(y, my, sy),
        slot: k,
        filter_y: if small[1] { 4 } else { 0 },
        filter_x: if small[0] { 4 } else { 0 },
        warped: 0,
    }
}

/// Which stage, reference, level and unit an item is of a stage between
/// samples: of each block those of the references its sides have.
///
/// # Safety
/// See [`av1_enc_sides`].
#[inline(always)]
unsafe fn side_item(e: &EncPicture, item: u32) -> (u32, u32, u32, u32) {
    let (stage, side, level, u) = search_item(e, item);
    let (ux, uy) = e.place(u);
    let at = side * LEVELS * e.units() + e.block(level, ux, uy);
    // SAFETY: a block's.
    (stage, unsafe { load(e.sides, at) }, level, u)
}

/// The references of a block the search goes on with between samples: of
/// each side of the picture (before it and after it) the one that did
/// best in whole samples, since a block uses no two of a side, and the
/// best of the rest. Where all are of before it a pair takes the first
/// and one more, and those are the sides.
///
/// # Safety
/// See [`EncPicture`]; the search in whole samples is done.
pub unsafe fn av1_enc_sides(e: &EncPicture, item: u32) {
    let units = e.units();
    let levels = units * LEVELS;
    let last = get(&e.mvs, WHOLE as usize & 1);
    let next = get(&e.mvs, (WHOLE as usize + 1) & 1);
    let split = if e.past < e.refs { e.past } else { 1 };
    // The references gone on with, a bit each.
    let mut on = 0u32;
    let mut side = 0;
    while side < SIDES.min(e.refs) {
        let (from, to) = match side {
            0 => (0, split),
            1 => (split, e.refs),
            _ => (0, e.refs),
        };
        let mut best = (f32::INFINITY, from);
        let mut k = from;
        while k < to {
            // SAFETY: what the search left of this item's block.
            let j = unsafe { load(e.best, k * levels + item) };
            if j < best.0 && on >> k & 1 == 0 {
                best = (j, k);
            }
            k += 1;
        }
        on |= 1 << best.1;
        // SAFETY: the block's.
        unsafe { *e.sides.add((side * levels + item) as usize) = best.1 };
        side += 1;
    }
    let mut k = 0;
    while k < e.refs {
        let at = (k * levels + item) as usize;
        // SAFETY: as above.
        unsafe {
            if on >> k & 1 == 0 {
                // (No one takes it; a neighbour may ask for its vector.)
                *e.best.add(at) = f32::MAX;
            }
            *next.add(at) = *last.add(at);
        }
        k += 1;
    }
}

/// The comparisons in whole samples of a stage over one unit of a block.
///
/// # Safety
/// See [`EncPicture`]; the stage before is done.
pub unsafe fn av1_enc_try_whole(e: &EncPicture, item: u32) {
    let (stage, k, level, u) = search_item(e, item);
    // SAFETY: the caller's.
    unsafe {
        compare(e, stage, k, level, u, |v| {
            let (ux, uy) = e.place(u);
            whole_sad(e, k, [ux, uy], v)
        });
    }
}

/// Those of a stage between samples, transformed.
///
/// # Safety
/// See [`EncPicture`]; the stage before is done.
pub unsafe fn av1_enc_try(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let (stage, k, level, u) = side_item(e, item);
        let (ux, uy) = e.place(u);
        let source = source_rows(e, [ux, uy]);
        compare(e, stage, k, level, u, |v| {
            let p = near(e, k, [ux * 8, uy * 8], v);
            if p.inside() {
                against(&source, |j| p.row(j))
            } else {
                against(&source, |j| pairs(|i| p.get(i, j)))
            }
        });
    }
}

/// The costs of a unit under a stage's vectors, `cost` of each.
///
/// # Safety
/// See [`EncPicture`]; the stage before is done.
#[inline(always)]
unsafe fn compare(
    e: &EncPicture,
    stage: u32,
    k: u32,
    level: u32,
    u: u32,
    cost: impl Fn(u32) -> u32,
) {
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    if !e.fits(level, ux & !(n - 1), uy & !(n - 1)) {
        return;
    }
    let at = ((k * LEVELS + level) * e.units() + u) * TRIES;
    let mut seen = [0u32; TRIES as usize];
    let mut c = 0;
    while c < TRIES {
        // SAFETY: the caller's.
        let v = unsafe { try_mv(e, stage, k, level, [ux, uy], c) };
        let mut j = u32::MAX;
        if let Some(v) = v {
            // A vector tried already is not tried again: this unit's cost
            // of it stays.
            let mut same = 0;
            while same < c && get(&seen, same as usize) != v {
                same += 1;
            }
            j = if same < c {
                // SAFETY: the unit's own costs.
                unsafe { *e.tries.add((at + same) as usize) }
            } else {
                cost(v)
            };
            // (A vector not there is not taken for one that is.)
            seen[c as usize] = v;
        } else {
            seen[c as usize] = 0x8000_8000;
        }
        // SAFETY: the unit's own.
        unsafe { *e.tries.add((at + c) as usize) = j };
        c += 1;
    }
}

/// The absolute differences of a unit's luma from a reference's, `v` away
/// in whole samples; on the scale of [`hadamard8`].
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
unsafe fn whole_sad(e: &EncPicture, k: u32, [ux, uy]: [u32; 2], v: u32) -> u32 {
    let r = &e.pic.refs[(k & 7) as usize];
    let (my, mx) = mv_yx(v);
    let (x, y) = ((ux * 8) as i32 + (mx >> 3), (uy * 8) as i32 + (my >> 3));
    let mut s = 0;
    // SAFETY: samples of the source and of the reference.
    unsafe {
        if x >= 0 && y >= 0 && x + 7 <= r.last_x[0] && y + 7 <= r.last_y[0] {
            let mut j = 0;
            while j < 8 {
                let from = (uy * 8 + j) * e.est.stride[0] + ux * 8;
                let a = row_of_pairs(e.est.cur[0].cast_const(), from);
                let b = row_of_pairs(r.planes[0], (y as u32 + j) * r.stride[0] + x as u32);
                s += apart(a[0], b[0]) + apart(a[1], b[1]) + apart(a[2], b[2]) + apart(a[3], b[3]);
                j += 1;
            }
            return s * 8;
        }
        let mut i = 0;
        while i < 64u32 {
            let (i0, j0) = (i & 7, i >> 3);
            let rx = (x + i0 as i32).clip(0, r.last_x[0]) as u32;
            let ry = (y + j0 as i32).clip(0, r.last_y[0]) as u32;
            let a = *e.est.at(0, ux * 8 + i0, uy * 8 + j0);
            let b = *r.planes[0].add((ry * r.stride[0] + rx) as usize);
            s += u32::from(a.abs_diff(b));
            i += 1;
        }
    }
    s * 8
}

/// The bits of a vector: little if it is a neighbour's.
///
/// # Safety
/// The stage that wrote `from` is done.
#[inline(always)]
pub(crate) unsafe fn vector_bits(
    e: &EncPicture,
    from: *const u32,
    k: u32,
    level: u32,
    [ux, uy]: [u32; 2],
    v: u32,
) -> f32 {
    // SAFETY: the costs, and blocks of the search.
    unsafe {
        let costs = &(*e.costs).vector;
        let base = k * e.units() * LEVELS;
        let n = 1 << level;
        let mut bits = f32::MAX;
        let mut i = 0;
        while i < 4 {
            let p = match i {
                0 if ux > 0 => load(from, base + e.block(level, ux - 1, uy)),
                1 if uy > 0 => load(from, base + e.block(level, ux, uy - 1)),
                2 if uy > 0 && ux + n < e.gw => load(from, base + e.block(level, ux + n, uy - 1)),
                _ => 0,
            };
            let b = if p == v {
                costs[0] + 0.5 * i as f32
            } else {
                costs[1] + difference_bits(p, v)
            };
            bits = bits.min(b);
            i += 1;
        }
        bits
    }
}

/// The best of the vectors a stage compared for a block.
///
/// # Safety
/// See [`EncPicture`]; the stage's comparisons are done.
pub unsafe fn av1_enc_pick(e: &EncPicture, item: u32) {
    // SAFETY: the caller's.
    let (stage, k, level, u) = if item / (e.refs * LEVELS * e.units()).max(1) > WHOLE {
        unsafe { side_item(e, item) }
    } else {
        search_item(e, item)
    };
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    if (ux | uy) & (n - 1) != 0 {
        return;
    }
    let block = k * LEVELS * e.units() + level * e.units() + u;
    let to = get(&e.mvs, stage as usize & 1);
    let from = get(&e.mvs, (stage as usize + 1) & 1);
    if !e.fits(level, ux, uy) {
        // A neighbour may ask all the same.
        // SAFETY: this block's.
        unsafe {
            *to.add(block as usize) = 0;
            *e.best.add(block as usize) = f32::MAX;
        }
        return;
    }
    let mut sums = [0u32; TRIES as usize];
    let mut i = 0;
    while i < n * n {
        let unit = (k * LEVELS + level) * e.units() + e.unit(ux + i % n, uy + i / n);
        let mut c = 0;
        while c < TRIES {
            // SAFETY: a unit's costs.
            let v = unsafe { load(e.tries, unit * TRIES + c) };
            let s = &mut sums[c as usize];
            *s = (*s).saturating_add(v);
            c += 1;
        }
        i += 1;
    }
    let mut best = (f32::MAX, 0u32);
    let mut c = 0;
    while c < TRIES {
        // SAFETY: the caller's.
        unsafe {
            if let Some(v) = try_mv(e, stage, k, level, [ux, uy], c) {
                let bits = if stage == FIRST {
                    2.0 + difference_bits(v, 0)
                } else {
                    vector_bits(e, from, k, level, [ux, uy], v)
                };
                let j = get(&sums, c as usize) as f32 + e.lambda_satd * bits;
                if j < best.0 {
                    best = (j, v);
                }
            }
        }
        c += 1;
    }
    // SAFETY: this block's.
    unsafe {
        *to.add(block as usize) = best.1;
        *e.best.add(block as usize) = best.0;
    }
}

/// The references a compound prediction of a block takes: the best of
/// each side, or of one side the best two.
///
/// # Safety
/// The search is done.
#[inline(always)]
pub(crate) unsafe fn pair_of(e: &EncPicture, level: u32, ux: u32, uy: u32) -> [u8; 2] {
    let b = e.block(level, ux, uy);
    // SAFETY: a block of the search.
    let cost = |k: u32| unsafe { load(e.best, k * LEVELS * e.units() + b) };
    let least = |from: u32, to: u32| {
        let mut best = from;
        let mut k = from + 1;
        while k < to {
            if cost(k) < cost(best) {
                best = k;
            }
            k += 1;
        }
        best as u8
    };
    if e.past < e.refs {
        [least(0, e.past), least(e.past, e.refs)]
    } else {
        // (The first is LAST: the only one a pair of one side starts with.)
        [0, least(1, e.refs)]
    }
}

/// The average of two predictions of one unit, transformed.
///
/// # Safety
/// See [`EncPicture`]; the search is done.
pub unsafe fn av1_enc_pair(e: &EncPicture, item: u32) {
    let (level, u) = (item / e.units(), item % e.units());
    let (ux, uy) = e.place(u);
    let n = 1u32 << level;
    if !e.fits(level, ux & !(n - 1), uy & !(n - 1)) {
        return;
    }
    // SAFETY: the caller's.
    unsafe {
        let refs = pair_of(e, level, ux, uy);
        let v = best_mvs(e, level, ux, uy, refs);
        let at = [ux * 8, uy * 8];
        let (a, b) = (
            near(e, u32::from(refs[0]), at, v[0]),
            near(e, u32::from(refs[1]), at, v[1]),
        );
        let source = source_rows(e, [ux, uy]);
        *e.pair.add(item as usize) =
            against(&source, |j| pairs(|i| (a.get(i, j) + b.get(i, j) + 1) >> 1));
    }
}

/// The vectors the search left for a block and two references.
///
/// # Safety
/// The search is done.
#[inline(always)]
pub(crate) unsafe fn best_mvs(
    e: &EncPicture,
    level: u32,
    ux: u32,
    uy: u32,
    refs: [u8; 2],
) -> [u32; 2] {
    let b = e.block(level, ux, uy);
    let from = get(&e.mvs, (SEARCH_STAGES as usize - 1) & 1);
    // SAFETY: a block of the search.
    let of = |k: u8| unsafe { load(from, u32::from(k) * LEVELS * e.units() + b) };
    [of(refs[0]), of(refs[1])]
}

/// The stages of [`av1_enc_try`] and [`av1_enc_pick`]: from the small
/// pictures' vectors, whole samples, halves, quarters, and twice the
/// neighbours'.
pub const SEARCH_STAGES: u32 = 6;

/// [`predict`] of up to 8x8 samples from a reference of the picture's
/// size, whose samples are read as [`row_of_pairs`] does where they are
/// all inside it.
///
/// # Safety
/// See [`EncPicture`].
#[inline(always)]
pub(crate) unsafe fn predict_unit(
    e: &EncPicture,
    plane: usize,
    p: &Pred,
    compound: bool,
    [w, h]: [u32; 2],
    out: &mut [i32; 64],
) {
    let r = &e.pic.refs[(p.slot & 7) as usize];
    let (x, y) = ((p.x >> 10) - 3, (p.y >> 10) - 3);
    let inside =
        x >= 0 && y >= 0 && x + 15 <= get(&r.last_x, plane) && y + 14 <= get(&r.last_y, plane);
    if !inside {
        // SAFETY: the caller's.
        unsafe { predict(&e.pic, plane, p, compound, [0; 2], [0, 0, w, h], out) };
        return;
    }
    let (from, stride) = (get(&r.planes, plane), get(&r.stride, plane));
    let (px, py) = ((p.x >> 6 & 15) as usize, (p.y >> 6 & 15) as usize);
    let fx = get(&get(&SUBPEL_FILTERS, p.filter_x as usize), px);
    let fy = get(&get(&SUBPEL_FILTERS, p.filter_y as usize), py);
    let mut mid = [0i32; 8 * 15];
    // With no vertical filter, the rows of the block alone.
    let (mut j, rows) = if py == 0 { (3, 3 + h) } else { (0, h + 7) };
    while j < rows {
        let at = (y as u32 + j) * stride + x as u32;
        // SAFETY: sixteen samples of a row.
        let (a, b) = unsafe { (row_of_pairs(from, at), row_of_pairs(from, at + 8)) };
        let mut row = [0i32; 16];
        let mut i = 0;
        while i < 4 {
            row[i] = a[i] & 0xFFFF;
            row[i + 4] = (a[i] as u32 >> 16) as i32;
            row[i + 8] = b[i] & 0xFFFF;
            row[i + 12] = (b[i] as u32 >> 16) as i32;
            i += 1;
        }
        let mut c = 0;
        while c < w as usize {
            let s = if px == 0 {
                row[(c + 3) & 15] * 128
            } else {
                let mut s = 0;
                let mut t = 0;
                while t < 8 {
                    s += fx[t] * row[(c + t) & 15];
                    t += 1;
                }
                s
            };
            *at_mut(&mut mid, j as usize * 8 + c) = round2(s, 3);
            c += 1;
        }
        j += 1;
    }
    let round = if compound { 7 } else { 11 };
    let mut i = 0;
    while i < h as usize * 8 {
        if (i & 7) < w as usize {
            let s = if py == 0 {
                get(&mid, i + 24) * 128
            } else {
                let mut s = 0;
                let mut t = 0;
                while t < 8 {
                    s += fy[t] * get(&mid, i + t * 8);
                    t += 1;
                }
                s
            };
            out[i & 63] = round2(s, round);
        }
        i += 1;
    }
}

/// A compound prediction (`COMPOUND_AVERAGE`) of up to 8x8 samples at
/// `(x, y)` of a plane.
///
/// # Safety
/// See [`EncPicture`].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn average_of(
    e: &EncPicture,
    plane: usize,
    at: [u32; 2],
    refs: [u8; 2],
    v: [u32; 2],
    small: [bool; 2],
    [w, h]: [u32; 2],
    d: &mut [i32; 64],
) {
    let mut second = [0i32; 64];
    // SAFETY: the caller's.
    unsafe {
        let p = pred_from(e, plane, at, refs[0], v[0], small);
        predict_unit(e, plane, &p, true, [w, h], d);
        let p = pred_from(e, plane, at, refs[1], v[1], small);
        predict_unit(e, plane, &p, true, [w, h], &mut second);
    }
    let mut i = 0;
    while i < 64 {
        // (7.11.3.1: InterPostRound is 4 at these depths.)
        d[i] = (d[i] + second[i] + 16) >> 5;
        i += 1;
    }
}
