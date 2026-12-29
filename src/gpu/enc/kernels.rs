//! The kernels of the AV1 encoder: everything it does to samples.
//!
//! Like the decoder's (`super::av1_dec`, whose prediction, transform and
//! filter arithmetic these call, so that what they reconstruct is what a
//! decoder will), this file is compiled twice: natively, and by rivet's
//! `crates/cuda-kernels` for an NVIDIA card. It uses `core` alone.
//!
//! One parameter block, [`EncPicture`], serves every launch of a picture. A
//! kernel that runs several times for a picture (a stage of the motion
//! search, a round of intra blocks) is told which by where its items
//! start, so nothing is uploaded between launches.
//!
//! The picture is worked on in *units* of 8x8 luma samples and their
//! chroma, and in square blocks of four *levels*: 8, 16, 32 and 64 luma
//! samples (`1 << level` units) a side. A block goes by its level and its
//! first unit. Arrays "by level" have every block of a level at its first
//! unit's place, and sample arrays by level a whole picture for each, so
//! that all sizes are tried side by side.

#[path = "kernels/decide.rs"]
mod decide;
#[path = "kernels/filter.rs"]
mod filter;
#[path = "kernels/intra.rs"]
mod intra;
#[path = "kernels/motion.rs"]
mod motion;
#[path = "kernels/pack.rs"]
mod pack;
#[path = "kernels/transform.rs"]
mod transform;

pub use decide::*;
pub use filter::*;
pub use intra::*;
pub use motion::*;
pub use pack::*;
pub use transform::*;

use core::sync::atomic::{AtomicU32, Ordering};

use super::av1_dec::{Picture, get};

/// Block sizes: 8, 16, 32 and 64.
pub const LEVELS: u32 = 4;
/// References searched, at most.
pub const REFS: u32 = 4;
/// Vectors compared by a stage of the motion search.
pub const TRIES: u32 = 9;
/// Luma's intra modes (`DC_PRED` to `PAETH_PRED`).
pub const MODES: u32 = 13;
/// The words of a block's record before its coefficients.
pub const RECORD: u32 = 14;
/// The CDEF strengths tried, luma's and chroma's.
pub const CDEF_Y: u32 = 24;
pub const CDEF_UV: u32 = 12;
/// The CDEF strengths a frame has at most (of the 8 there may be).
pub const CDEF_SETS: usize = 4;

/// [`Cand::kind`].
pub const KIND_INTRA: u8 = 0;
pub const KIND_SINGLE: u8 = 1;
pub const KIND_COMPOUND: u8 = 2;

/// `UV_CFL_PRED`.
pub const UV_CFL: u8 = 13;

/// How a block is predicted, and what the encoder found out about it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Cand {
    /// The vectors ([`mv`]).
    pub mv: [u32; 2],
    pub kind: u8,
    /// The references, as they are numbered in the search.
    pub refs: [u8; 2],
    /// The intra modes, as the specification numbers them, and their angle
    /// deltas.
    pub mode: u8,
    pub angle: i8,
    pub uv_mode: u8,
    pub uv_angle: i8,
    /// Luma's `tx_type`.
    pub tx_type: u8,
    /// `CflAlphaU` and `CflAlphaV`.
    pub cfl: [i8; 2],
    /// No residual.
    pub skip: u8,
    /// The block is to be done again ([`av1_enc_convert`]).
    pub redo: u8,
    /// An estimate of the bits all this takes.
    pub bits: f32,
}

/// What became of a transform block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TxOut {
    /// Squared error plus lambda times bits, coded and all zero.
    pub cost: f32,
    pub zero: f32,
    pub eob: u32,
}

/// A transform size, as the kernels need it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TxInfo {
    pub log2w: u32,
    pub log2h: u32,
    /// The shift after the rows (`Transform_Row_Shift`), and of a
    /// dequantised coefficient.
    pub row_shift: u32,
    pub q_shift: u32,
    /// Where its scan starts in [`Fixed::scan`].
    pub scan: u32,
    /// What a unit coefficient of the forward transform is multiplied by,
    /// and the squared error in samples of an error of one in `Dequant`.
    pub gain: f32,
    pub energy: f32,
    /// `Coeff_Base_Ctx_Offset` of the first five rows and columns.
    pub ctx: [u8; 28],
}

/// Tables that are the same for every picture.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fixed {
    /// By chroma and level.
    pub tx: [[TxInfo; 4]; 2],
    /// The forward transforms' weights: of each DCT from 4 points to 64
    /// its even and its odd coefficients over the sums and differences of
    /// mirrored samples, then the ADSTs of 4 to 16 points whole.
    pub weights: [f32; WEIGHTS],
    pub scan: [u16; SCANS],
    /// Where in its scan each place of a block is.
    pub rank: [u16; SCANS],
}

pub const WEIGHTS: usize = 2728 + 336;
pub const SCANS: usize = 4096;

/// What a transform block's symbols cost, in 1/256 bits.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoefCosts {
    pub base: [[u16; 4]; 42],
    pub br: [[u16; 4]; 21],
    pub base_eob: [[u16; 4]; 4],
    pub eob_pt: [u16; 12],
    pub eob_extra: [[u16; 2]; 10],
    pub skip: [u16; 2],
    pub pad: [u16; 2],
}

/// What a picture's symbols cost, from the CDFs it starts with.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Costs {
    /// By chroma and level.
    pub coef: [[CoefCosts; 4]; 2],
    /// Bits of an intra mode, of a chroma mode given luma's, of an angle
    /// delta, of one partition or a split by level, of a reference.
    pub y_mode: [f32; 13],
    pub uv_mode: [[f32; 14]; 13],
    pub angle: [f32; 7],
    pub whole: [f32; 4],
    pub split: [f32; 4],
    pub reference: [f32; 4],
    /// Of an intra and of an inter block, of a single and of a compound
    /// prediction, of a residual and of none, of a vector that is a
    /// neighbour's and of one that is not (before its difference).
    pub inter: [f32; 2],
    pub compound: [f32; 2],
    pub skip: [f32; 2],
    pub vector: [f32; 2],
}

/// What the kernels find out for the whole picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct State {
    /// Words put out.
    pub words: u32,
    /// CDEF's strengths, as numbers of the ones tried, and how many.
    pub cdef_y: [u32; CDEF_SETS],
    pub cdef_uv: [u32; CDEF_SETS],
    pub cdef_sets: u32,
    /// The cost of the strengths so far.
    pub cdef_cost: f32,
    /// Intra blocks not reconstructed yet.
    pub waiting: u32,
    /// The rounds that were needed to reconstruct them, or `u32::MAX` if
    /// there were too few.
    pub rounds: u32,
    /// The units in either part of [`EncPicture::todo`].
    pub todo: [u32; 2],
}

/// How many references a block's search goes on with between samples.
pub const SIDES: u32 = 3;

/// The parameters of every kernel for one picture. (No padding: it is
/// uploaded as bytes.)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EncPicture {
    /// The reconstruction, as the decoder's kernels take it. Its references
    /// are the ones searched, in the search's numbers. First, so that the
    /// decoder's kernels can be launched with this block.
    pub pic: Picture,
    /// The same with the source for `cur`: what intra modes are estimated
    /// from.
    pub est: Picture,
    /// The source as the caller has it.
    pub raw: [*const u8; 3],
    /// Luma at half and a quarter of the size: the source's, the
    /// reconstruction's and the references'.
    pub src_small: [*mut u16; 2],
    pub cur_small: [*mut u16; 2],
    pub ref_small: [[*const u16; 2]; REFS as usize],
    /// Luma half a sample to the right, below, and both: the
    /// reconstruction's and the references' ([`av1_enc_halves`]).
    pub cur_half: [*mut u16; 3],
    pub ref_half: [[*const u16; 3]; REFS as usize],
    /// By level: predictions, transforms (and what the inverse keeps
    /// between its passes) and levels.
    pub pred: [*mut u16; 3],
    pub coef: [*mut f32; 3],
    pub lev: [*mut i16; 3],
    /// The vectors of each 32x32 and 16x16 by reference.
    pub coarse: *mut u32,
    pub fine: *mut u32,
    /// By reference and level: the vectors a stage starts from and the
    /// ones it leaves (which is which alternates), each unit's costs of
    /// the ones it compares, and the cost of the best.
    pub mvs: [*mut u32; 2],
    pub tries: *mut u32,
    pub best: *mut f32,
    /// By level, [`SIDES`] times: the references the search goes on with.
    pub sides: *mut u32,
    /// By level: the compound prediction's cost of a unit, and the intra
    /// modes'.
    pub pair: *mut u32,
    pub modes: *mut u32,
    /// By level: the prediction chosen, the best intra and the best inter.
    pub cands: *mut Cand,
    pub intra: *mut Cand,
    pub inter: *mut Cand,
    /// By plane and level.
    pub txs: *mut TxOut,
    /// By level: the cost of a block, of itself or split as is cheaper,
    /// and whether it is split.
    pub cost: *mut f32,
    pub split: *mut u8,
    /// Each unit's level; each block (at its first unit); and the round it
    /// was taken in ([`av1_enc_ready`]).
    pub map: *mut u8,
    pub blocks: *mut Cand,
    pub done: *mut u32,
    /// The units of the intra blocks in the order they are reconstructed,
    /// and by round where its wave starts in them and how many it has.
    pub list: *mut u32,
    pub waves: *mut u32,
    /// The units of the blocks whose residual is worked out, as
    /// `level * units + unit`: those [`av1_enc_prune`] leaves of all
    /// levels, then those of the blocks done again. How many is in
    /// [`State::todo`].
    pub todo: *mut u32,
    /// CDEF: the squared error under each strength of each unit and of
    /// each 64x64, and of the picture with each pair of strengths.
    pub cdef_err: *mut f32,
    pub cdef_sum: *mut f32,
    pub cdef_total: *mut f32,
    /// The first and the last-plus-one unit of the tile of each unit
    /// column, then of each unit row.
    pub tiles: *const u16,
    pub out: *mut u16,
    pub state: *mut State,
    pub fixed: *const Fixed,
    pub costs: *const Costs,
    pub raw_stride: [u32; 3],
    /// Bytes of a sample of `raw`.
    pub raw_bytes: u32,
    /// The planes' sizes.
    pub w: [u32; 3],
    pub h: [u32; 3],
    pub small_stride: [u32; 2],
    /// Of the arrays by level: a row, and a level.
    pub stride: [u32; 3],
    pub size: [u32; 3],
    /// Units in the picture, and in the whole 64x64s that cover it.
    pub uw: u32,
    pub uh: u32,
    pub gw: u32,
    pub gh: u32,
    pub refs: u32,
    /// How many of the references are of before the picture; the others
    /// are of after it.
    pub past: u32,
    /// Compound prediction may be used.
    pub pairs: u32,
    /// The largest level.
    pub top: u32,
    /// The largest level of an intra block.
    pub top_intra: u32,
    /// The coarse search's reach, in quarter-size samples.
    pub reach: [i32; 2],
    /// `loop_filter_level` of luma, U and V.
    pub filter: [u32; 3],
    pub dc_q: u32,
    pub dc_q_uv: u32,
    pub ac_q: u32,
    /// Squared error, and a sum of absolute transformed differences, a bit
    /// is worth.
    pub lambda: f32,
    pub lambda_satd: f32,
    /// By level, how much worse than what it can be split in a block may
    /// look by its transformed difference and still be tried; and in the
    /// first place, how much worse than it that may.
    pub slack: [f32; LEVELS as usize],
    /// What the look of an intra block is multiplied by beside an inter
    /// block's.
    pub intra_look: f32,
    /// (So that there is no padding.)
    pub unused: u32,
    /// What a squared error in each plane counts.
    pub weight: [f32; 3],
}

impl EncPicture {
    /// (At least 1, as every divisor here: a division by what could be
    /// zero is a panic, which there is no such thing as on a device.)
    #[inline(always)]
    pub fn units(&self) -> u32 {
        (self.gw * self.gh).max(1)
    }

    /// Where a unit is.
    #[inline(always)]
    pub fn place(&self, u: u32) -> (u32, u32) {
        let gw = self.gw.max(1);
        (u % gw, u / gw)
    }

    /// The place of a unit in the arrays of units.
    #[inline(always)]
    pub fn unit(&self, ux: u32, uy: u32) -> u32 {
        uy * self.gw + ux
    }

    /// The place of the block of `level` that unit is in, in the arrays by
    /// level.
    #[inline(always)]
    pub fn block(&self, level: u32, ux: u32, uy: u32) -> u32 {
        let first = !((1 << level) - 1);
        level * self.units() + self.unit(ux & first, uy & first)
    }

    /// The items of a pass over the units of [`Self::todo`], a plane.
    #[inline(always)]
    pub fn tried(&self, again: bool) -> u32 {
        if again {
            self.units()
        } else {
            (self.top + 1) * self.units()
        }
    }

    /// The level and unit item `i` of a pass over [`Self::todo`] is.
    ///
    /// # Safety
    /// The list is written.
    #[inline(always)]
    pub unsafe fn todo_item(&self, again: bool, i: u32) -> Option<(u32, u32)> {
        // SAFETY: the state, and as many units as it says.
        unsafe {
            if i >= (*self.state).todo[usize::from(again)] {
                return None;
            }
            let from = if again { LEVELS * self.units() } else { 0 };
            let b = *self.todo.add((from + i) as usize);
            Some((b / self.units().max(1), b % self.units().max(1)))
        }
    }

    /// Puts the units of a block in [`Self::todo`].
    ///
    /// # Safety
    /// They are not there yet, and the list is only added to.
    #[inline(always)]
    pub unsafe fn put_to_do(&self, again: bool, level: u32, ux: u32, uy: u32) {
        let n = 1u32 << level;
        // SAFETY: the state's count, and places that are this block's.
        unsafe {
            let count = AtomicU32::from_ptr(&raw mut (*self.state).todo[usize::from(again)]);
            let mut to = count.fetch_add(n * n, Ordering::Relaxed);
            if again {
                to += LEVELS * self.units();
            }
            let mut i = 0;
            while i < n * n {
                let u = self.unit(ux + i % n, uy + i / n);
                *self.todo.add((to + i) as usize) = level * self.units() + u;
                i += 1;
            }
        }
    }

    /// Whether a block may stand unsplit: it lies in the picture by half
    /// at least, both ways (at the picture's edge the syntax has no other
    /// square).
    #[inline(always)]
    pub fn fits(&self, level: u32, ux: u32, uy: u32) -> bool {
        let half = (1 << level) >> 1;
        level <= self.top && ux + half < self.uw && uy + half < self.uh
    }

    /// The place of a sample in the arrays of samples by level.
    #[inline(always)]
    pub fn at(&self, plane: usize, level: u32, x: u32, y: u32) -> usize {
        (level * get(&self.size, plane) + y * get(&self.stride, plane) + x) as usize
    }

    /// The planes' sizes in a unit, as shifts.
    #[inline(always)]
    pub fn unit_shift(&self, plane: usize) -> (u32, u32) {
        let (sx, sy) = self.pic.sub(plane);
        (3 - sx, 3 - sy)
    }
}

/// A vector (row, column) in one word, and back.
#[inline(always)]
pub fn mv(y: i32, x: i32) -> u32 {
    ((y as u32 & 0xFFFF) << 16) | (x as u32 & 0xFFFF)
}

#[inline(always)]
pub fn mv_yx(v: u32) -> (i32, i32) {
    ((v as i32) >> 16, (v as i32) << 16 >> 16)
}

/// About the bits of a component of a vector's difference, in eighths:
/// `3 + 2 log2( |d| / 2 + 1 )`, or 1 for none.
#[allow(
    clippy::manual_ilog2,
    reason = "a kernel: `ilog2` has a panic for 0, which `v` never is"
)]
#[inline(always)]
fn component_bits(d: i32) -> f32 {
    if d == 0 {
        return 1.0;
    }
    let v = d.unsigned_abs() + 2;
    let e = 31 - v.leading_zeros();
    1.0 + 2.0 * (e as f32 + (v - (1 << e)) as f32 / (1u32 << e) as f32)
}

#[inline(always)]
pub(crate) fn difference_bits(a: u32, b: u32) -> f32 {
    let ((ay, ax), (by, bx)) = (mv_yx(a), mv_yx(b));
    component_bits(ay - by) + component_bits(ax - bx)
}

/// A row of eight samples two to a word: the first with the fifth in its
/// upper half, and so on. Words of samples add and subtract as pairs do.
#[inline(always)]
pub(crate) fn pairs(at: impl Fn(u32) -> i32) -> [i32; 4] {
    let two = |i: u32| at(i).wrapping_add(at(i + 4) << 16);
    [two(0), two(1), two(2), two(3)]
}

/// The sum of the absolute values of the 8x8 Hadamard transform, on the
/// scale of [`hadamard8`], of eight rows of differences as [`pairs`] has
/// them. It is all done in registers. The numbers reach 32 times a
/// difference of 10 bits, which 16 hold, before the last sums, which are
/// not made: `|a + b| + |a - b|` is twice the larger of the two.
#[inline(always)]
pub(crate) fn satd(r: [[i32; 4]; 8]) -> u32 {
    #[inline(always)]
    fn both(a: i32, b: i32) -> (i32, i32) {
        (a.wrapping_add(b), a.wrapping_sub(b))
    }
    #[inline(always)]
    fn across([a, b, c, d]: [i32; 4]) -> [i32; 4] {
        let ((a, b), (c, d)) = (both(a, b), both(c, d));
        let ((a, c), (b, d)) = (both(a, c), both(b, d));
        [a, b, c, d]
    }
    #[inline(always)]
    fn down(v: [i32; 8]) -> u32 {
        let [a, b, c, d, e, f, g, h] = v;
        let ((a, b), (c, d), (e, f), (g, h)) = (both(a, b), both(c, d), both(e, f), both(g, h));
        let ((a, c), (b, d), (e, g), (f, h)) = (both(a, c), both(b, d), both(e, g), both(f, h));
        let ((a, e), (b, f), (c, g), (d, h)) = (both(a, e), both(b, f), both(c, g), both(d, h));
        larger(a)
            + larger(b)
            + larger(c)
            + larger(d)
            + larger(e)
            + larger(f)
            + larger(g)
            + larger(h)
    }
    #[inline(always)]
    fn larger(v: i32) -> u32 {
        let low = v << 16 >> 16;
        let high = v.wrapping_sub(low) >> 16;
        low.unsigned_abs().max(high.unsigned_abs())
    }
    let [a, b, c, d, e, f, g, h] = r;
    let (a, b, c, d) = (across(a), across(b), across(c), across(d));
    let (e, f, g, h) = (across(e), across(f), across(g), across(h));
    2 * (down([a[0], b[0], c[0], d[0], e[0], f[0], g[0], h[0]])
        + down([a[1], b[1], c[1], d[1], e[1], f[1], g[1], h[1]])
        + down([a[2], b[2], c[2], d[2], e[2], f[2], g[2], h[2]])
        + down([a[3], b[3], c[3], d[3], e[3], f[3], g[3], h[3]]))
}

/// The sums of the absolute values of the 4x4 Hadamard transforms of
/// eight rows of differences, as [`satd`] takes them.
#[inline(always)]
pub(crate) fn satd4(r: [[i32; 4]; 8]) -> u32 {
    #[inline(always)]
    fn four(r: [[i32; 4]; 4]) -> u32 {
        #[inline(always)]
        fn line([a, b, c, d]: [i32; 4]) -> [i32; 4] {
            let (s, t, u, v) = (
                a.wrapping_add(c),
                b.wrapping_add(d),
                a.wrapping_sub(c),
                b.wrapping_sub(d),
            );
            [
                s.wrapping_add(t),
                s.wrapping_sub(t),
                u.wrapping_add(v),
                u.wrapping_sub(v),
            ]
        }
        #[inline(always)]
        fn sum(v: [i32; 4]) -> u32 {
            let [a, b, c, d] = line(v);
            two(a) + two(b) + two(c) + two(d)
        }
        #[inline(always)]
        fn two(v: i32) -> u32 {
            let low = v << 16 >> 16;
            low.unsigned_abs() + (v.wrapping_sub(low) >> 16).unsigned_abs()
        }
        let [a, b, c, d] = r;
        let (a, b, c, d) = (line(a), line(b), line(c), line(d));
        sum([a[0], b[0], c[0], d[0]])
            + sum([a[1], b[1], c[1], d[1]])
            + sum([a[2], b[2], c[2], d[2]])
            + sum([a[3], b[3], c[3], d[3]])
    }
    let [a, b, c, d, e, f, g, h] = r;
    four([a, b, c, d]) + four([e, f, g, h])
}

/// Calls `$m!` with the kernels, as `name(Params)`.
macro_rules! av1_enc_kernels {
    ($m:ident, $($a:tt)*) => {
        $m! {
            $($a)*;
            av1_enc_source(EncPicture),
            av1_enc_small(EncPicture),
            av1_enc_halves(EncPicture),
            av1_enc_coarse(EncPicture),
            av1_enc_fine(EncPicture),
            av1_enc_try_whole(EncPicture),
            av1_enc_sides(EncPicture),
            av1_enc_try(EncPicture),
            av1_enc_pick(EncPicture),
            av1_enc_pair(EncPicture),
            av1_enc_modes(EncPicture),
            av1_enc_mode_pick(EncPicture),
            av1_enc_choose(EncPicture),
            av1_enc_prune(EncPicture),
            av1_enc_predict(EncPicture),
            av1_enc_columns(EncPicture),
            av1_enc_rows(EncPicture),
            av1_enc_quantise(EncPicture),
            av1_enc_partition(EncPicture),
            av1_enc_map(EncPicture),
            av1_enc_copy(EncPicture),
            av1_enc_inverse_rows(EncPicture),
            av1_enc_inverse_columns(EncPicture),
            av1_enc_ready(EncPicture),
            av1_enc_wave_columns(EncPicture),
            av1_enc_wave_rows(EncPicture),
            av1_enc_wave_levels(EncPicture),
            av1_enc_wave_inverse_rows(EncPicture),
            av1_enc_wave_inverse_columns(EncPicture),
            av1_enc_convert(EncPicture),
            av1_enc_finish(EncPicture),
            av1_enc_deblock(EncPicture),
            av1_enc_cdef_try(EncPicture),
            av1_enc_cdef_sum(EncPicture),
            av1_enc_cdef_cost(EncPicture),
            av1_enc_cdef_pick(EncPicture),
            av1_enc_cdef(EncPicture),
            av1_enc_pack(EncPicture),
        }
    };
}
pub(crate) use av1_enc_kernels;
