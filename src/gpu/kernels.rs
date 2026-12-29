//! The kernels of the AV1 reconstruction: what runs on the card, for every
//! sample of a frame.
//!
//! This file is compiled twice: here, natively, where the tests run it on
//! the CPU, and by rivet's `crates/cuda-kernels`, which includes it by path,
//! for an NVIDIA card. So it uses `core` alone and names nothing of the
//! crate. A kernel is a function of the picture's parameter block
//! ([`Picture`], one for all the kernels) and one item's index; the items
//! of a launch run in no order and none reads what another writes.
//!
//! The arithmetic is the specification's, and section numbers are its own.
//! What a kernel is told to do (`super::lower` writes it) is already past
//! every decision that needs the frame's mode info: positions, filters,
//! edge availability, dequantised coefficients.

// A path of its own: this file is a module by `mod` here and by `#[path]`
// in `cuda-kernels`, which look for a child module in different places.
#[path = "kernels/tables.rs"]
pub(crate) mod tables;

pub(crate) use tables::{
    CDEF_DIRECTIONS, CDEF_PRI_TAPS, CDEF_UV_DIR, DR_INTRA_DERIVATIVE, SUBPEL_FILTERS,
};
use tables::{
    CDEF_SEC_TAPS, COS128_LOOKUP, DIV_TABLE, II_WEIGHTS_1D, INTRA_EDGE_KERNEL, INTRA_FILTER_TAPS,
    OBMC_MASK_2, OBMC_MASK_4, OBMC_MASK_8, OBMC_MASK_16, OBMC_MASK_32, SGR_PARAMS,
    SM_WEIGHTS_TX_4X4, SM_WEIGHTS_TX_8X8, SM_WEIGHTS_TX_16X16, SM_WEIGHTS_TX_32X32,
    SM_WEIGHTS_TX_64X64, TRANSFORM_ROW_SHIFT, UPSCALE_FILTER, WARPED_FILTERS,
};

/// A command and a part of it: what one item of a launch works on.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Piece {
    /// The command's index.
    pub cmd: u32,
    /// Which part, counted in the kernel's piece size.
    pub x: u16,
    pub y: u16,
}

/// The sides of an inter prediction's and a restoration's pieces.
pub const INTER_PIECE: u32 = 8;
pub const RESTORE_PIECE: u32 = 8;
/// The side of the pieces of an intra prediction and of a residual added.
pub const INTRA_PIECE: u32 = 16;
/// The lines (rows, then columns) of a transform an item takes.
pub const TX_LINES: u32 = 8;
/// The size of the pieces of an upscaled plane.
pub const UPSCALE_W: u32 = 32;
pub const UPSCALE_H: u32 = 4;

/// Where one prediction of an inter block comes from.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Pred {
    /// `startX` and `startY` (7.11.3.3); for a warped prediction, the index
    /// of its [`Warp`] in `x`.
    pub x: i32,
    pub y: i32,
    /// The [`Reference`]: 0 to 6 for `LAST_FRAME` on, 7 the picture itself.
    pub slot: u8,
    /// The rows of `SUBPEL_FILTERS`, with a small block's already chosen.
    pub filter_y: u8,
    pub filter_x: u8,
    pub warped: u8,
}

/// A warp's parameters and the shears derived from them (7.11.3.6).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Warp {
    pub params: [i32; 6],
    pub alpha: i32,
    pub beta: i32,
    pub gamma: i32,
    pub delta: i32,
}

/// How an inter block's predictions become samples ([`Inter::kind`]).
pub const INTER_SINGLE: u8 = 0;
pub const INTER_AVERAGE: u8 = 1;
pub const INTER_DISTANCE: u8 = 2;
/// Two predictions under a wedge mask.
pub const INTER_WEDGE: u8 = 3;
/// Two predictions under a mask from their difference, made by the luma
/// block and left in [`Picture::masks`] for the chroma ones.
pub const INTER_DIFF: u8 = 4;
/// A prediction blended with the intra prediction already in the picture,
/// smoothly or under a wedge.
pub const INTER_INTRA_SMOOTH: u8 = 5;
pub const INTER_INTRA_WEDGE: u8 = 6;

/// An inter predicted block of one plane.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Inter {
    pub x: u16,
    pub y: u16,
    pub w: u8,
    pub h: u8,
    pub plane: u8,
    pub kind: u8,
    pub preds: [Pred; 2],
    /// Where the block's mask is, in `wedges` or in `masks`.
    pub mask: u32,
    pub mask_stride: u8,
    /// `interintra_mode`, or `mask_type`.
    pub mode: u8,
    /// The distance weights.
    pub w0: u8,
    pub w1: u8,
    /// The overlapped predictions of the block, in the order they blend.
    pub first_overlap: u32,
    pub overlaps: u32,
}

/// A neighbour's prediction overlapped on a block (7.11.3.10).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Overlap {
    pub x: u16,
    pub y: u16,
    pub w: u8,
    pub h: u8,
    /// 0: from above (the mask runs down), 1: from the left.
    pub pass: u8,
    pub pad: u8,
    pub pred: Pred,
}

/// [`Intra::mode`]: the modes of 7.11.2 as the kernel tells them apart.
pub const INTRA_DC: u8 = 0;
pub const INTRA_SMOOTH: u8 = 1;
pub const INTRA_SMOOTH_V: u8 = 2;
pub const INTRA_SMOOTH_H: u8 = 3;
pub const INTRA_PAETH: u8 = 4;
pub const INTRA_DIRECTIONAL: u8 = 5;
/// Recursive filtering; the whole block is one piece.
pub const INTRA_FILTER: u8 = 6;
/// DC prediction plus the scaled luma; the whole block is one piece.
pub const INTRA_CFL: u8 = 7;
pub const INTRA_PALETTE: u8 = 8;

/// [`Intra::flags`].
pub const HAVE_LEFT: u8 = 1;
pub const HAVE_ABOVE: u8 = 2;
pub const UPSAMPLE_ABOVE: u8 = 4;
pub const UPSAMPLE_LEFT: u8 = 8;

/// No residual ([`Intra::residual`]).
pub const NO_RESIDUAL: u32 = u32::MAX;

/// An intra predicted transform block, with its residual.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Intra {
    pub x: u16,
    pub y: u16,
    pub log2w: u8,
    pub log2h: u8,
    pub plane: u8,
    pub mode: u8,
    pub flags: u8,
    /// How many samples of the edge above and to the left there are to
    /// read; the ones after them repeat the last.
    pub above: u8,
    pub left: u8,
    /// The filter mode, or a palette map's stride.
    pub aux: u8,
    /// `pAngle`.
    pub angle: i16,
    /// `CflAlphaU` or `CflAlphaV`.
    pub alpha: i16,
    /// The edge filters' strengths and sizes (7.11.2.4).
    pub strength_above: u8,
    pub strength_left: u8,
    pub filter_above: u8,
    pub filter_left: u8,
    /// `MaxLumaW` and `MaxLumaH`; or where in the palette's map the block
    /// starts.
    pub px: u16,
    pub py: u16,
    /// A palette's colours (eight, two bytes each) and map, in `data`.
    pub data: u32,
    pub residual: u32,
}

/// A transform block's coefficients and where its residual goes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[allow(
    clippy::struct_field_names,
    reason = "`tx_sz` and `tx_type` are the specification's `txSz` and `txType`"
)]
pub struct Tx {
    /// The first of `rows * cols` dequantised coefficients in `coefs`.
    pub coef: u32,
    /// The first of the block's `w * h` values in `residual`.
    pub residual: u32,
    pub tx_sz: u8,
    pub log2w: u8,
    pub log2h: u8,
    pub tx_type: u8,
    pub rows: u8,
    pub cols: u8,
    pub lossless: u8,
    pub pad: u8,
}

/// A residual added to an inter predicted block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Add {
    pub x: u16,
    pub y: u16,
    pub plane: u8,
    pub log2w: u8,
    pub log2h: u8,
    pub pad: u8,
    pub residual: u32,
}

/// Four samples' edge the loop filter filters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Edge {
    /// The 4x4 unit of the plane after the edge.
    pub x4: u16,
    pub y4: u16,
    pub plane: u8,
    /// 0: a vertical edge, 1: a horizontal one.
    pub pass: u8,
    pub size: u8,
    pub level: u8,
}

/// [`Restore::kind`]: `RESTORE_NONE` copies.
pub const RESTORE_COPY: u8 = 0;
pub const RESTORE_WIENER: u8 = 1;
pub const RESTORE_SGR: u8 = 2;

/// A restoration unit's part of a stripe of a plane (7.17).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Restore {
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    /// `StripeStartY` and `StripeEndY`.
    pub start: i32,
    pub end: i32,
    pub plane: u8,
    pub kind: u8,
    pub set: u8,
    pub pad: u8,
    /// The Wiener filters' coefficients, vertical then horizontal; or the
    /// self-guided filter's two weights.
    pub v: [i32; 6],
}

/// A frame predicted from.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Reference {
    pub planes: [*const u16; 3],
    pub stride: [u32; 3],
    pub last_x: [i32; 3],
    pub last_y: [i32; 3],
    pub step_x: i32,
    pub step_y: i32,
    pub pad: u32,
}

/// The parameters of every kernel: a picture's planes, its commands, and
/// what of its headers the kernels read. (No padding: it is uploaded as
/// bytes.)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Picture {
    /// `CurrFrame`, `CdefFrame`, both upscaled, and `LrFrame`; the same
    /// planes where a filter does nothing.
    pub cur: [*mut u16; 3],
    pub cdef: [*mut u16; 3],
    pub up_cur: [*mut u16; 3],
    pub up_cdef: [*mut u16; 3],
    pub lr: [*mut u16; 3],
    pub refs: [Reference; 8],
    pub inters: *const Inter,
    pub inter_items: *const Piece,
    pub warps: *const Warp,
    pub overlaps: *const Overlap,
    pub wedges: *const u8,
    pub masks: *mut u8,
    pub intras: *const Intra,
    pub intra_items: *const Piece,
    pub data: *const u8,
    pub txs: *const Tx,
    pub row_items: *const Piece,
    pub column_items: *const Piece,
    pub coefs: *const i32,
    pub residual: *mut i32,
    pub adds: *const Add,
    pub add_items: *const Piece,
    pub edges: *const Edge,
    /// `cdef_idx` of each 8x8 luma block; 255 where there is no filter.
    pub cdef_idx: *const u8,
    pub restores: *const Restore,
    pub restore_items: *const Piece,
    pub stride: [u32; 3],
    pub up_stride: [u32; 3],
    /// The planes' sizes, in whole mode info units.
    pub mi_w: [u32; 3],
    pub mi_h: [u32; 3],
    /// The planes' sizes once upscaled.
    pub up_w: [u32; 3],
    pub up_h: [u32; 3],
    /// Super-resolution's step and first position (7.16).
    pub up_step: [i32; 3],
    pub up_start: [i32; 3],
    pub bit_depth: u32,
    pub ssx: u32,
    pub ssy: u32,
    pub num_planes: u32,
    pub sharpness: i32,
    pub cdef_damping: i32,
    /// 8x8 blocks in a row of `cdef_idx`.
    pub cdef_cols: u32,
    /// Whether `cur` is upscaled too, `up_cur` being planes of its own.
    pub upscale_cur: u32,
    /// `[ y primary, y secondary, uv primary, uv secondary ][ idx ]`.
    pub cdef_strengths: [[i32; 8]; 4],
}

impl Picture {
    #[inline(always)]
    pub(crate) fn sub(&self, plane: usize) -> (u32, u32) {
        if plane == 0 {
            (0, 0)
        } else {
            (self.ssx, self.ssy)
        }
    }

    #[inline(always)]
    pub(crate) fn max(&self) -> i32 {
        (1 << self.bit_depth) - 1
    }

    /// The address of a sample of `CurrFrame`.
    #[inline(always)]
    pub(crate) fn at(&self, plane: usize, x: u32, y: u32) -> *mut u16 {
        get(&self.cur, plane)
            .wrapping_add(y as usize * get(&self.stride, plane) as usize + x as usize)
    }
}

/// Element `i` of an array in device memory.
///
/// # Safety
/// It is there and no other item is writing it.
#[inline(always)]
pub(crate) unsafe fn load<T: Copy>(p: *const T, i: u32) -> T {
    // SAFETY: the caller's.
    unsafe { *p.add(i as usize) }
}

/// Element `i` of a table or a local array. An index out of bounds is a bug
/// that a debug build stops at; on the card, where a panic would bring its
/// formatting along, it reads the last element.
#[inline(always)]
pub(crate) fn get<T: Copy, const N: usize>(a: &[T; N], i: usize) -> T {
    debug_assert!(i < N);
    a[i.min(N - 1)]
}

/// [`get`], without copying.
#[inline(always)]
pub(crate) fn of<T, const N: usize>(a: &[T; N], i: usize) -> &T {
    debug_assert!(i < N);
    &a[i.min(N - 1)]
}

/// [`get`], to write.
#[inline(always)]
pub(crate) fn at_mut<T, const N: usize>(a: &mut [T; N], i: usize) -> &mut T {
    debug_assert!(i < N);
    &mut a[i.min(N - 1)]
}

/// `x` between `lo` and `hi` (the standard one panics if they are not in
/// order).
pub(crate) trait Clip {
    fn clip(self, lo: i32, hi: i32) -> i32;
}

impl Clip for i32 {
    #[inline(always)]
    fn clip(self, lo: i32, hi: i32) -> i32 {
        debug_assert!(lo <= hi);
        self.min(hi).max(lo)
    }
}

#[inline(always)]
pub(crate) fn round2(x: i32, n: u32) -> i32 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

#[inline(always)]
fn round2_64(x: i64, n: u32) -> i64 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

#[inline(always)]
pub(crate) fn round2signed(x: i32, n: u32) -> i32 {
    if x < 0 { -round2(-x, n) } else { round2(x, n) }
}

#[inline(always)]
pub(crate) fn floor_log2(x: u32) -> i32 {
    31 - x.leading_zeros() as i32
}

// ---------------------------------------------------------------------------
// The inverse transforms (7.13)
// ---------------------------------------------------------------------------

#[inline(always)]
fn brev(bits: u32, x: usize) -> usize {
    let mut t = 0;
    let mut i = 0;
    while i < bits {
        t |= ((x >> i) & 1) << (bits - 1 - i);
        i += 1;
    }
    t
}

#[inline(always)]
fn cos128(angle: i32) -> i32 {
    let a = (angle & 255) as usize;
    if a <= 64 {
        COS128_LOOKUP[a]
    } else if a <= 128 {
        -COS128_LOOKUP[128 - a]
    } else if a <= 192 {
        -COS128_LOOKUP[a - 128]
    } else {
        COS128_LOOKUP[256 - a]
    }
}

#[inline(always)]
fn round12(x: i64) -> i32 {
    ((x + (1 << 11)) >> 12) as i32
}

/// The array `T` of 7.13.2 and the size its intermediates are clamped to.
struct Line<'a> {
    t: &'a mut [i32; 64],
    lo: i32,
    hi: i32,
}

impl Line<'_> {
    /// The butterfly rotation `B( a, b, angle, flip )`.
    #[inline(always)]
    fn b(&mut self, a: usize, b: usize, angle: i32, flip: bool) {
        let (ta, tb) = (i64::from(self.t[a]), i64::from(self.t[b]));
        let (c, s) = (i64::from(cos128(angle)), i64::from(cos128(angle - 64)));
        let x = round12(ta * c - tb * s);
        let y = round12(ta * s + tb * c);
        let (x, y) = if flip { (y, x) } else { (x, y) };
        self.t[a] = x;
        self.t[b] = y;
    }

    /// The Hadamard rotation `H( a, b, flip, r )`.
    #[inline(always)]
    fn h(&mut self, a: usize, b: usize, flip: bool) {
        let (a, b) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (self.t[a], self.t[b]);
        self.t[a] = x.wrapping_add(y).clip(self.lo, self.hi);
        self.t[b] = x.wrapping_sub(y).clip(self.lo, self.hi);
    }

    /// The inverse DCT array permutation and the inverse DCT (7.13.2.2,
    /// 7.13.2.3) of `1 << n` values.
    #[inline(always)]
    fn dct(&mut self, n: u32) {
        let len = 1usize << n;
        for i in 0..len {
            // A permutation of pairs.
            let j = brev(n, i);
            if i < j {
                self.t.swap(i, j);
            }
        }
        if n == 6 {
            for i in 0..16 {
                self.b(32 + i, 63 - i, 63 - 4 * brev(4, i) as i32, false);
            }
        }
        if n >= 5 {
            for i in 0..8 {
                self.b(16 + i, 31 - i, 6 + ((brev(3, 7 - i) as i32) << 3), false);
            }
        }
        if n == 6 {
            for i in 0..16 {
                self.h(32 + i * 2, 33 + i * 2, i & 1 != 0);
            }
        }
        if n >= 4 {
            for i in 0..4 {
                self.b(8 + i, 15 - i, 12 + ((brev(2, 3 - i) as i32) << 4), false);
            }
        }
        if n >= 5 {
            for i in 0..8 {
                self.h(16 + 2 * i, 17 + 2 * i, i & 1 != 0);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..2 {
                    self.b(
                        62 - i * 4 - j,
                        33 + i * 4 + j,
                        60 - 16 * brev(2, i) as i32 + 64 * j as i32,
                        true,
                    );
                }
            }
        }
        if n >= 3 {
            for i in 0..2 {
                self.b(4 + i, 7 - i, 56 - 32 * i as i32, false);
            }
        }
        if n >= 4 {
            for i in 0..4 {
                self.h(8 + 2 * i, 9 + 2 * i, i & 1 != 0);
            }
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..2 {
                    self.b(
                        30 - 4 * i - j,
                        17 + 4 * i + j,
                        24 + ((j as i32) << 6) + ((1 - i as i32) << 5),
                        true,
                    );
                }
            }
        }
        if n == 6 {
            for i in 0..8 {
                for j in 0..2 {
                    self.h(32 + i * 4 + j, 35 + i * 4 - j, i & 1 != 0);
                }
            }
        }
        for i in 0..2 {
            self.b(2 * i, 2 * i + 1, 32 + 16 * i as i32, i == 0);
        }
        if n >= 3 {
            for i in 0..2 {
                self.h(4 + 2 * i, 5 + 2 * i, i != 0);
            }
        }
        if n >= 4 {
            for i in 0..2 {
                self.b(14 - i, 9 + i, 48 + 64 * i as i32, true);
            }
        }
        if n >= 5 {
            for i in 0..4 {
                for j in 0..2 {
                    self.h(16 + 4 * i + j, 19 + 4 * i - j, i & 1 != 0);
                }
            }
        }
        if n == 6 {
            for i in 0..2 {
                for j in 0..4 {
                    self.b(
                        61 - i * 8 - j,
                        34 + i * 8 + j,
                        56 - i as i32 * 32 + ((j >> 1) as i32) * 64,
                        true,
                    );
                }
            }
        }
        for i in 0..2 {
            self.h(i, 3 - i, false);
        }
        if n >= 3 {
            self.b(6, 5, 32, true);
        }
        if n >= 4 {
            for i in 0..2 {
                for j in 0..2 {
                    self.h(8 + 4 * i + j, 11 + 4 * i - j, i != 0);
                }
            }
        }
        if n >= 5 {
            for i in 0..4 {
                self.b(29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..4 {
                    self.h(32 + 8 * i + j, 39 + 8 * i - j, i & 1 != 0);
                }
            }
        }
        if n >= 3 {
            for i in 0..4 {
                self.h(i, 7 - i, false);
            }
        }
        if n >= 4 {
            for i in 0..2 {
                self.b(13 - i, 10 + i, 32, true);
            }
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..4 {
                    self.h(16 + i * 8 + j, 23 + i * 8 - j, i != 0);
                }
            }
        }
        if n == 6 {
            for i in 0..8 {
                self.b(59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
            }
        }
        if n >= 4 {
            for i in 0..8 {
                self.h(i, 15 - i, false);
            }
        }
        if n >= 5 {
            for i in 0..4 {
                self.b(27 - i, 20 + i, 32, true);
            }
        }
        if n == 6 {
            for i in 0..8 {
                self.h(32 + i, 47 - i, false);
                self.h(48 + i, 63 - i, true);
            }
        }
        if n >= 5 {
            for i in 0..16 {
                self.h(i, 31 - i, false);
            }
        }
        if n == 6 {
            for i in 0..8 {
                self.b(55 - i, 40 + i, 32, true);
            }
            for i in 0..32 {
                self.h(i, 63 - i, false);
            }
        }
    }

    /// The inverse ADST input array permutation (7.13.2.4).
    #[inline(always)]
    fn adst_in(&mut self, n0: usize) {
        let mut copy = [0i32; 16];
        for (c, t) in copy.iter_mut().zip(self.t.iter()).take(n0) {
            *c = *t;
        }
        for i in 0..n0 {
            self.t[i] = get(&copy, if i & 1 != 0 { i - 1 } else { n0 - i - 1 });
        }
    }

    /// The inverse ADST output array permutation (7.13.2.5).
    #[inline(always)]
    fn adst_out(&mut self, n: u32) {
        let n0 = 1usize << n;
        let mut copy = [0i32; 16];
        for (c, t) in copy.iter_mut().zip(self.t.iter()).take(n0) {
            *c = *t;
        }
        for i in 0..n0 {
            let a = (i >> 3) & 1;
            let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
            let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
            let d = (i & 1) ^ ((i >> 1) & 1);
            let v = copy[((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n)];
            self.t[i] = if i & 1 != 0 { v.wrapping_neg() } else { v };
        }
    }

    /// The inverse ADST4 (7.13.2.6).
    #[inline(always)]
    fn adst4(&mut self) {
        let t = [
            i64::from(self.t[0]),
            i64::from(self.t[1]),
            i64::from(self.t[2]),
            i64::from(self.t[3]),
        ];
        let s0 = 1321 * t[0] + 3803 * t[2] + 2482 * t[3];
        let s1 = 2482 * t[0] - 1321 * t[2] - 3803 * t[3];
        let s2 = 3344 * (t[0] - t[2] + t[3]);
        let s3 = 3344 * t[1];
        self.t[0] = round12(s0 + s3);
        self.t[1] = round12(s1 + s3);
        self.t[2] = round12(s2);
        self.t[3] = round12(s0 + s1 - s3);
    }

    /// The inverse ADST8 (7.13.2.7).
    #[inline(always)]
    fn adst8(&mut self) {
        self.adst_in(8);
        for i in 0..4 {
            self.b(2 * i, 2 * i + 1, 60 - 16 * i as i32, true);
        }
        for i in 0..4 {
            self.h(i, 4 + i, false);
        }
        for i in 0..2 {
            self.b(4 + 3 * i, 5 + i, 48 - 32 * i as i32, true);
        }
        for i in 0..2 {
            for j in 0..2 {
                self.h(4 * j + i, 2 + 4 * j + i, false);
            }
        }
        for i in 0..2 {
            self.b(2 + 4 * i, 3 + 4 * i, 32, true);
        }
        self.adst_out(3);
    }

    /// The inverse ADST16 (7.13.2.8).
    #[inline(always)]
    fn adst16(&mut self) {
        self.adst_in(16);
        for i in 0..8 {
            self.b(2 * i, 2 * i + 1, 62 - 8 * i as i32, true);
        }
        for i in 0..8 {
            self.h(i, 8 + i, false);
        }
        for i in 0..2 {
            self.b(8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, true);
            self.b(13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, true);
        }
        for i in 0..4 {
            for j in 0..2 {
                self.h(8 * j + i, 4 + 8 * j + i, false);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.b(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i as i32, true);
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                self.h(4 * j + i, 2 + 4 * j + i, false);
            }
        }
        for i in 0..4 {
            self.b(2 + 4 * i, 3 + 4 * i, 32, true);
        }
        self.adst_out(4);
    }

    /// The inverse identity transforms (7.13.2.15).
    #[inline(always)]
    fn identity(&mut self, n: u32) {
        for v in self.t.iter_mut().take(1 << n) {
            *v = match n {
                2 => round12(i64::from(*v) * 5793),
                3 => v.wrapping_mul(2),
                4 => round12(i64::from(*v) * 11586),
                _ => v.wrapping_mul(4),
            };
        }
    }

    /// The inverse Walsh-Hadamard transform (7.13.2.10).
    #[inline(always)]
    fn wht(&mut self, shift: u32) {
        let mut a = self.t[0] >> shift;
        let mut c = self.t[1] >> shift;
        let mut d = self.t[2] >> shift;
        let mut b = self.t[3] >> shift;
        a = a.wrapping_add(c);
        d = d.wrapping_sub(b);
        let e = a.wrapping_sub(d) >> 1;
        b = e.wrapping_sub(b);
        c = e.wrapping_sub(c);
        a = a.wrapping_sub(b);
        d = d.wrapping_add(c);
        self.t[0] = a;
        self.t[1] = b;
        self.t[2] = c;
        self.t[3] = d;
    }
}

pub(crate) const KIND_DCT: u32 = 0;
pub(crate) const KIND_ADST: u32 = 1;
pub(crate) const KIND_IDENTITY: u32 = 2;

/// Which 1D transforms `tx_type` is made of, rows and columns; the types
/// are the specification's, in its order (`DCT_DCT`, `ADST_DCT`, ...).
#[inline(always)]
#[allow(
    clippy::match_same_arms,
    reason = "an arm for each type, in the specification's order"
)]
pub(crate) fn kinds(tx_type: u8) -> (u32, u32) {
    const D: u32 = KIND_DCT;
    const A: u32 = KIND_ADST;
    const I: u32 = KIND_IDENTITY;
    match tx_type {
        0 => (D, D),
        1 => (D, A),
        2 => (A, D),
        3 => (A, A),
        4 => (D, A),
        5 => (A, D),
        6..=8 => (A, A),
        9 => (I, I),
        10 => (I, D),
        11 => (D, I),
        12 => (I, A),
        13 => (A, I),
        14 => (I, A),
        _ => (A, I),
    }
}

/// `(flipUD, flipLR)` of 7.12.3.
#[inline(always)]
fn flips(tx_type: u8) -> (bool, bool) {
    (
        matches!(tx_type, 4 | 6 | 8 | 14),
        matches!(tx_type, 5 | 6 | 7 | 15),
    )
}

/// `v`, which is the same for every item, as a number that a compiler has to
/// take for `item`'s own; `item` is less than `1 << 31`.
///
/// NVIDIA's compiler (seen with driver 595 on an RTX 5060) keeps what it
/// knows to be the same for a group of 32 threads in one register for them
/// all. Where those threads then went separate ways inside [`transform`],
/// because their blocks differ in size, the first way out overwrote the
/// clamp's bounds for the others: their columns came out as the lower bound.
#[inline(always)]
pub(crate) fn own(v: u32, item: u32) -> u32 {
    v + (item >> 31)
}

/// One 1D transform of `1 << n` values, its intermediates clamped to `r`
/// bits, which must be [`own`].
#[inline(never)]
pub(crate) fn transform(t: &mut [i32; 64], kind: u32, n: u32, r: u32) {
    let mut l = Line {
        t,
        lo: -(1 << (r - 1)),
        hi: (1 << (r - 1)) - 1,
    };
    // Each size on its own, so that its angles and permutations are
    // worked out where it is compiled.
    match (kind, n) {
        (KIND_DCT, 2) => l.dct(2),
        (KIND_DCT, 3) => l.dct(3),
        (KIND_DCT, 4) => l.dct(4),
        (KIND_DCT, 5) => l.dct(5),
        (KIND_DCT, _) => l.dct(6),
        (KIND_ADST, 2) => l.adst4(),
        (KIND_ADST, 3) => l.adst8(),
        (KIND_ADST, _) => l.adst16(),
        _ => l.identity(n),
    }
}

/// The row transforms (7.13.3) of up to eight rows of a transform block:
/// its coefficients into `residual`, mirrored if the block's type flips
/// left and right.
///
/// # Safety
/// See [`Picture`]: its addresses hold what the commands say.
pub unsafe fn av1_tx_rows(p: &Picture, item: u32) {
    // SAFETY: the item and its command are in the arrays.
    let (tx, first) = unsafe {
        let piece = load(p.row_items, item);
        (load(p.txs, piece.cmd), u32::from(piece.y) * TX_LINES)
    };
    let (n, w) = (u32::from(tx.log2w), 1u32 << tx.log2w);
    let lossless = tx.lossless != 0;
    let (kind, _) = kinds(tx.tx_type);
    let (_, flip) = flips(tx.tx_type);
    let shift = if lossless {
        0
    } else {
        get(&TRANSFORM_ROW_SHIFT, tx.tx_sz as usize) as u32
    };
    let rect = tx.log2w.abs_diff(tx.log2h) == 1;
    let (rows, cols) = (u32::from(tx.rows), u32::from(tx.cols));
    let last = rows.min(first + TX_LINES);
    let mut i = first;
    while i < last {
        let mut t = [0i32; 64];
        let mut j = 0;
        while j < cols {
            // SAFETY: a coefficient of the block.
            let v = unsafe { load(p.coefs, tx.coef + i * cols + j) };
            *at_mut(&mut t, j as usize) = if rect {
                round12(i64::from(v) * 2896)
            } else {
                v
            };
            j += 1;
        }
        if lossless {
            Line {
                t: &mut t,
                lo: 0,
                hi: 0,
            }
            .wht(2);
        } else {
            transform(&mut t, kind, n, own(p.bit_depth + 8, item));
        }
        let mut j = 0;
        while j < w {
            let to = if flip { w - 1 - j } else { j };
            // SAFETY: this row of the block's residual is this item's.
            unsafe {
                *p.residual.add((tx.residual + i * w + to) as usize) =
                    round2(get(&t, j as usize), shift);
            }
            j += 1;
        }
        i += 1;
    }
}

/// The column transforms (7.13.3) of up to eight columns of a transform
/// block, in `residual` in place, upside down if the block's type flips
/// so. Rows past the coefficients' are zeros nothing wrote.
///
/// # Safety
/// As [`av1_tx_rows`], which ran before.
pub unsafe fn av1_tx_columns(p: &Picture, item: u32) {
    // SAFETY: the item and its command are in the arrays.
    let (tx, first) = unsafe {
        let piece = load(p.column_items, item);
        (load(p.txs, piece.cmd), u32::from(piece.x) * TX_LINES)
    };
    let (n, w, h) = (u32::from(tx.log2h), 1u32 << tx.log2w, 1u32 << tx.log2h);
    let lossless = tx.lossless != 0;
    let (_, kind) = kinds(tx.tx_type);
    let (flip, _) = flips(tx.tx_type);
    let shift = if lossless { 0 } else { 4 };
    let r = own((p.bit_depth + 6).max(16), item);
    let (lo, hi) = (-(1i32 << (r - 1)), (1i32 << (r - 1)) - 1);
    let last = w.min(first + TX_LINES);
    let mut j = first;
    while j < last {
        let mut t = [0i32; 64];
        let mut i = 0;
        while i < u32::from(tx.rows) {
            // SAFETY: a value the row transforms wrote.
            *at_mut(&mut t, i as usize) =
                unsafe { load(p.residual, tx.residual + i * w + j) }.clip(lo, hi);
            i += 1;
        }
        if lossless {
            Line {
                t: &mut t,
                lo: 0,
                hi: 0,
            }
            .wht(0);
        } else {
            transform(&mut t, kind, n, r);
        }
        let mut i = 0;
        while i < h {
            let to = if flip { h - 1 - i } else { i };
            // SAFETY: this column of the block's residual is this item's.
            unsafe {
                *p.residual.add((tx.residual + to * w + j) as usize) =
                    round2(get(&t, i as usize), shift);
            }
            i += 1;
        }
        j += 1;
    }
}

/// Adds up to 16x16 values of a residual to `CurrFrame` (7.12.3).
///
/// # Safety
/// As [`av1_tx_columns`], which ran before.
pub unsafe fn av1_add(p: &Picture, item: u32) {
    // SAFETY: the item and its command are in the arrays.
    let (a, piece) = unsafe {
        let piece = load(p.add_items, item);
        (load(p.adds, piece.cmd), piece)
    };
    let (w, h) = (1u32 << a.log2w, 1u32 << a.log2h);
    let (x0, y0) = (
        u32::from(piece.x) * INTRA_PIECE,
        u32::from(piece.y) * INTRA_PIECE,
    );
    let max = p.max();
    let mut y = y0;
    while y < h.min(y0 + INTRA_PIECE) {
        let row = p.at(a.plane.min(2) as usize, u32::from(a.x), u32::from(a.y) + y);
        let mut x = x0;
        while x < w.min(x0 + INTRA_PIECE) {
            // SAFETY: the block's own samples, inside the plane.
            unsafe {
                let r = load(p.residual, a.residual + y * w + x);
                let o = row.add(x as usize);
                *o = i32::from(*o).wrapping_add(r).clip(0, max) as u16;
            }
            x += 1;
        }
        y += 1;
    }
}

// ---------------------------------------------------------------------------
// Inter prediction (7.11.3)
// ---------------------------------------------------------------------------

/// Eight by eight values of a prediction, before the rounding that makes
/// samples of them.
pub(crate) type Values = [i32; 64];

/// The columns `x..x + w` and rows `y..y + h` (8 at most) of the block
/// prediction `from`, by the block inter prediction process (7.11.3.4) or
/// the block warp process (7.11.3.5): a row every eight values of `out`.
/// `bx`, `by` is the block's place in the plane, which the warp is of.
///
/// A filter reads the samples under its taps that are not zero, and those
/// alone: what lies beyond may be another block's, still to come.
///
/// # Safety
/// The reference is there.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(crate) unsafe fn predict(
    p: &Picture,
    plane: usize,
    from: &Pred,
    compound: bool,
    [bx, by]: [u32; 2],
    [x, y, w, h]: [u32; 4],
    out: &mut Values,
) {
    let deep = p.bit_depth == 12;
    let round0 = if deep { 5 } else { 3 };
    let round1 = match (compound, deep) {
        (true, _) => 7,
        (false, true) => 9,
        _ => 11,
    };
    let r = of(&p.refs, from.slot as usize);
    let (last_x, last_y) = (get(&r.last_x, plane), get(&r.last_y, plane));
    let (src, stride) = (get(&r.planes, plane), get(&r.stride, plane));
    let mut mid = [0i32; 8 * 23];
    if from.warped != 0 {
        // SAFETY: the warp the command names.
        let warp = unsafe { load(p.warps, from.x as u32) };
        let (sub_x, sub_y) = p.sub(plane);
        let wp = &warp.params;
        let src_x = i64::from((bx + x + 4) << sub_x);
        let src_y = i64::from((by + y + 4) << sub_y);
        let dst_x = i64::from(wp[2]) * src_x + i64::from(wp[3]) * src_y + i64::from(wp[0]);
        let dst_y = i64::from(wp[4]) * src_x + i64::from(wp[5]) * src_y + i64::from(wp[1]);
        let (x4, y4) = (dst_x >> sub_x, dst_y >> sub_y);
        let (ix4, sx4) = ((x4 >> 16) as i32, (x4 & 0xFFFF) as i32);
        let (iy4, sy4) = ((y4 >> 16) as i32, (y4 & 0xFFFF) as i32);
        let mut i = 0i32;
        while i < 15 {
            let yy = (iy4 + i - 7).clip(0, last_y) as u32;
            // SAFETY: a row of the reference.
            let row = unsafe { src.add((yy * stride) as usize) };
            let mut c = 0i32;
            while c < 8 {
                let sx = sx4 + warp.alpha * (c - 4) + warp.beta * (i - 7);
                let f = of(&WARPED_FILTERS, (round2(sx, 10) + 64) as usize);
                let mut s = 0;
                let mut t = 0i32;
                while t < 8 {
                    let xx = (ix4 + c - 7 + t).clip(0, last_x);
                    // SAFETY: a sample of the row.
                    s += get(f, t as usize) * i32::from(unsafe { *row.add(xx as usize) });
                    t += 1;
                }
                *at_mut(&mut mid, (i * 8 + c) as usize) = round2(s, round0);
                c += 1;
            }
            i += 1;
        }
        let mut i = 0i32;
        while i < 8 {
            let mut c = 0i32;
            while c < 8 {
                let sy = sy4 + warp.gamma * (c - 4) + warp.delta * (i - 4);
                let f = of(&WARPED_FILTERS, (round2(sy, 10) + 64) as usize);
                let mut s = 0;
                let mut t = 0i32;
                while t < 8 {
                    s += get(f, t as usize) * get(&mid, ((i + t) * 8 + c) as usize);
                    t += 1;
                }
                *at_mut(out, (i * 8 + c) as usize) = round2(s, round1);
                c += 1;
            }
            i += 1;
        }
        return;
    }
    let (step_x, step_y) = (r.step_x, r.step_y);
    let first_x = from.x + step_x * x as i32;
    let down = (from.y & 1023) + step_y * y as i32;
    let top = (from.y >> 10) + (down >> 10) - 3;
    let down = down & 1023;
    let fx = of(&SUBPEL_FILTERS, from.filter_x as usize);
    let fy = of(&SUBPEL_FILTERS, from.filter_y as usize);
    // With no vertical filter, the block's own rows alone.
    let (mut i, rows) = if step_y == 1024 && down >> 6 == 0 {
        (3, 3 + h as i32)
    } else {
        (0, ((down + step_y * (h as i32 - 1)) >> 10) + 8)
    };
    while i < rows {
        let yy = (top + i).clip(0, last_y) as u32;
        // SAFETY: a row of the reference.
        let row = unsafe { src.add((yy * stride) as usize) };
        let mut c = 0i32;
        while c < w as i32 {
            let at = first_x + step_x * c;
            let f = of(fx, ((at >> 6) & 15) as usize);
            let base = (at >> 10) - 3;
            let mut s = 0;
            let mut t = 0i32;
            while t < 8 {
                let tap = get(f, t as usize);
                if tap != 0 {
                    let xx = (base + t).clip(0, last_x);
                    // SAFETY: a sample of the row.
                    s += tap * i32::from(unsafe { *row.add(xx as usize) });
                }
                t += 1;
            }
            *at_mut(&mut mid, (i * 8 + c) as usize) = round2(s, round0);
            c += 1;
        }
        i += 1;
    }
    let mut i = 0i32;
    while i < h as i32 {
        let at = down + step_y * i;
        let f = of(fy, ((at >> 6) & 15) as usize);
        let base = at >> 10;
        let mut c = 0i32;
        while c < w as i32 {
            let mut s = 0;
            let mut t = 0i32;
            while t < 8 {
                let tap = get(f, t as usize);
                if tap != 0 {
                    s += tap * get(&mid, ((base + t) * 8 + c) as usize);
                }
                t += 1;
            }
            *at_mut(out, (i * 8 + c) as usize) = round2(s, round1);
            c += 1;
        }
        i += 1;
    }
}

/// `Mask[ y ][ x ]` as a block of a plane sees it (7.11.3.14).
///
/// # Safety
/// The mask is there.
#[inline(always)]
unsafe fn mask_at(mask: *const u8, stride: u32, sub: (u32, u32), x: u32, y: u32) -> i32 {
    // SAFETY: the caller's.
    let m = |x: u32, y: u32| i32::from(unsafe { load(mask, y * stride + x) });
    match sub {
        (0, _) => m(x, y),
        (_, 0) => round2(m(2 * x, y) + m(2 * x + 1, y), 1),
        _ => {
            let (x, y) = (2 * x, 2 * y);
            round2(m(x, y) + m(x + 1, y) + m(x, y + 1) + m(x + 1, y + 1), 2)
        }
    }
}

#[inline(always)]
fn obmc_mask(len: u32, i: u32) -> i32 {
    let i = i as usize;
    match len {
        2 => get(&OBMC_MASK_2, i),
        4 => get(&OBMC_MASK_4, i),
        8 => get(&OBMC_MASK_8, i),
        16 => get(&OBMC_MASK_16, i),
        _ => get(&OBMC_MASK_32, i),
    }
}

/// Up to 8x8 samples of an inter predicted block of a plane: its
/// predictions, blended, and its neighbours' overlapped on them.
///
/// # Safety
/// See [`Picture`]: its addresses hold what the commands say.
pub unsafe fn av1_inter(p: &Picture, item: u32) {
    // SAFETY: the item and its command are in the arrays.
    let (b, piece) = unsafe {
        let piece = load(p.inter_items, item);
        (load(p.inters, piece.cmd), piece)
    };
    let plane = b.plane.min(2) as usize;
    let sub = p.sub(plane);
    let (x, y) = (
        u32::from(piece.x) * INTER_PIECE,
        u32::from(piece.y) * INTER_PIECE,
    );
    let (bw, bh) = (u32::from(b.w), u32::from(b.h));
    let (w, h) = (INTER_PIECE.min(bw - x), INTER_PIECE.min(bh - y));
    let at = [u32::from(b.x), u32::from(b.y)];
    let max = p.max();
    let compound = matches!(
        b.kind,
        INTER_AVERAGE | INTER_DISTANCE | INTER_WEDGE | INTER_DIFF
    );
    let mut first = [0i32; 64];
    let mut second = [0i32; 64];
    // SAFETY: the references the command names.
    unsafe {
        predict(
            p,
            plane,
            &b.preds[0],
            compound,
            at,
            [x, y, w, h],
            &mut first,
        );
        if compound {
            predict(p, plane, &b.preds[1], true, at, [x, y, w, h], &mut second);
        }
    }
    // `InterPostRound`: 4, or 2 at 12 bits, for a compound block.
    let post = match (compound, p.bit_depth) {
        (false, _) => 0,
        (_, 12) => 2,
        _ => 4,
    };
    let stride = u32::from(b.mask_stride);
    let mut i = 0;
    while i < h {
        let mut j = 0;
        while j < w {
            let k = (i * 8 + j) as usize;
            let (p0, p1) = (get(&first, k), get(&second, k));
            let v = match b.kind {
                INTER_SINGLE => p0,
                INTER_AVERAGE => round2(p0 + p1, 1 + post),
                INTER_DISTANCE => round2(p0 * i32::from(b.w0) + p1 * i32::from(b.w1), 4 + post),
                INTER_WEDGE | INTER_DIFF => {
                    let m = if b.kind == INTER_WEDGE {
                        // SAFETY: the block's mask among the wedges.
                        unsafe {
                            let mask = p.wedges.add(b.mask as usize);
                            mask_at(mask, stride, sub, x + j, y + i)
                        }
                    } else if plane == 0 {
                        // The difference weight mask process (7.11.3.12).
                        let diff = round2((p0 - p1).abs(), p.bit_depth - 8 + post);
                        let m = (38 + diff / 16).min(64);
                        let m = if b.mode != 0 { 64 - m } else { m };
                        // SAFETY: this sample's place in the block's mask.
                        unsafe {
                            let o = b.mask + (y + i) * stride + x + j;
                            *p.masks.add(o as usize) = m as u8;
                        }
                        m
                    } else {
                        // SAFETY: the mask the luma block's items wrote.
                        unsafe {
                            let mask = p.masks.add(b.mask as usize);
                            mask_at(mask, stride, sub, x + j, y + i)
                        }
                    };
                    round2(m * p0 + (64 - m) * p1, 6 + post)
                }
                _ => {
                    let m = if b.kind == INTER_INTRA_WEDGE {
                        // SAFETY: the block's mask among the wedges.
                        unsafe {
                            let mask = p.wedges.add(b.mask as usize);
                            mask_at(mask, stride, sub, x + j, y + i)
                        }
                    } else {
                        // The intra mode variant mask process (7.11.3.13).
                        let scale = 128 / bw.max(bh).max(1);
                        match b.mode {
                            1 => get(&II_WEIGHTS_1D, ((y + i) * scale) as usize),
                            2 => get(&II_WEIGHTS_1D, ((x + j) * scale) as usize),
                            3 => get(&II_WEIGHTS_1D, ((y + i).min(x + j) * scale) as usize),
                            _ => 32,
                        }
                    };
                    // SAFETY: the block's own sample, inside the plane.
                    let intra = i32::from(unsafe { *p.at(plane, at[0] + x + j, at[1] + y + i) });
                    round2(m * intra + (64 - m) * p0.clip(0, max), 6)
                }
            };
            *at_mut(&mut first, k) = v.clip(0, max);
            j += 1;
        }
        i += 1;
    }
    // The overlapped motion compensation process (7.11.3.9).
    let mut o = 0;
    while o < b.overlaps {
        // SAFETY: one of the block's overlaps.
        let ov = unsafe { load(p.overlaps, b.first_overlap + o) };
        o += 1;
        let (ox, oy) = (u32::from(ov.x), u32::from(ov.y));
        let (px, py) = (at[0] + x, at[1] + y);
        let (x0, x1) = (px.max(ox), (px + w).min(ox + u32::from(ov.w)));
        let (y0, y1) = (py.max(oy), (py + h).min(oy + u32::from(ov.h)));
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        let part = [x0 - ox, y0 - oy, x1 - x0, y1 - y0];
        // SAFETY: the reference the overlap names.
        unsafe { predict(p, plane, &ov.pred, false, [ox, oy], part, &mut second) };
        let mut i = 0;
        while i < y1 - y0 {
            let mut j = 0;
            while j < x1 - x0 {
                let m = if ov.pass == 0 {
                    obmc_mask(u32::from(ov.h), part[1] + i)
                } else {
                    obmc_mask(u32::from(ov.w), part[0] + j)
                };
                let k = ((y0 - py + i) * 8 + x0 - px + j) as usize;
                let other = get(&second, (i * 8 + j) as usize).clip(0, max);
                *at_mut(&mut first, k) = round2(m * get(&first, k) + (64 - m) * other, 6);
                j += 1;
            }
            i += 1;
        }
    }
    let mut i = 0;
    while i < h {
        let row = p.at(plane, at[0] + x, at[1] + y + i);
        let mut j = 0;
        while j < w {
            // SAFETY: the block's own samples, inside the plane.
            unsafe { *row.add(j as usize) = get(&first, (i * 8 + j) as usize) as u16 };
            j += 1;
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Intra prediction (7.11.2), palettes (7.11.4), chroma from luma (7.11.5)
// ---------------------------------------------------------------------------

/// Where index 0 of an edge is in its array (`AboveRow[ -2 ]` is read).
const EDGE_OFF: usize = 16;

/// `AboveRow` or `LeftCol`.
type EdgeRow = [u16; EDGE_OFF + 128 + 16];

/// The intra edge filter process (7.11.2.12).
#[inline(never)]
fn filter_edge(e: &mut EdgeRow, size: usize, strength: usize) {
    if strength == 0 {
        return;
    }
    let kernel = of(&INTRA_EDGE_KERNEL, strength - 1);
    // The unfiltered values the kernel still reaches back to.
    let mut before = [i32::from(get(e, EDGE_OFF - 1)); 2];
    let last = i32::from(get(e, EDGE_OFF + size - 2));
    let at = |e: &EdgeRow, i: usize| {
        if i < size {
            i32::from(get(e, EDGE_OFF + i - 1))
        } else {
            last
        }
    };
    for i in 1..size {
        let here = at(e, i);
        let s = kernel[0] * before[0]
            + kernel[1] * before[1]
            + kernel[2] * here
            + kernel[3] * at(e, i + 1)
            + kernel[4] * at(e, i + 2);
        *at_mut(e, EDGE_OFF + i - 1) = ((s + 8) >> 4) as u16;
        before = [before[1], here];
    }
}

/// The intra edge upsample process (7.11.2.11).
#[inline(never)]
fn upsample_edge(e: &mut EdgeRow, size: usize, max: i32) {
    let mut dup = [0i32; 20];
    *at_mut(&mut dup, 0) = i32::from(get(e, EDGE_OFF - 1));
    for i in 0..=size {
        *at_mut(&mut dup, i + 1) = i32::from(get(e, EDGE_OFF + i - 1));
    }
    *at_mut(&mut dup, size + 2) = i32::from(get(e, EDGE_OFF + size - 1));
    *at_mut(e, EDGE_OFF - 2) = get(&dup, 0) as u16;
    for i in 0..size {
        let s = -get(&dup, i) + 9 * get(&dup, i + 1) + 9 * get(&dup, i + 2) - get(&dup, i + 3);
        *at_mut(e, EDGE_OFF + 2 * i - 1) = round2(s, 4).clip(0, max) as u16;
        *at_mut(e, EDGE_OFF + 2 * i) = get(&dup, i + 2) as u16;
    }
}

#[inline(always)]
pub(crate) fn smooth_weight(log2: u8, i: u32) -> i32 {
    let i = i as usize;
    match log2 {
        2 => get(&SM_WEIGHTS_TX_4X4, i),
        3 => get(&SM_WEIGHTS_TX_8X8, i),
        4 => get(&SM_WEIGHTS_TX_16X16, i),
        5 => get(&SM_WEIGHTS_TX_32X32, i),
        _ => get(&SM_WEIGHTS_TX_64X64, i),
    }
}

/// Up to 16x16 samples of an intra predicted transform block (all of it
/// for a recursive filter or chroma from luma), with its residual added.
///
/// # Safety
/// See [`Picture`]; and everything the block's edges are in is final.
pub unsafe fn av1_intra(p: &Picture, item: u32) {
    // SAFETY: the item and its command are in the arrays.
    let (b, piece) = unsafe {
        let piece = load(p.intra_items, item);
        (load(p.intras, piece.cmd), piece)
    };
    let w = 1u32 << b.log2w;
    let whole = b.mode == INTRA_CFL;
    let size = if whole { 64 } else { INTRA_PIECE };
    let (x0, y0) = (
        u32::from(piece.x) * INTRA_PIECE,
        u32::from(piece.y) * INTRA_PIECE,
    );
    let max = p.max();
    let to = p.at(b.plane.min(2) as usize, u32::from(b.x), u32::from(b.y));
    let stride = get(&p.stride, b.plane.min(2) as usize);
    // SAFETY: the block's own samples and residual.
    unsafe {
        intra_piece(p, &b, [x0, y0, x0 + size, y0 + size], |x, y, v| {
            let r = if b.residual == NO_RESIDUAL {
                0
            } else {
                load(p.residual, b.residual + y * w + x)
            };
            *to.add((y * stride + x) as usize) = v.wrapping_add(r).clip(0, max) as u16;
        });
    }
}

/// The columns `x0..x1` and rows `y0..y1` (as far as the block goes) of an
/// intra prediction, given to `put` as `(x, y, value)` in the block; a
/// recursive filter's block is put in the picture whole instead.
///
/// # Safety
/// Everything the block's edges are in is final.
#[inline(always)]
pub(crate) unsafe fn intra_piece(
    p: &Picture,
    b: &Intra,
    [x0, y0, x1, y1]: [u32; 4],
    mut put: impl FnMut(u32, u32, i32),
) {
    let plane = b.plane.min(2) as usize;
    let (bx, by) = (u32::from(b.x), u32::from(b.y));
    let (w, h) = (1u32 << b.log2w, 1u32 << b.log2h);
    let max = p.max();
    let have_left = b.flags & HAVE_LEFT != 0;
    let have_above = b.flags & HAVE_ABOVE != 0;
    // SAFETY: (of the calls) a sample of the edge, inside the plane.
    let px = |x: u32, y: u32| unsafe { *p.at(plane, x, y) };
    let base = 1i32 << (p.bit_depth - 1);

    // The edges, as far as the mode reads them.
    let mut above: EdgeRow = [0; EDGE_OFF + 128 + 16];
    let mut left: EdgeRow = [0; EDGE_OFF + 128 + 16];
    let (na, nl) = match b.mode {
        INTRA_PALETTE => (0, 0),
        INTRA_DC | INTRA_CFL => (
            if have_above { w } else { 0 },
            if have_left { h } else { 0 },
        ),
        INTRA_DIRECTIONAL => match b.angle {
            ..90 => (w + h, 0),
            90 => (w, 0),
            91..180 => (w, h),
            180 => (0, h),
            _ => (0, w + h),
        },
        _ => (w, h),
    };
    let mut i = 0;
    while i < na {
        *at_mut(&mut above, EDGE_OFF + i as usize) = if have_above {
            px(bx + i.min(u32::from(b.above) - 1), by - 1)
        } else if have_left {
            px(bx - 1, by)
        } else {
            (base - 1) as u16
        };
        i += 1;
    }
    let mut i = 0;
    while i < nl {
        *at_mut(&mut left, EDGE_OFF + i as usize) = if have_left {
            px(bx - 1, by + i.min(u32::from(b.left) - 1))
        } else if have_above {
            px(bx, by - 1)
        } else {
            (base + 1) as u16
        };
        i += 1;
    }
    let corner = match b.mode {
        INTRA_PAETH | INTRA_FILTER => true,
        INTRA_DIRECTIONAL => b.angle != 90 && b.angle != 180,
        _ => false,
    };
    if corner {
        let c = if have_above && have_left {
            px(bx - 1, by - 1)
        } else if have_above {
            px(bx, by - 1)
        } else if have_left {
            px(bx - 1, by)
        } else {
            base as u16
        };
        *at_mut(&mut above, EDGE_OFF - 1) = c;
        *at_mut(&mut left, EDGE_OFF - 1) = c;
    }

    if b.mode == INTRA_FILTER {
        // SAFETY: this item has the whole block.
        unsafe { filter_intra(p, b, &above, &left) };
        return;
    }

    let mut dc = 0;
    let mut average = 0;
    if b.mode == INTRA_DC || b.mode == INTRA_CFL {
        let mut sum = 0i32;
        for v in above.iter().skip(EDGE_OFF).take(na as usize) {
            sum += i32::from(*v);
        }
        for v in left.iter().skip(EDGE_OFF).take(nl as usize) {
            sum += i32::from(*v);
        }
        let n = (na + nl) as i32;
        dc = if n == 0 {
            base
        } else {
            (sum + (n >> 1)) / n.max(1)
        };
        if b.mode == INTRA_CFL {
            let mut i = 0;
            while i < h {
                let mut j = 0;
                while j < w {
                    // SAFETY: the luma of the block, which is final.
                    average += unsafe { luma_at(p, b, j, i) };
                    j += 1;
                }
                i += 1;
            }
            average = round2(average, u32::from(b.log2w) + u32::from(b.log2h));
        }
    }

    let up_above = u32::from(b.flags & UPSAMPLE_ABOVE != 0);
    let up_left = u32::from(b.flags & UPSAMPLE_LEFT != 0);
    let angle = i32::from(b.angle);
    let (mut dx, mut dy) = (0, 0);
    if b.mode == INTRA_DIRECTIONAL {
        if angle > 90 && angle < 180 && w + h >= 24 && b.aux != 0 {
            // The filter corner process (7.11.2.7).
            let s = i32::from(get(&left, EDGE_OFF)) * 5
                + i32::from(get(&above, EDGE_OFF - 1)) * 6
                + i32::from(get(&above, EDGE_OFF)) * 5;
            let v = round2(s, 4) as u16;
            *at_mut(&mut left, EDGE_OFF - 1) = v;
            *at_mut(&mut above, EDGE_OFF - 1) = v;
        }
        filter_edge(
            &mut above,
            b.filter_above as usize,
            b.strength_above as usize,
        );
        filter_edge(&mut left, b.filter_left as usize, b.strength_left as usize);
        if up_above != 0 {
            upsample_edge(&mut above, na as usize, max);
        }
        if up_left != 0 {
            upsample_edge(&mut left, nl as usize, max);
        }
        dx = match angle {
            ..=89 => get(&DR_INTRA_DERIVATIVE, angle as usize),
            91..=179 => get(&DR_INTRA_DERIVATIVE, (180 - angle) as usize),
            _ => 0,
        };
        dy = match angle {
            91..=179 => get(&DR_INTRA_DERIVATIVE, (angle - 90) as usize),
            181.. => get(&DR_INTRA_DERIVATIVE, (270 - angle) as usize),
            _ => 0,
        };
    }
    let a = |i: i32| i32::from(get(&above, (EDGE_OFF as i32 + i) as usize));
    let l = |i: i32| i32::from(get(&left, (EDGE_OFF as i32 + i) as usize));

    let (x1, y1) = (w.min(x1), h.min(y1));
    let mut y = y0;
    while y < y1 {
        let (i, wi) = (y as i32, w as i32);
        let mut x = x0;
        while x < x1 {
            let j = x as i32;
            let v = match b.mode {
                INTRA_DC => dc,
                INTRA_CFL => {
                    // SAFETY: the luma of the block, which is final.
                    let l = unsafe { luma_at(p, b, x, y) };
                    (dc + round2signed(i32::from(b.alpha) * (l - average), 6)).clip(0, max)
                }
                #[allow(
                    clippy::cast_ptr_alignment,
                    reason = "at an even place: colours and maps, all of even sizes, are what comes before"
                )]
                INTRA_PALETTE => {
                    // SAFETY: the palette's colours and map.
                    unsafe {
                        let data = p.data.add(b.data as usize);
                        let at = (u32::from(b.py) + y) * u32::from(b.aux) + u32::from(b.px) + x;
                        let k = *data.add(16 + at as usize) as usize;
                        i32::from(*data.cast::<u16>().add(k))
                    }
                }
                INTRA_SMOOTH => {
                    let (wy, wx) = (smooth_weight(b.log2h, y), smooth_weight(b.log2w, x));
                    let s = wy * a(j)
                        + (256 - wy) * l(h as i32 - 1)
                        + wx * l(i)
                        + (256 - wx) * a(wi - 1);
                    round2(s, 9)
                }
                INTRA_SMOOTH_V => {
                    let wy = smooth_weight(b.log2h, y);
                    round2(wy * a(j) + (256 - wy) * l(h as i32 - 1), 8)
                }
                INTRA_SMOOTH_H => {
                    let wx = smooth_weight(b.log2w, x);
                    round2(wx * l(i) + (256 - wx) * a(wi - 1), 8)
                }
                INTRA_PAETH => {
                    let (t, s, c) = (a(j), l(i), a(-1));
                    let base = t + s - c;
                    let (dl, dt, dc) = ((base - s).abs(), (base - t).abs(), (base - c).abs());
                    if dl <= dt && dl <= dc {
                        s
                    } else if dt <= dc {
                        t
                    } else {
                        c
                    }
                }
                // The directional intra prediction process (7.11.2.4).
                _ => {
                    // Two samples of an edge, `at` in 1/64ths past its
                    // start.
                    let mix = |left: bool, base: i32, shift: i32| {
                        let (s, t) = if left {
                            (l(base), l(base + 1))
                        } else {
                            (a(base), a(base + 1))
                        };
                        round2(s * (32 - shift) + t * shift, 5)
                    };
                    match angle {
                        ..90 => {
                            let idx = (i + 1) * dx;
                            let base = (idx >> (6 - up_above)) + (j << up_above);
                            let last = (wi + h as i32 - 1) << up_above;
                            if base < last {
                                mix(false, base, ((idx << up_above) >> 1) & 31)
                            } else {
                                a(last)
                            }
                        }
                        90 => a(j),
                        91..180 => {
                            let idx = (j << 6) - (i + 1) * dx;
                            let base = idx >> (6 - up_above);
                            if base >= -(1 << up_above) {
                                mix(false, base, ((idx << up_above) >> 1) & 31)
                            } else {
                                let idx = (i << 6) - (j + 1) * dy;
                                let base = idx >> (6 - up_left);
                                mix(true, base, ((idx << up_left) >> 1) & 31)
                            }
                        }
                        180 => l(i),
                        _ => {
                            let idx = (j + 1) * dy;
                            let base = (idx >> (6 - up_left)) + (i << up_left);
                            mix(true, base, ((idx << up_left) >> 1) & 31)
                        }
                    }
                }
            };
            put(x, y, v);
            x += 1;
        }
        y += 1;
    }
}

/// The luma chroma sample `(x, y)` of the block `b` is scaled from
/// (7.11.5), times 8.
///
/// # Safety
/// It is in the plane.
#[inline(always)]
pub(crate) unsafe fn luma_at(p: &Picture, b: &Intra, x: u32, y: u32) -> i32 {
    let (sx, sy) = (p.ssx, p.ssy);
    let lx = ((u32::from(b.x) + x) << sx).min(u32::from(b.px) - (1 << sx));
    let ly = ((u32::from(b.y) + y) << sy).min(u32::from(b.py) - (1 << sy));
    let mut t = 0;
    let mut i = 0;
    while i <= sy {
        let mut j = 0;
        while j <= sx {
            // SAFETY: the caller's.
            t += i32::from(unsafe { *p.at(0, lx + j, ly + i) });
            j += 1;
        }
        i += 1;
    }
    t << (3 - sx - sy)
}

/// The recursive intra prediction process (7.11.2.3), in the picture: each
/// 4x2 is predicted from the ones before it. The residual comes after.
///
/// # Safety
/// The block is the caller's alone.
#[inline(never)]
unsafe fn filter_intra(p: &Picture, b: &Intra, above: &EdgeRow, left: &EdgeRow) {
    let (w, h) = (1u32 << b.log2w, 1u32 << b.log2h);
    let (plane, bx, by) = (b.plane.min(2) as usize, u32::from(b.x), u32::from(b.y));
    let max = p.max();
    let taps = of(&INTRA_FILTER_TAPS, b.aux as usize);
    // SAFETY: (of the calls) a sample of the block already predicted.
    let done = |x: u32, y: u32| i32::from(unsafe { *p.at(plane, bx + x, by + y) });
    let mut y = 0;
    while y < h {
        let mut x = 0;
        while x < w {
            let mut from = [0i32; 7];
            for (i, v) in from.iter_mut().enumerate() {
                let k = i as u32;
                *v = if i < 5 {
                    if y == 0 {
                        i32::from(get(above, EDGE_OFF + (x + k) as usize - 1))
                    } else if x == 0 && i == 0 {
                        i32::from(get(left, EDGE_OFF + y as usize - 1))
                    } else {
                        done(x + k - 1, y - 1)
                    }
                } else if x == 0 {
                    i32::from(get(left, EDGE_OFF + (y + k) as usize - 5))
                } else {
                    done(x - 1, y + k - 5)
                };
            }
            for (k, taps) in taps.iter().enumerate() {
                let mut s = 0;
                for (t, v) in taps.iter().zip(&from) {
                    s += t * v;
                }
                let k = k as u32;
                // SAFETY: a sample of the block.
                unsafe {
                    *p.at(plane, bx + x + (k & 3), by + y + (k >> 2)) =
                        round2signed(s, 4).clip(0, max) as u16;
                }
            }
            x += 4;
        }
        y += 2;
    }
    if b.residual == NO_RESIDUAL {
        return;
    }
    let mut i = 0;
    while i < w * h {
        // SAFETY: a sample of the block and its residual.
        unsafe {
            let o = p.at(plane, bx + (i & (w - 1)), by + (i >> b.log2w));
            *o = i32::from(*o)
                .wrapping_add(load(p.residual, b.residual + i))
                .clip(0, max) as u16;
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// The loop filter (7.14)
// ---------------------------------------------------------------------------

/// Filters the four samples along an edge (7.14.6). It reads the samples
/// its filter size asks for and writes the ones it changes, which no other
/// edge of the same direction reads.
///
/// # Safety
/// See [`Picture`]; and the prediction, or the vertical edges, are done.
pub unsafe fn av1_deblock(p: &Picture, item: u32) {
    // SAFETY: the edge is in the array, and the caller's.
    unsafe { deblock_edge(p, &load(p.edges, item)) }
}

/// [`av1_deblock`] of the edge `e`.
///
/// # Safety
/// As [`av1_deblock`], and the edge's samples are in the picture.
#[inline(always)]
pub(crate) unsafe fn deblock_edge(p: &Picture, e: &Edge) {
    let plane = e.plane.min(2) as usize;
    let stride = get(&p.stride, plane) as isize;
    let (step, along) = if e.pass == 0 {
        (1, stride)
    } else {
        (stride, 1)
    };
    let start = p.at(plane, u32::from(e.x4) * 4, u32::from(e.y4) * 4);
    let sh = p.bit_depth - 8;
    // 7.14.4.
    let lvl = i32::from(e.level);
    let shift = match p.sharpness {
        5.. => 2,
        1.. => 1,
        _ => 0,
    };
    let limit = if p.sharpness > 0 {
        (lvl >> shift).clip(1, 9 - p.sharpness)
    } else {
        (lvl >> shift).max(1)
    };
    let blimit = (2 * (lvl + 2) + limit) << sh;
    let limit = limit << sh;
    let thresh = (lvl >> 4) << sh;
    let one = 1 << sh;
    // Samples read on each side.
    let taps: isize = match (e.size, plane) {
        (4, _) => 2,
        (_, 1..) => 3,
        (8, _) => 4,
        _ => 7,
    };
    let mut n = 0isize;
    while n < 4 {
        let at = start.wrapping_offset(n * along);
        n += 1;
        // `get(&v,  7 + i )` is sample `i` past the edge.
        let mut v = [0i32; 14];
        let mut i = -taps;
        while i < taps {
            // SAFETY: a sample of the two transform blocks of the edge.
            *at_mut(&mut v, (7 + i) as usize) = i32::from(unsafe { *at.offset(i * step) });
            i += 1;
        }
        // The filter mask process (7.14.6.2).
        let d = |a: usize, b: usize| (get(&v, a) - get(&v, b)).abs();
        let hev = d(5, 6) > thresh || d(8, 7) > thresh;
        let mut off = d(6, 7) * 2 + d(5, 8) / 2 > blimit || d(5, 6) > limit || d(8, 7) > limit;
        if taps >= 3 {
            off |= d(4, 5) > limit || d(9, 8) > limit;
        }
        if taps >= 4 {
            off |= d(3, 4) > limit || d(10, 9) > limit;
        }
        if off {
            continue;
        }
        let mut flat = false;
        if taps >= 3 {
            flat = d(5, 6) <= one && d(8, 7) <= one && d(4, 6) <= one && d(9, 7) <= one;
            if taps >= 4 {
                flat &= d(3, 6) <= one && d(10, 7) <= one;
            }
        }
        let flat2 = taps == 7
            && flat
            && d(2, 6) <= one
            && d(1, 6) <= one
            && d(0, 6) <= one
            && d(11, 7) <= one
            && d(12, 7) <= one
            && d(13, 7) <= one;
        // SAFETY: (of the calls) a sample the edge's filter may change.
        let put = |i: isize, x: i32| unsafe { *at.offset(i * step) = x as u16 };
        if !flat {
            // The narrow filter (7.14.6.3).
            let (lo, hi) = (-(128 << sh), (128 << sh) - 1);
            let c = |x: i32| x.clip(lo, hi);
            let mid = 128 << sh;
            let (ps1, ps0) = (get(&v, 5) - mid, get(&v, 6) - mid);
            let (qs0, qs1) = (get(&v, 7) - mid, get(&v, 8) - mid);
            let f = if hev { c(ps1 - qs1) } else { 0 };
            let f = c(f + 3 * (qs0 - ps0));
            let f1 = c(f + 4) >> 3;
            let f2 = c(f + 3) >> 3;
            put(0, c(qs0 - f1) + mid);
            put(-1, c(ps0 + f2) + mid);
            if !hev {
                let f = (f1 + 1) >> 1;
                put(1, c(qs1 - f) + mid);
                put(-2, c(ps1 + f) + mid);
            }
            continue;
        }
        // The wide filters (7.14.6.4).
        let (log2, n, twice) = match (flat2, plane) {
            (true, _) => (4, 6i32, 1i32),
            (_, 0) => (3, 3, 0),
            _ => (3, 2, 1),
        };
        let mut i = -n;
        while i < n {
            let mut t = 0;
            let mut j = -n;
            while j <= n {
                let k = (i + j).clip(-(n + 1), n);
                let tap = if j.abs() <= twice { 2 } else { 1 };
                t += get(&v, (7 + k) as usize) * tap;
                j += 1;
            }
            put(i as isize, round2(t, log2));
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// CDEF (7.15)
// ---------------------------------------------------------------------------

/// The CDEF direction process (7.15.2): `(yDir, var)`.
#[inline(never)]
pub(crate) fn cdef_direction(p: &Picture, x0: u32, y0: u32) -> (usize, i32) {
    let mut cost = [0i32; 8];
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8usize {
        for j in 0..8usize {
            // SAFETY: a sample of the 8x8 block.
            let x = unsafe { *p.at(0, x0 + j as u32, y0 + i as u32) };
            let x = (i32::from(x) >> (p.bit_depth - 8)) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    let sq = |d: usize, i: usize| partial[d][i] * partial[d][i];
    for i in 0..8 {
        *at_mut(&mut cost, 2) += sq(2, i);
        *at_mut(&mut cost, 6) += sq(6, i);
    }
    *at_mut(&mut cost, 2) *= get(&DIV_TABLE, 8);
    *at_mut(&mut cost, 6) *= get(&DIV_TABLE, 8);
    for i in 0..7 {
        *at_mut(&mut cost, 0) += (sq(0, i) + sq(0, 14 - i)) * get(&DIV_TABLE, i + 1);
        *at_mut(&mut cost, 4) += (sq(4, i) + sq(4, 14 - i)) * get(&DIV_TABLE, i + 1);
    }
    *at_mut(&mut cost, 0) += sq(0, 7) * get(&DIV_TABLE, 8);
    *at_mut(&mut cost, 4) += sq(4, 7) * get(&DIV_TABLE, 8);
    for i in [1, 3, 5, 7] {
        for j in 0..5 {
            *at_mut(&mut cost, i) += sq(i, 3 + j);
        }
        *at_mut(&mut cost, i) *= get(&DIV_TABLE, 8);
        for j in 0..3 {
            *at_mut(&mut cost, i) += (sq(i, j) + sq(i, 10 - j)) * get(&DIV_TABLE, 2 * j + 2);
        }
    }
    let mut best = 0;
    let mut dir = 0;
    for (i, &c) in cost.iter().enumerate() {
        if c > best {
            best = c;
            dir = i;
        }
    }
    (dir, (best - get(&cost, (dir + 4) & 7)) >> 10)
}

#[inline(always)]
pub(crate) fn constrain(diff: i32, strength: i32, adjust: i32) -> i32 {
    let a = diff.abs();
    let mag = a.min((strength - (a >> adjust)).max(0));
    if diff < 0 { -mag } else { mag }
}

/// CDEF of one 8x8 luma block and its chroma (7.15.1), `cur` into `cdef`;
/// a copy where the block is not filtered.
///
/// # Safety
/// See [`Picture`]; and the loop filter is done.
pub unsafe fn av1_cdef(p: &Picture, item: u32) {
    let across = p.cdef_cols.max(1);
    let (c8, r8) = (item % across, item / across);
    // SAFETY: the block's index.
    let idx = unsafe { load(p.cdef_idx, item) } as usize;
    let shift = p.bit_depth - 8;
    let strength = |k: usize| {
        if idx < 8 {
            get(&p.cdef_strengths[k], idx) << shift
        } else {
            0
        }
    };
    let strengths = [strength(0), strength(1), strength(2), strength(3)];
    let (y_pri, uv_pri) = (strengths[0], strengths[2]);
    let (y_dir, var) = if y_pri != 0 || uv_pri != 0 {
        cdef_direction(p, c8 * 8, r8 * 8)
    } else {
        (0, 0)
    };
    let mut plane = 0;
    while plane < p.num_planes as usize {
        let to = get(&p.cdef, plane);
        let stride = get(&p.stride, plane);
        cdef_plane(
            p,
            plane,
            [c8, r8],
            strengths,
            p.cdef_damping,
            (y_dir, var),
            // SAFETY: the block's own sample.
            |x, y, v| unsafe { *to.add((y * stride + x) as usize) = v as u16 },
        );
        plane += 1;
    }
}

/// CDEF of the 8x8 luma block `(c8, r8)` or its chroma: each sample of
/// `plane` given to `put` as `(x, y, value)`. `strengths` are the primary
/// and secondary of luma, then of chroma, at the picture's bit depth, and
/// `(y_dir, var)` what [`cdef_direction`] finds in the block.
#[inline(always)]
pub(crate) fn cdef_plane(
    p: &Picture,
    plane: usize,
    [c8, r8]: [u32; 2],
    strengths: [i32; 4],
    damping: i32,
    (y_dir, var): (usize, i32),
    mut put: impl FnMut(u32, u32, i32),
) {
    let shift = p.bit_depth - 8;
    let (y_pri, uv_pri) = (strengths[0], strengths[2]);
    let (sub_x, sub_y) = p.sub(plane);
    let (pri, sec, dir) = if plane == 0 {
        let scale = if var >> 6 != 0 {
            floor_log2((var >> 6) as u32).min(12)
        } else {
            0
        };
        let dir = if y_pri == 0 { 0 } else { y_dir };
        let pri = if var != 0 {
            (y_pri * (4 + scale) + 8) >> 4
        } else {
            0
        };
        (pri, strengths[1], dir)
    } else {
        let dir = if uv_pri == 0 {
            0
        } else {
            get(of(of(&CDEF_UV_DIR, p.ssx as usize), p.ssy as usize), y_dir)
        };
        (uv_pri, strengths[3], dir)
    };
    let damping = damping + shift as i32 - i32::from(plane > 0);
    let adjust = |s: i32| {
        if s == 0 {
            0
        } else {
            (damping - floor_log2(s as u32)).max(0)
        }
    };
    let (pri_adjust, sec_adjust) = (adjust(pri), adjust(sec));
    let kind = ((pri >> shift) & 1) as usize;
    let (x0, y0) = ((c8 * 8) >> sub_x, (r8 * 8) >> sub_y);
    let (w, h) = (8 >> sub_x, 8 >> sub_y);
    let (xlim, ylim) = (get(&p.mi_w, plane) as i32, get(&p.mi_h, plane) as i32);
    let mut i = 0;
    while i < h {
        let mut j = 0;
        while j < w {
            let (px, py) = (x0 + j, y0 + i);
            // SAFETY: a sample of the block.
            let x = i32::from(unsafe { *p.at(plane, px, py) });
            let (mut sum, mut lo, mut hi) = (0, x, x);
            // The CDEF filter process (7.15.3).
            let mut tap = |d: usize, k: usize, sign: i32, weight: i32, s: i32, adjust: i32| {
                let [dy, dx] = get(&CDEF_DIRECTIONS[d & 7], k);
                let (tx, ty) = (px as i32 + sign * dx, py as i32 + sign * dy);
                if tx >= 0 && tx < xlim && ty >= 0 && ty < ylim {
                    // SAFETY: a sample of the frame.
                    let v = i32::from(unsafe { *p.at(plane, tx as u32, ty as u32) });
                    sum += weight * constrain(v - x, s, adjust);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            };
            for k in 0..2 {
                for sign in [-1, 1] {
                    // (A strength of zero adds nothing, and leaves the
                    // other's taps as the bounds.)
                    if pri != 0 {
                        tap(dir, k, sign, CDEF_PRI_TAPS[kind & 1][k], pri, pri_adjust);
                    }
                    if sec != 0 {
                        tap(
                            dir + 6,
                            k,
                            sign,
                            CDEF_SEC_TAPS[kind & 1][k],
                            sec,
                            sec_adjust,
                        );
                        tap(
                            dir + 2,
                            k,
                            sign,
                            CDEF_SEC_TAPS[kind & 1][k],
                            sec,
                            sec_adjust,
                        );
                    }
                }
            }
            let v = (x + ((8 + sum - i32::from(sum < 0)) >> 4)).clip(lo, hi);
            put(px, py, v);
            j += 1;
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Super-resolution (7.16)
// ---------------------------------------------------------------------------

/// Upscales up to 32x4 samples of a plane of `CdefFrame`, and of
/// `CurrFrame` if the loop restoration reads it apart. The items are the
/// planes' pieces, row by row, one plane after the other.
///
/// # Safety
/// See [`Picture`]; and CDEF is done.
pub unsafe fn av1_upscale(p: &Picture, item: u32) {
    let mut plane = 0;
    let mut item = item;
    loop {
        let n = get(&p.up_w, plane).div_ceil(UPSCALE_W) * get(&p.up_h, plane).div_ceil(UPSCALE_H);
        if item < n || plane == 2 {
            break;
        }
        item -= n;
        plane += 1;
    }
    let cols = get(&p.up_w, plane).div_ceil(UPSCALE_W).max(1);
    let (x0, y0) = (item % cols * UPSCALE_W, item / cols * UPSCALE_H);
    let x1 = get(&p.up_w, plane).min(x0 + UPSCALE_W);
    let y1 = get(&p.up_h, plane).min(y0 + UPSCALE_H);
    let max = p.max();
    let last = get(&p.mi_w, plane) as i32 - 1;
    let from = [get(&p.cdef, plane), get(&p.cur, plane)];
    let to = [get(&p.up_cdef, plane), get(&p.up_cur, plane)];
    let both = 1 + usize::from(p.upscale_cur != 0);
    for (from, to) in from.into_iter().zip(to).take(both) {
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let at = i64::from(get(&p.up_start, plane)) - (1 << 14)
                    + i64::from(x) * i64::from(get(&p.up_step, plane));
                let base = (at >> 14) as i32;
                let f = &UPSCALE_FILTER[((at & 0x3FFF) >> 8) as usize];
                let mut s = 0;
                for (k, tap) in f.iter().enumerate() {
                    let sx = (base + k as i32 - 3).clip(0, last) as u32;
                    // SAFETY: a sample of the frame.
                    s += tap * i32::from(unsafe { load(from, y * get(&p.stride, plane) + sx) });
                }
                // SAFETY: a sample of this piece.
                unsafe {
                    *to.add((y * get(&p.up_stride, plane) + x) as usize) =
                        round2(s, 7).clip(0, max) as u16;
                }
                x += 1;
            }
            y += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Loop restoration (7.17)
// ---------------------------------------------------------------------------

/// The window of samples a piece of a restoration reads: 3 around it.
const WIN: usize = RESTORE_PIECE as usize + 6;

/// Up to 8x8 samples of a restoration unit's part of a stripe, `up_cdef`
/// (and `up_cur` beyond the stripe) into `lr`.
///
/// # Safety
/// See [`Picture`]; and the filters before are done.
pub unsafe fn av1_restore(p: &Picture, item: u32) {
    // SAFETY: the item and its command are in the arrays.
    let (u, piece) = unsafe {
        let piece = load(p.restore_items, item);
        (load(p.restores, piece.cmd), piece)
    };
    let plane = u.plane.min(2) as usize;
    let (px, py) = (
        u32::from(piece.x) * RESTORE_PIECE,
        u32::from(piece.y) * RESTORE_PIECE,
    );
    let w = RESTORE_PIECE.min(u32::from(u.w) - px) as usize;
    let h = RESTORE_PIECE.min(u32::from(u.h) - py) as usize;
    let (x0, y0) = (u32::from(u.x) + px, u32::from(u.y) + py);
    let stride = get(&p.up_stride, plane);
    let max = p.max();
    let put = |i: usize, j: usize, v: i32| {
        let at = (y0 + i as u32) * stride + x0 + j as u32;
        // SAFETY: a sample of this piece.
        unsafe { *get(&p.lr, plane).add(at as usize) = v as u16 };
    };
    if u.kind == RESTORE_COPY {
        for i in 0..h {
            for j in 0..w {
                // SAFETY: a sample of this piece.
                let v = unsafe {
                    load(
                        get(&p.up_cdef, plane).cast_const(),
                        (y0 + i as u32) * stride + x0 + j as u32,
                    )
                };
                put(i, j, i32::from(v));
            }
        }
        return;
    }
    // The get source sample process (7.17.6).
    let mut win = [[0u16; WIN]; WIN];
    let (end_x, end_y) = (
        get(&p.up_w, plane) as i32 - 1,
        get(&p.up_h, plane) as i32 - 1,
    );
    for (i, row) in win.iter_mut().take(h + 6).enumerate() {
        let y = (y0 as i32 + i as i32 - 3).clip(0, end_y);
        let (from, y) = if y < u.start {
            (get(&p.up_cur, plane), y.max(u.start - 2))
        } else if y > u.end {
            (get(&p.up_cur, plane), y.min(u.end + 2))
        } else {
            (get(&p.up_cdef, plane), y)
        };
        for (j, v) in row.iter_mut().take(w + 6).enumerate() {
            let x = (x0 as i32 + j as i32 - 3).clip(0, end_x);
            // SAFETY: a sample of the frame.
            *v = unsafe { load(from, y as u32 * stride + x as u32) };
        }
    }
    if u.kind == RESTORE_WIENER {
        // The Wiener filter process (7.17.4).
        let deep = p.bit_depth == 12;
        let (round0, round1) = if deep { (5, 9) } else { (3, 11) };
        let filter = |a: i32, b: i32, c: i32| {
            let mid = 128 - 2 * (a + b + c);
            [a, b, c, mid, c, b, a]
        };
        let (fv, fh) = (
            filter(u.v[0], u.v[1], u.v[2]),
            filter(u.v[3], u.v[4], u.v[5]),
        );
        let offset = 1i32 << (p.bit_depth + 7 - round0 - 1);
        let limit = (1i32 << (p.bit_depth + 8 - round0)) - 1;
        let mut mid = [[0i32; 8]; WIN];
        for (row, out) in win.iter().zip(mid.iter_mut()).take(h + 6) {
            for (j, o) in out.iter_mut().take(w).enumerate() {
                let mut s = 0;
                for (k, f) in fh.iter().enumerate() {
                    s += f * i32::from(get(row, j + k));
                }
                *o = round2(s, round0).clip(-offset, limit - offset);
            }
        }
        for i in 0..h {
            for j in 0..w {
                let mut s = 0;
                for (k, f) in fv.iter().enumerate() {
                    s += f * get(of(&mid, i + k), j);
                }
                put(i, j, round2(s, round1).clip(0, max));
            }
        }
        return;
    }
    // The self guided filter process (7.17.2).
    let mut out = [[0i32; 64]; 2];
    let params = of(&SGR_PARAMS, u.set as usize);
    for pass in 0..2 {
        if params[pass * 2] != 0 {
            box_filter(p, &win, w, h, y0, pass, params, &mut out[pass]);
        }
    }
    let (w0, w1) = (u.v[0], u.v[1]);
    let w2 = 128 - w0 - w1;
    for i in 0..h {
        for j in 0..w {
            let c = i32::from(get(of(&win, i + 3), j + 3)) << 4;
            let f0 = if params[0] != 0 {
                get(&out[0], i * 8 + j)
            } else {
                c
            };
            let f1 = if params[2] != 0 {
                get(&out[1], i * 8 + j)
            } else {
                c
            };
            put(i, j, round2(w1 * c + w0 * f0 + w2 * f1, 11).clip(0, max));
        }
    }
}

/// The box filter process (7.17.3) over a piece whose first row is `y0`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn box_filter(
    p: &Picture,
    win: &[[u16; WIN]; WIN],
    w: usize,
    h: usize,
    y0: u32,
    pass: usize,
    params: &[i32; 4],
    out: &mut [i32; 64],
) {
    let r = get(params, pass * 2) as usize;
    let eps = get(params, pass * 2 + 1) as u32;
    let side = 2 * r + 1;
    let n = (side * side) as u32;
    let n2e = (n * n * eps).max(1);
    let s = ((1 << 20) + n2e / 2) / n2e;
    let one_over_n = ((1 << 12) + n / 2) / n.max(1);
    let shift = p.bit_depth - 8;
    // `A` and `B` from one before the piece to one after it.
    let mut a = [[0i32; 10]; 10];
    let mut b = [[0i32; 10]; 10];
    for i in 0..h + 2 {
        // The first filter weighs only the odd rows' A and B.
        if pass == 0 && (y0 as usize + i) & 1 == 1 {
            continue;
        }
        for j in 0..w + 2 {
            let (mut sq, mut sum) = (0u32, 0u32);
            for k in 0..side {
                let row = of(win, i + 2 - r + k);
                for l in 0..side {
                    let v = u32::from(get(row, j + 2 - r + l));
                    sq += v * v;
                    sum += v;
                }
            }
            let round = |x: u32, n: u32| if n == 0 { x } else { (x + (1 << (n - 1))) >> n };
            let d = round(sum, shift);
            let q = (round(sq, 2 * shift) * n).saturating_sub(d * d);
            let z = round2_64(i64::from(q) * i64::from(s), 20);
            let a2 = if z >= 255 {
                256
            } else if z == 0 {
                1
            } else {
                let z = z as u32;
                ((z << 8) + z / 2) / (z + 1).max(1)
            };
            let b2 = i64::from(256 - a2) * i64::from(sum) * i64::from(one_over_n);
            *at_mut(at_mut(&mut a, i), j) = a2 as i32;
            *at_mut(at_mut(&mut b, i), j) = round2_64(b2, 12) as i32;
        }
    }
    for i in 0..h {
        let odd = (y0 as usize + i) & 1 != 0;
        for j in 0..w {
            let w565 = |t: &[i32; 10]| 5 * get(t, j) + 6 * get(t, j + 1) + 5 * get(t, j + 2);
            let w343 = |t: &[i32; 10]| 3 * get(t, j) + 4 * get(t, j + 1) + 3 * get(t, j + 2);
            let w444 = |t: &[i32; 10]| 4 * (get(t, j) + get(t, j + 1) + get(t, j + 2));
            let weigh = |t: &[[i32; 10]; 10]| {
                if pass == 0 && odd {
                    w565(of(t, i + 1))
                } else if pass == 0 {
                    w565(of(t, i)) + w565(of(t, i + 2))
                } else {
                    w343(of(t, i)) + w444(of(t, i + 1)) + w343(of(t, i + 2))
                }
            };
            let v = weigh(&a) * i32::from(get(of(win, i + 3), j + 3)) + weigh(&b);
            *at_mut(out, i * 8 + j) = round2(v, if pass == 0 && odd { 8 } else { 9 });
        }
    }
}

/// Calls `$m!` with the kernels, as `name(Params)`: what makes entry points
/// of them, and the host's versions.
macro_rules! av1_kernels {
    ($m:ident, $($a:tt)*) => {
        $m! {
            $($a)*;
            av1_tx_rows(Picture),
            av1_tx_columns(Picture),
            av1_add(Picture),
            av1_inter(Picture),
            av1_intra(Picture),
            av1_deblock(Picture),
            av1_cdef(Picture),
            av1_upscale(Picture),
            av1_restore(Picture),
        }
    };
}
pub(crate) use av1_kernels;
