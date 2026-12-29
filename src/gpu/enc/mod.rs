//! Encoding on a GPU: everything done to samples (the motion search, the
//! choice of modes and sizes, the residuals and their levels, the
//! reconstruction and its filters) runs as kernels on a
//! [`Device`](super::device::Device); the CPU plans the pictures and writes
//! what the device decided.
//!
//! `kernels.rs` has the kernels, this file the driver: [`EncGpu::launch`]
//! queues all of a picture's work and does not wait for it, so that the
//! next picture, which needs only its reconstruction, can be queued after
//! it; [`EncGpu::take`] waits for what was decided. The writing is the tile
//! walker's (`encoder::device`). `docs/gpu-encode.md` has the whole design.

use std::sync::Arc;

use super::device::{Buf, DeviceError, DeviceResult, Read, bytes_of};
use super::frame::{DeviceFrame, Gpu};
use super::kernels as av1_dec;
use crate::cdf::CdfContext;
use crate::consts::{
    ALTREF2_FRAME, BWDREF_FRAME, DCT_DCT, GOLDEN_FRAME, LAST_FRAME, LAST2_FRAME, LAST3_FRAME,
    PARTITION_NONE, PARTITION_SPLIT, TX_32X32, TX_64X64, TX_SIZES_ALL,
};
use crate::encoder::{fwd, rdoq};
use crate::symbol::Coder;
use crate::tables::{
    AC_QLOOKUP, ADJUSTED_TX_SIZE, COEFF_BASE_CTX_OFFSET, DC_QLOOKUP,
    DEFAULT_INTRA_FRAME_Y_MODE_CDF, TRANSFORM_ROW_SHIFT, TX_HEIGHT, TX_HEIGHT_LOG2, TX_SIZE_SQR,
    TX_SIZE_SQR_UP, TX_WIDTH, TX_WIDTH_LOG2,
};
use av1_dec::{Picture, Reference};
use kernels as k;
use kernels::{
    CDEF_GROUPS, CDEF_SETS, CDEF_UV, CDEF_Y, CoefCosts, Costs, EncPicture, Fixed, KIND_COMPOUND,
    KIND_INTRA, KIND_SINGLE, LEVELS, MODE_PHASES, MODES, RECORD, REFS, SCANS, SEARCH_STAGES, SIDES,
    State, TRIES, TxInfo, UV_CFL, WEIGHTS, WHOLE, cdef_uv_strength, cdef_y_strength,
};

pub(crate) mod kernels;
#[cfg(test)]
mod tests;

/// The kernels, with their bodies on the host.
pub(crate) mod host {
    use super::super::device::Kernel;
    use super::k;

    macro_rules! statics {
        (; $($name:ident($params:ident)),* $(,)?) => {
            $(
                #[allow(non_upper_case_globals)]
                #[allow(
                    clippy::cast_ptr_alignment,
                    reason = "a parameter block starts a buffer, and `Device::alloc` aligns those to 256"
                )]
                pub(crate) const $name: Kernel = {
                    unsafe fn body(p: *const u8, item: u32) {
                        // SAFETY: what `Kernel::host` asks of its caller.
                        unsafe { k::$name(&*p.cast::<k::$params>(), item) }
                    }
                    Kernel { name: stringify!($name), host: body }
                };
            )*
            /// Every kernel.
            #[cfg(test)]
            pub(crate) const ALL: &[Kernel] = &[$($name),*];
        };
    }
    k::av1_enc_kernels!(statics,);
}

/// The rounds the intra blocks of a picture with inter prediction have:
/// what is not reconstructed after them is made inter.
pub(crate) const INTER_ROUNDS: u32 = 16;
/// The rounds of an intra picture launched before it is asked whether any
/// block is left.
const KEY_ROUNDS: u32 = 64;

/// What does not change from picture to picture.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) bit_depth: u32,
    pub(crate) planes: usize,
    pub(crate) ssx: u32,
    pub(crate) ssy: u32,
    /// The coarse search's reach, in samples.
    pub(crate) reach: [i32; 2],
    /// What a squared error counts in each plane.
    pub(crate) weight: [f32; 3],
}

/// A picture's samples: its planes one after the other, with nothing
/// between them or their rows.
pub(crate) enum Source<'a> {
    Here(&'a [u8]),
    /// In the device's memory ([`EncGpu::source`]).
    There(Buf),
}

/// One picture's work.
pub(crate) struct Job<'a> {
    pub(crate) source: Source<'a>,
    /// An inter picture's rounds of intra blocks ([`Decisions::rounds`]).
    pub(crate) rounds: u32,
    /// The references searched, those numbered before `BWDREF_FRAME`
    /// first; none for an intra picture.
    pub(crate) refs: Vec<Arc<DeviceFrame>>,
    /// How many are.
    pub(crate) past: u32,
    /// Compound prediction may be used.
    pub(crate) pairs: bool,
    pub(crate) qidx: u32,
    /// `DeltaQYDc`.
    pub(crate) y_dc: i32,
    pub(crate) filter: [u32; 3],
    pub(crate) cdef_damping: i32,
    /// Squared error a bit is worth.
    pub(crate) lambda: f64,
    /// Where the tiles start, in units, and the end.
    pub(crate) tile_cols: Vec<u32>,
    pub(crate) tile_rows: Vec<u32>,
    /// What the symbols cost, once it is worked out.
    pub(crate) costs: Option<Box<Costs>>,
    /// The reconstruction is wanted in host memory.
    pub(crate) keep: bool,
}

/// A picture whose work is queued.
pub(crate) struct Launched {
    pub(crate) frame: Arc<DeviceFrame>,
    /// The words, whole.
    out: Buf,
    /// The copies asked for, until they are taken.
    reads: Option<Reads>,
}

struct Reads {
    state: Read,
    /// As many words as it was thought there would be.
    words: Read,
    recon: Vec<Read>,
}

/// A block as the device decided it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Block {
    pub(crate) level: u8,
    pub(crate) kind: u8,
    pub(crate) skip: bool,
    /// The strengths of the 64x64 it is in, among the picture's.
    pub(crate) cdef: u8,
    pub(crate) tx_type: u8,
    pub(crate) refs: [u8; 2],
    pub(crate) mode: u8,
    pub(crate) angle: i8,
    pub(crate) uv_mode: u8,
    pub(crate) uv_angle: i8,
    pub(crate) cfl: [i8; 2],
    /// Rows, then columns, in eighths.
    pub(crate) mv: [[i16; 2]; 2],
    pub(crate) eob: [u16; 3],
    /// Where each plane's coefficients start in [`Decisions::words`].
    pub(crate) at: [u32; 3],
}

/// What the device decided about a picture.
#[derive(Debug, Default)]
pub(crate) struct Decisions {
    /// Units across.
    pub(crate) cols: usize,
    /// By unit, one more than the number of the block that starts there.
    first: Vec<u32>,
    blocks: Vec<Block>,
    /// The device's words, the blocks' levels among them.
    pub(crate) words: Vec<u16>,
    /// The CDEF strengths, as the header has them.
    pub(crate) cdef_y: Vec<[u8; 2]>,
    pub(crate) cdef_uv: Vec<[u8; 2]>,
    /// The rounds of intra blocks a picture like it should be given.
    pub(crate) rounds: u32,
}

impl Decisions {
    /// The block that starts at a unit.
    pub(crate) fn block(&self, ux: usize, uy: usize) -> Option<&Block> {
        let i = *self.first.get(uy * self.cols + ux)?;
        self.blocks.get((i as usize).checked_sub(1)?)
    }

    /// Reads the device's words, trusting none of them: an error is a
    /// device that does not work.
    fn parse(words: Vec<u16>, state: &State, s: &Grid, refs: usize) -> DeviceResult<Self> {
        let bad = |what: &str| DeviceError(format!("the device's decisions make no sense: {what}"));
        let sets = state.cdef_sets as usize;
        if ![1, 2, 4].contains(&sets)
            || state.cdef_y[..sets].iter().any(|&i| i >= CDEF_Y)
            || state.cdef_uv[..sets].iter().any(|&i| i >= CDEF_UV)
        {
            return Err(bad("the filter strengths"));
        }
        if state.waiting != 0 {
            return Err(bad("blocks were not reconstructed"));
        }
        let mut d = Decisions {
            cols: s.gw as usize,
            first: vec![0; (s.gw * s.gh) as usize],
            blocks: Vec::new(),
            words: Vec::new(),
            cdef_y: state.cdef_y[..sets]
                .iter()
                .map(|&i| cdef_y_strength(i))
                .collect(),
            cdef_uv: state.cdef_uv[..sets]
                .iter()
                .map(|&i| cdef_uv_strength(i))
                .collect(),
            rounds: (state.rounds.saturating_add(1 + state.rounds / 4)).min(INTER_ROUNDS),
        };
        let mut covered = 0;
        let mut i = 0;
        while i < words.len() {
            let r: &[u16; RECORD as usize] = words
                .get(i..i + RECORD as usize)
                .and_then(|r| r.try_into().ok())
                .ok_or_else(|| bad("a block's end"))?;
            i += RECORD as usize;
            let unit = r[0] as usize | (r[1] as usize) << 16;
            let level = (r[2] & 3) as u8;
            let (ux, uy) = (unit as u32 % s.gw, unit as u32 / s.gw);
            let n = 1 << level;
            let b = Block {
                level,
                kind: (r[2] >> 2 & 3) as u8,
                skip: r[2] >> 4 & 1 != 0,
                cdef: (r[2] >> 5 & 3) as u8,
                tx_type: (r[2] >> 8 & 15) as u8,
                refs: r[3].to_le_bytes(),
                mode: r[4] as u8,
                angle: (r[4] >> 8) as i8 - 3,
                uv_mode: r[5] as u8,
                uv_angle: (r[5] >> 8) as i8 - 3,
                cfl: r[6].to_le_bytes().map(|v| v as i8),
                mv: [[r[8] as i16, r[7] as i16], [r[10] as i16, r[9] as i16]],
                eob: [r[11], r[12], r[13]],
                at: [0; 3],
            };
            if ux >= s.uw || uy >= s.uh || (ux | uy) & (n - 1) != 0 || d.first[unit] != 0 {
                return Err(bad("a block's place"));
            }
            let sound = match b.kind {
                KIND_INTRA => {
                    b.mode < 13
                        && b.uv_mode <= UV_CFL
                        && level < 3
                        && b.angle.abs() <= 3
                        && b.uv_angle.abs() <= 3
                        && b.tx_type < 4
                        && b.cfl.iter().all(|a| a.abs() <= 16)
                        && (b.uv_mode != UV_CFL || b.cfl != [0; 2])
                }
                KIND_SINGLE | KIND_COMPOUND => {
                    (b.refs[0] as usize) < refs
                        && (b.refs[1] as usize) < refs
                        && b.mv
                            .iter()
                            .flatten()
                            .all(|v| v & 1 == 0 && v.abs() < 1 << 14)
                }
                _ => false,
            };
            if !sound || b.cdef as usize >= sets || b.skip != (b.eob == [0; 3]) {
                return Err(bad("a block's modes"));
            }
            let mut b = b;
            for plane in 0..3 {
                let eob = b.eob[plane] as usize;
                let (sx, sy) = if plane == 0 { (0, 0) } else { (s.ssx, s.ssy) };
                let size = ((8 * n) >> sx).min(32) * ((8 * n) >> sy).min(32);
                if eob > size as usize || (eob > 0 && plane >= s.planes) {
                    return Err(bad("a block's size"));
                }
                b.at[plane] = i as u32;
                let mask = words
                    .get(i..i + eob.div_ceil(16))
                    .ok_or_else(|| bad("a block's end"))?;
                if eob > 0 && mask[(eob - 1) / 16] >> ((eob - 1) & 15) != 1 {
                    return Err(bad("an end of block"));
                }
                i += mask.len() + mask.iter().map(|m| m.count_ones() as usize).sum::<usize>();
            }
            // (The part of a block outside the picture is not its.)
            covered += (s.uw - ux).min(n) * (s.uh - uy).min(n);
            d.blocks.push(b);
            d.first[unit] = d.blocks.len() as u32;
        }
        if i != words.len() || covered != s.uw * s.uh {
            return Err(bad("the picture is not covered"));
        }
        d.words = words;
        Ok(d)
    }

    /// The levels of a plane of a block, into `out` in the places of
    /// `scan`; `out` is zeros up to the end of block.
    pub(crate) fn levels(&self, b: &Block, plane: usize, scan: &[u16], out: &mut [i32; 1024]) {
        let eob = b.eob[plane] as usize;
        let mask = b.at[plane] as usize;
        let mut at = mask + eob.div_ceil(16);
        for c in 0..eob {
            let mut v = 0;
            if self.words[mask + c / 16] >> (c & 15) & 1 != 0 {
                v = i32::from(self.words[at] as i16);
                at += 1;
            }
            out[scan[c] as usize & 1023] = v;
        }
    }
}

/// The units of a picture.
#[derive(Clone, Copy, Debug)]
struct Grid {
    uw: u32,
    uh: u32,
    gw: u32,
    gh: u32,
    planes: usize,
    ssx: u32,
    ssy: u32,
}

/// The driver's memory on the device, one block of it, and the parameters
/// that point into it.
pub(crate) struct EncGpu {
    shape: Shape,
    grid: Grid,
    /// The parameters of every picture, but for what is the picture's own.
    base: Option<Box<Base>>,
    memory: Buf,
    params: Buf,
    costs: Buf,
    tiles: Buf,
    /// The lists whose order is that in which items happened to run, apart
    /// from what is the same on every device.
    lists: Buf,
    raw: Buf,
    state: Buf,
    /// Buffers for words, between pictures.
    outs: Vec<Buf>,
    /// The words read at once: a little more than the largest of the last
    /// pictures.
    guess: usize,
    /// The planes' strides and rows, the decoder's.
    layout: [(usize, usize); 3],
}

/// Parameters kept by the driver.
struct Base(EncPicture);

// SAFETY: the addresses are the device's, and only its kernels follow them.
unsafe impl Send for Base {}
// SAFETY: as above.
unsafe impl Sync for Base {}

/// Hands out a block of memory.
struct Carve {
    base: u64,
    used: usize,
}

impl Carve {
    fn take<T>(&mut self, n: usize) -> *mut T {
        let at = self.used;
        self.used += (n * size_of::<T>()).next_multiple_of(256);
        (self.base as usize + at) as *mut T
    }
}

impl EncGpu {
    pub(crate) fn new(shape: Shape) -> Self {
        let (uw, uh) = (shape.width.div_ceil(8), shape.height.div_ceil(8));
        let (aw, ah) = ((uw * 8 + 127) & !127, (uh * 8 + 127) & !127);
        let grid = Grid {
            uw,
            uh,
            gw: uw.next_multiple_of(8),
            gh: uh.next_multiple_of(8),
            planes: shape.planes,
            ssx: shape.ssx,
            ssy: shape.ssy,
        };
        let of = |sx: u32, sy: u32| (((aw >> sx) + 32) as usize, ((ah >> sy) + 32) as usize);
        EncGpu {
            shape,
            grid,
            base: None,
            memory: Buf::default(),
            params: Buf::default(),
            costs: Buf::default(),
            tiles: Buf::default(),
            lists: Buf::default(),
            raw: Buf::default(),
            state: Buf::default(),
            outs: Vec::new(),
            guess: 1 << 14,
            layout: [of(0, 0), of(shape.ssx, shape.ssy), of(shape.ssx, shape.ssy)],
        }
    }

    fn planes(&self) -> std::ops::Range<usize> {
        0..self.shape.planes
    }

    /// The largest number of words a picture takes: no block has more than
    /// a level for each sample, and the records and maps of 8x8 blocks.
    fn most_words(&self) -> usize {
        let g = &self.grid;
        let samples = 64
            + if g.planes > 1 {
                128 >> (g.ssx + g.ssy)
            } else {
                0
            };
        (g.gw * g.gh) as usize * (RECORD as usize + samples + samples.div_ceil(16) + 2)
    }

    /// The buffers, and the parameters as far as they do not change.
    fn set_up(&mut self, g: &mut Gpu) -> DeviceResult<()> {
        // First with no memory, for how much it is.
        let mut c = Carve { base: 0, used: 0 };
        self.lay_out(&mut c, std::ptr::null());
        self.memory = g.alloc(c.used)?;
        self.params = g.alloc(size_of::<EncPicture>())?;
        self.costs = g.alloc(size_of::<Costs>())?;
        self.tiles = g.alloc(4 * (self.grid.gw + self.grid.gh) as usize)?;
        self.lists = g.alloc(4 * (2 + LEVELS as usize) * (self.grid.gw * self.grid.gh) as usize)?;
        self.state = g.alloc(size_of::<State>())?;
        self.raw = g.alloc(self.raw_len())?;
        let fixed = g.alloc(size_of::<Fixed>())?;
        let tables = tables(self.shape.ssx, self.shape.ssy);
        // SAFETY: a `Fixed` has no padding.
        g.upload(fixed, unsafe { bytes_of(std::slice::from_ref(&tables)) })?;
        let mut c = Carve {
            base: self.memory.ptr,
            used: 0,
        };
        let base = self.lay_out(&mut c, fixed.ptr as usize as *const Fixed);
        self.base = Some(Box::new(Base(base)));
        Ok(())
    }

    /// A plane's size in samples.
    fn size(&self, p: usize) -> (u32, u32) {
        let (sx, sy) = if p == 0 {
            (0, 0)
        } else {
            (self.shape.ssx, self.shape.ssy)
        };
        (
            (self.shape.width + sx) >> sx,
            (self.shape.height + sy) >> sy,
        )
    }

    fn lay_out(&self, c: &mut Carve, fixed: *const Fixed) -> EncPicture {
        let s = &self.shape;
        let g = &self.grid;
        let units = (g.gw * g.gh) as usize;
        let levels = units * LEVELS as usize;
        let refs = levels * REFS as usize;
        let np = s.planes;
        let blocks64 = units / 64;
        let sub = |p: usize| if p == 0 { (0, 0) } else { (s.ssx, s.ssy) };
        let each = |f: &dyn Fn(usize) -> u32| -> [u32; 3] {
            std::array::from_fn(|p| if p < np { f(p) } else { 0 })
        };
        let stride = each(&|p| (g.gw * 8) >> sub(p).0);
        let size = each(&|p| stride[p] * ((g.gh * 8) >> sub(p).1));
        let small = [(g.gw * 4, g.gh * 4), (g.gw * 2, g.gh * 2)];
        let null = std::ptr::null_mut();
        let nothing = Reference {
            planes: [std::ptr::null(); 3],
            stride: [0; 3],
            last_x: [0; 3],
            last_y: [0; 3],
            step_x: 1024,
            step_y: 1024,
            pad: 0,
        };
        let source: [*mut u16; 3] = std::array::from_fn(|p| {
            if p < np {
                c.take(self.layout[p].0 * self.layout[p].1)
            } else {
                null
            }
        });
        let pic = Picture {
            cur: std::array::from_fn(|p| {
                if p < np {
                    c.take(self.layout[p].0 * self.layout[p].1)
                } else {
                    null
                }
            }),
            cdef: [null; 3],
            up_cur: [null; 3],
            up_cdef: [null; 3],
            lr: [null; 3],
            refs: [nothing; 8],
            inters: std::ptr::null(),
            inter_items: std::ptr::null(),
            warps: std::ptr::null(),
            overlaps: std::ptr::null(),
            wedges: std::ptr::null(),
            masks: std::ptr::null_mut(),
            intras: std::ptr::null(),
            intra_items: std::ptr::null(),
            data: std::ptr::null(),
            txs: std::ptr::null(),
            row_items: std::ptr::null(),
            column_items: std::ptr::null(),
            coefs: std::ptr::null(),
            residual: std::ptr::null_mut(),
            adds: std::ptr::null(),
            add_items: std::ptr::null(),
            edges: std::ptr::null(),
            cdef_idx: std::ptr::null(),
            restores: std::ptr::null(),
            restore_items: std::ptr::null(),
            stride: each(&|p| self.layout[p].0 as u32),
            up_stride: each(&|p| self.layout[p].0 as u32),
            mi_w: each(&|p| (g.uw * 8) >> sub(p).0),
            mi_h: each(&|p| (g.uh * 8) >> sub(p).1),
            up_w: each(&|p| self.size(p).0),
            up_h: each(&|p| self.size(p).1),
            up_step: [0; 3],
            up_start: [0; 3],
            bit_depth: s.bit_depth,
            ssx: s.ssx,
            ssy: s.ssy,
            num_planes: np as u32,
            sharpness: 0,
            cdef_damping: 3,
            cdef_cols: g.uw,
            upscale_cur: 0,
            cdef_strengths: [[0; 8]; 4],
        };
        // A block of 64x64 has one transform a plane only where chroma is
        // halved both ways.
        let top = if np > 1 && s.ssx + s.ssy < 2 { 2 } else { 3 };
        let by_level = |c: &mut Carve, p: usize| {
            if p < np {
                size[p] as usize * LEVELS as usize
            } else {
                0
            }
            .max(c.used.min(1))
        };
        EncPicture {
            est: Picture { cur: source, ..pic },
            pic,
            raw: [std::ptr::null(); 3],
            src_small: small.map(|(w, h)| c.take((w * h) as usize)),
            cur_small: [null; 2],
            ref_small: [[std::ptr::null(); 2]; REFS as usize],
            cur_half: [null; 3],
            ref_half: [[std::ptr::null(); 3]; REFS as usize],
            pred: std::array::from_fn(|p| {
                let n = by_level(c, p);
                c.take(n)
            }),
            coef: std::array::from_fn(|p| {
                let n = by_level(c, p);
                c.take(n)
            }),
            lev: std::array::from_fn(|p| {
                let n = by_level(c, p);
                c.take(n)
            }),
            coarse: c.take(units / 16 * REFS as usize),
            fine: c.take(units / 4 * REFS as usize),
            mvs: [c.take(refs), c.take(refs)],
            tries: c.take(refs * TRIES as usize),
            best: c.take(refs),
            sides: c.take(SIDES as usize * levels),
            pair: c.take(levels),
            modes: c.take(units * 3 * MODES as usize),
            cands: c.take(levels),
            intra: c.take(levels),
            inter: c.take(levels),
            txs: c.take(3 * levels),
            cost: c.take(levels),
            split: c.take(levels),
            map: c.take(units),
            blocks: c.take(units),
            done: c.take(units),
            list: self.lists.ptr as usize as *mut u32,
            waves: c.take(2 * (units + 2 * KEY_ROUNDS as usize)),
            todo: (self.lists.ptr as usize as *mut u32).wrapping_add(units),
            cdef_err: c.take(units * (CDEF_Y + CDEF_UV) as usize),
            cdef_sum: c.take(blocks64 * (CDEF_Y + CDEF_UV) as usize),
            cdef_total: c.take((CDEF_Y * CDEF_UV) as usize),
            tiles: self.tiles.ptr as usize as *const u16,
            out: std::ptr::null_mut(),
            state: self.state.ptr as usize as *mut State,
            fixed,
            costs: self.costs.ptr as usize as *const Costs,
            raw_stride: [0; 3],
            raw_bytes: if s.bit_depth > 8 { 2 } else { 1 },
            w: each(&|p| self.size(p).0),
            h: each(&|p| self.size(p).1),
            small_stride: small.map(|s| s.0),
            stride,
            size,
            uw: g.uw,
            uh: g.uh,
            gw: g.gw,
            gh: g.gh,
            refs: 0,
            past: 0,
            pairs: 0,
            top,
            top_intra: 2,
            reach: s.reach.map(|r| r / 4),
            filter: [0; 3],
            dc_q: 0,
            dc_q_uv: 0,
            ac_q: 0,
            lambda: 0.0,
            lambda_satd: 0.0,
            slack: SLACK,
            intra_look: INTRA_LOOK,
            unused: 0,
            weight: s.weight,
        }
    }

    /// Memory for a picture's samples ([`Source::There`]), which the caller
    /// gives back once it is launched.
    pub(crate) fn source(&self, g: &mut Gpu) -> DeviceResult<Buf> {
        g.guarded(|g| g.alloc(self.raw_len()))
    }

    pub(crate) fn fill_source(&self, g: &mut Gpu, to: Buf, data: &[u8]) -> DeviceResult<()> {
        g.guarded(|g| self.upload_source(g, to, data))
    }

    fn upload_source(&self, g: &mut Gpu, to: Buf, data: &[u8]) -> DeviceResult<()> {
        let all = data.get(..self.raw_len());
        g.upload_at(to, 0, all.ok_or(DeviceError("samples missing".into()))?)
    }

    fn raw_len(&self) -> usize {
        let bytes = if self.shape.bit_depth > 8 { 2 } else { 1 };
        let plane = |p| self.size(p).0 as usize * self.size(p).1 as usize * bytes;
        self.planes().map(plane).sum()
    }

    /// Queues a picture's work.
    pub(crate) fn launch(&mut self, g: &mut Gpu, job: &Job) -> DeviceResult<Launched> {
        g.guarded(|g| self.queue(g, job))
    }

    fn queue(&mut self, g: &mut Gpu, job: &Job) -> DeviceResult<Launched> {
        if self.base.is_none() {
            self.set_up(g)?;
        }
        let mut e = self.base.as_ref().expect("set up above").0;
        let grid = self.grid;
        let units = grid.gw * grid.gh;
        // The source.
        let raw = match &job.source {
            Source::There(buf) => *buf,
            Source::Here(data) => {
                self.upload_source(g, self.raw, data)?;
                self.raw
            }
        };
        let mut at = 0;
        for p in self.planes() {
            let (w, h) = self.size(p);
            e.raw[p] = (raw.ptr as usize + at) as *const u8;
            e.raw_stride[p] = w * e.raw_bytes;
            at += (w * e.raw_bytes * h) as usize;
        }
        let costs = job.costs.as_ref().expect("worked out before");
        // The tiles.
        let mut tiles = Vec::with_capacity(2 * (grid.gw + grid.gh) as usize);
        for (starts, n) in [(&job.tile_cols, grid.gw), (&job.tile_rows, grid.gh)] {
            for u in 0..n {
                let i = starts[1..].iter().position(|&end| u < end);
                let i = i.unwrap_or(starts.len() - 2);
                tiles.extend([starts[i] as u16, starts[i + 1] as u16]);
            }
        }
        // SAFETY: integers; and `Costs` has no padding.
        unsafe {
            g.upload(self.tiles, bytes_of(&tiles))?;
            g.upload(self.costs, bytes_of(std::slice::from_ref(&**costs)))?;
        }

        // The picture kept, and its small ones.
        let mut planes = Vec::new();
        for p in self.planes() {
            planes.push(g.plane(self.layout[p].0, self.layout[p].1)?);
        }
        let mut small = Vec::new();
        for i in 0..2 {
            let (w, h) = ((grid.gw * 4) >> i, (grid.gh * 4) >> i);
            small.push(g.plane(w as usize, h as usize)?);
        }
        for (p, plane) in planes.iter().enumerate() {
            e.pic.cdef[p] = plane.at();
        }
        for _ in 0..3 {
            small.push(g.plane((grid.gw * 8) as usize, (grid.gh * 8) as usize)?);
        }
        e.cur_small = [small[0].at(), small[1].at()];
        e.cur_half = std::array::from_fn(|i| small[2 + i].at());
        for (i, r) in job.refs.iter().enumerate().take(REFS as usize) {
            let to = &mut e.pic.refs[i];
            for (p, plane) in r.planes().iter().enumerate() {
                let (w, h) = self.size(p);
                to.planes[p] = plane.at();
                to.stride[p] = plane.stride as u32;
                to.last_x[p] = w as i32 - 1;
                to.last_y[p] = h as i32 - 1;
            }
            e.ref_small[i] = std::array::from_fn(|s| r.small()[s].at().cast_const());
            e.ref_half[i] = std::array::from_fn(|s| r.small()[2 + s].at().cast_const());
        }
        let refs = job.refs.len().min(REFS as usize) as u32;
        let bdi = ((self.shape.bit_depth - 8) >> 1) as usize;
        let q = job.qidx as i32;
        e.refs = refs;
        if refs == 0 {
            e.top = e.top_intra;
        }
        e.past = job.past.min(refs);
        e.pairs = u32::from(job.pairs && refs > 1);
        e.filter = job.filter;
        e.pic.cdef_damping = job.cdef_damping;
        e.dc_q = DC_QLOOKUP[bdi][(q + job.y_dc).clamp(0, 255) as usize] as u32;
        e.dc_q_uv = DC_QLOOKUP[bdi][q as usize] as u32;
        e.ac_q = AC_QLOOKUP[bdi][q as usize] as u32;
        e.lambda = job.lambda as f32;
        e.lambda_satd = SATD_LAMBDA * e.ac_q as f32;
        let most = self.most_words();
        let out = match self.outs.pop() {
            Some(b) => b,
            None => g.alloc(most * 2)?,
        };
        e.out = out.ptr as usize as *mut u16;
        // SAFETY: an `EncPicture` has no padding (a test holds it to that).
        g.upload(self.params, unsafe { bytes_of(std::slice::from_ref(&e)) })?;
        g.fill(self.state, size_of::<State>(), 0)?;

        self.launches(g, &e, units, job.rounds)?;

        let state = g.read(self.state, size_of::<State>())?;
        let words = g.read(out, (self.guess * 2).min(most * 2))?;
        let mut recon = Vec::new();
        if job.keep {
            for p in &planes {
                recon.push(g.read(p.buf(), p.stride * p.rows * 2)?);
            }
        }
        g.stats.frames += 1;
        Ok(Launched {
            frame: Arc::new(g.frame_of(planes, small)),
            out,
            reads: Some(Reads {
                state,
                words,
                recon,
            }),
        })
    }

    fn launches(&self, g: &mut Gpu, e: &EncPicture, units: u32, rounds: u32) -> DeviceResult<()> {
        let np = e.pic.num_planes;
        let p = self.params;
        let levels = units * LEVELS;
        let inter = e.refs > 0;
        g.launch(&host::av1_enc_source, p, 0, np * units)?;
        g.launch(&host::av1_enc_small, p, 0, units)?;
        if inter {
            g.launch(&host::av1_enc_coarse, p, 0, e.refs * units / 16)?;
            g.launch(&host::av1_enc_fine, p, 0, e.refs * units / 4)?;
            let n = e.refs * levels;
            for stage in 0..SEARCH_STAGES {
                if stage <= WHOLE {
                    g.launch(&host::av1_enc_try_whole, p, stage * n, n)?;
                    g.launch(&host::av1_enc_pick, p, stage * n, n)?;
                    if stage == WHOLE {
                        g.launch(&host::av1_enc_sides, p, 0, levels)?;
                    }
                } else {
                    let n2 = n.min(SIDES * levels);
                    g.launch(&host::av1_enc_try, p, stage * n, n2)?;
                    g.launch(&host::av1_enc_pick, p, stage * n, n2)?;
                }
            }
            if e.pairs != 0 {
                g.launch(&host::av1_enc_pair, p, 0, levels)?;
            }
        }
        let per = units * (e.top_intra + 1);
        for phase in 0..if np > 1 { MODE_PHASES } else { 2 } {
            g.launch(&host::av1_enc_modes, p, phase * per * MODES, per * MODES)?;
            g.launch(&host::av1_enc_mode_pick, p, phase * per, per)?;
        }
        let top = e.top + 1;
        g.launch(&host::av1_enc_choose, p, 0, units * top)?;
        g.launch(&host::av1_enc_prune, p, 0, units / 64)?;
        self.trial(g, false, np, e)?;
        for level in 0..LEVELS {
            g.launch(&host::av1_enc_partition, p, level * units, units)?;
        }
        g.launch(&host::av1_enc_map, p, 0, units)?;
        if inter {
            self.reconstruct_inter(g, 0, np, units)?;
        }
        let rounds = if inter { rounds } else { KEY_ROUNDS };
        let all = np * units;
        let mut round = 0;
        loop {
            for r in round..round + rounds {
                g.launch(&host::av1_enc_ready, p, r * units, units)?;
                self.wave(g, r, np * units)?;
            }
            round += rounds;
            if inter {
                break;
            }
            // An intra picture is all chains of blocks, and how long they
            // are is known only as they are done: asked here, the only
            // place that waits for the picture being queued.
            let mut left = [0u8; size_of::<State>()];
            g.download(self.state, &mut left)?;
            let state = state_of(&left);
            if state.waiting == 0 {
                break;
            }
            if round > units || u64::from(round + 2 * KEY_ROUNDS) * u64::from(all) >= 1 << 32 {
                return Err(DeviceError("intra blocks that wait for ever".into()));
            }
        }
        if np > 1 {
            // (The last wave's chroma.)
            self.wave(g, round, all)?;
        }
        if inter {
            g.launch(&host::av1_enc_convert, p, 0, units)?;
            self.trial(g, true, np, e)?;
            self.reconstruct_inter(g, 1, np, units)?;
        }
        g.launch(&host::av1_enc_finish, p, 0, units)?;
        if e.filter[0] != 0 {
            g.launch(&host::av1_enc_deblock, p, 0, units)?;
            g.launch(&host::av1_enc_deblock, p, units, units)?;
        }
        let blocks64 = units / 64;
        let strengths = CDEF_Y + CDEF_UV;
        g.launch(&host::av1_enc_cdef_try, p, 0, CDEF_GROUPS * units / 2)?;
        g.launch(&host::av1_enc_cdef_sum, p, 0, strengths * blocks64)?;
        let pairs = CDEF_Y * CDEF_UV;
        for set in 0..CDEF_SETS as u32 {
            g.launch(&host::av1_enc_cdef_cost, p, set * pairs, pairs)?;
            g.launch(&host::av1_enc_cdef_pick, p, set, 1)?;
        }
        g.launch(&host::av1_enc_cdef, p, 0, units)?;
        g.launch(&host::av1_enc_small, p, units, units)?;
        g.launch(&host::av1_enc_halves, p, 0, 2 * units)?;
        g.launch(&host::av1_enc_halves, p, 2 * units, units)?;
        g.launch(&host::av1_enc_pack, p, 0, units)
    }

    /// The luma of the intra blocks of round `r`, and the chroma of those
    /// of the one before.
    fn wave(&self, g: &mut Gpu, r: u32, all: u32) -> DeviceResult<()> {
        for kernel in [
            &host::av1_enc_wave_columns,
            &host::av1_enc_wave_rows,
            &host::av1_enc_wave_levels,
            &host::av1_enc_wave_inverse_rows,
            &host::av1_enc_wave_inverse_columns,
        ] {
            g.launch(kernel, self.params, r * all, all)?;
        }
        Ok(())
    }

    /// The predictions of the blocks still in the running, or of those done
    /// `again`, their transforms and their levels.
    fn trial(&self, g: &mut Gpu, again: bool, np: u32, e: &EncPicture) -> DeviceResult<()> {
        let (all, n) = (e.tried(false), e.tried(again));
        let from = if again { all } else { 0 };
        g.launch(&host::av1_enc_predict, self.params, from, n)?;
        let from = if again { 3 * all } else { 0 };
        for kernel in [
            &host::av1_enc_columns,
            &host::av1_enc_rows,
            &host::av1_enc_quantise,
        ] {
            g.launch(kernel, self.params, from, np * n)?;
        }
        Ok(())
    }

    /// The inter blocks (those done `again`) into the picture.
    fn reconstruct_inter(&self, g: &mut Gpu, again: u32, np: u32, units: u32) -> DeviceResult<()> {
        for kernel in [
            &host::av1_enc_copy,
            &host::av1_enc_inverse_rows,
            &host::av1_enc_inverse_columns,
        ] {
            g.launch(kernel, self.params, again * 3 * units, np * units)?;
        }
        Ok(())
    }

    /// Waits for what a picture was decided to be; and its samples, a
    /// buffer for each plane, where they were asked for.
    pub(crate) fn take(
        &mut self,
        g: &mut Gpu,
        l: &mut Launched,
        refs: usize,
    ) -> DeviceResult<(Decisions, Vec<Vec<u16>>)> {
        let r = l.reads.take().expect("a picture is taken once");
        g.guarded(|g| {
            let mut bytes = [0u8; size_of::<State>()];
            g.take(r.state, &mut bytes)?;
            let state = state_of(&bytes);
            let have = r.words.len / 2;
            let count = state.words as usize;
            if count > self.most_words() {
                return Err(DeviceError("more words than there can be".into()));
            }
            let mut words = vec![0u16; have.max(count)];
            g.take(r.words, bytes_mut(&mut words[..have]))?;
            if count > have {
                g.download_at(l.out, have * 2, bytes_mut(&mut words[have..count]))?;
            }
            words.truncate(count);
            self.outs.push(l.out);
            // A guess that shrinks slowly.
            self.guess = (count + count / 4).max(self.guess - self.guess / 16);
            let mut planes = Vec::new();
            for read in r.recon {
                let mut v = vec![0u16; read.len / 2];
                g.take(read, bytes_mut(&mut v))?;
                planes.push(v);
            }
            let d = Decisions::parse(words, &state, &self.grid, refs)?;
            Ok((d, planes))
        })
    }
}

/// [`EncPicture::slack`]. (A large transform does better than differences
/// transformed 8x8 say.)
const SLACK: [f32; LEVELS as usize] = [1.05, 3.0, 3.0, 3.0];

/// [`EncPicture::intra_look`]: an intra block is estimated from the source
/// around it, which is better than what there will be. (By measurement: 2.5 %
/// fewer bits than with 1, and the same within 1 % from 1.5 to 2.)
const INTRA_LOOK: f32 = 1.7;

/// What a bit is worth in the sums of absolute transformed differences,
/// by the quantiser's step (`AC_QLOOKUP`): by measurement (0.1 to 0.2 are
/// within 0.2 % of each other's rate, 0.5 is 4 % worse).
const SATD_LAMBDA: f32 = 0.15;

fn bytes_mut(v: &mut [u16]) -> &mut [u8] {
    // SAFETY: a `u16` is any two bytes.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() * 2) }
}

fn state_of(bytes: &[u8; size_of::<State>()]) -> State {
    // SAFETY: a `State` is words that may have any value.
    unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast()) }
}

/// The transform size of a block of `level` in luma or chroma.
fn tx_size(chroma: bool, level: u32, ssx: u32, ssy: u32) -> usize {
    let (sx, sy) = if chroma { (ssx, ssy) } else { (0, 0) };
    // (Blocks of 64 with chroma of 64 are not used.)
    let (w, h) = ((8usize << level) >> sx, (8usize << level) >> sy);
    (0..TX_SIZES_ALL)
        .find(|&t| TX_WIDTH[t] == w && TX_HEIGHT[t] == h)
        .unwrap_or(TX_64X64)
}

/// [`Fixed`], for a chroma format.
fn tables(ssx: u32, ssy: u32) -> Fixed {
    let mut scan: Vec<u16> = Vec::new();
    let mut at = std::collections::BTreeMap::new();
    let tx = [false, true].map(|chroma| {
        std::array::from_fn(|level| {
            let t = tx_size(chroma, level as u32, ssx, ssy);
            let s = crate::decoder::residual::scan_for(t, DCT_DCT);
            let start = *at.entry(ADJUSTED_TX_SIZE[t]).or_insert_with(|| {
                scan.extend_from_slice(s);
                scan.len() - s.len()
            });
            let mut ctx = [0u8; 28];
            for (i, c) in ctx.iter_mut().enumerate().take(25) {
                *c = COEFF_BASE_CTX_OFFSET[t][i / 5][i % 5] as u8;
            }
            let (w, h) = (TX_WIDTH[t], TX_HEIGHT[t]);
            TxInfo {
                log2w: w.trailing_zeros(),
                log2h: h.trailing_zeros(),
                row_shift: TRANSFORM_ROW_SHIFT[t] as u32,
                q_shift: u32::from(w * h > 256) + u32::from(w * h > 1024),
                scan: start as u32,
                gain: (1.0 / fwd::gain(t)) as f32,
                energy: rdoq::energy(t, DCT_DCT) as f32,
                ctx,
            }
        })
    });
    let mut f = Fixed {
        tx,
        weights: [0.0; WEIGHTS],
        scan: [0; SCANS],
        rank: [0; SCANS],
    };
    f.scan[..scan.len()].copy_from_slice(&scan);
    for t in f.tx.as_flattened() {
        for c in 0..1usize << (t.log2w.min(5) + t.log2h.min(5)) {
            let at = t.scan as usize;
            f.rank[at + f.scan[at + c] as usize] = c as u16;
        }
    }
    fwd::weights(&mut f.weights);
    f
}

/// What the symbols of a picture cost, by the CDFs `c`: contexts the
/// kernels do not know are taken at their most usual.
pub(crate) fn costs(c: &CdfContext, key: bool, ssx: u32, ssy: u32, refs: &[i32]) -> Box<Costs> {
    let bits = |cdf: &[u16], v: usize| Coder::cost(cdf, v) as f32 / 256.0;
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let coef = [false, true].map(|chroma| {
        std::array::from_fn(|level| {
            let t = tx_size(chroma, level as u32, ssx, ssy);
            let ctx = (TX_SIZE_SQR[t] + TX_SIZE_SQR_UP[t] + 1) >> 1;
            let p = usize::from(chroma);
            let u = |cdf: &[u16], v: usize| Coder::cost(cdf, v).min(65535) as u16;
            let multi = TX_WIDTH_LOG2[t].min(5) + TX_HEIGHT_LOG2[t].min(5) - 4;
            let eob: &[u16] = match multi {
                0 => &c.eob_pt_16[p][0],
                1 => &c.eob_pt_32[p][0],
                2 => &c.eob_pt_64[p][0],
                3 => &c.eob_pt_128[p][0],
                4 => &c.eob_pt_256[p][0],
                5 => &c.eob_pt_512[p],
                _ => &c.eob_pt_1024[p],
            };
            // (A chroma block's: its neighbours' coefficients unknown.)
            let skip = &c.txb_skip[ctx];
            CoefCosts {
                base: std::array::from_fn(|i| {
                    std::array::from_fn(|v| {
                        // (A level's sign with it, but for DC's, about the
                        // same.)
                        u(&c.coeff_base[ctx][p][i], v)
                    })
                }),
                br: std::array::from_fn(|i| {
                    std::array::from_fn(|v| u(&c.coeff_br[ctx.min(TX_32X32)][p][i], v))
                }),
                base_eob: std::array::from_fn(|i| {
                    std::array::from_fn(|v| {
                        if v < 3 {
                            u(&c.coeff_base_eob[ctx][p][i], v)
                        } else {
                            0
                        }
                    })
                }),
                eob_pt: std::array::from_fn(|v| if v < 5 + multi { u(eob, v) } else { 65535 }),
                eob_extra: std::array::from_fn(|i| {
                    std::array::from_fn(|v| match c.eob_extra[ctx][p].get(i) {
                        Some(cdf) => u(cdf, v),
                        None => 256,
                    })
                }),
                skip: std::array::from_fn(|v| {
                    if chroma {
                        (u(&skip[7], v) / 2) + (u(&skip[8], v) / 2)
                    } else {
                        u(&skip[0], v)
                    }
                }),
                pad: [0; 2],
            }
        })
    });
    let partition = |level: usize, v: usize| {
        let cdf = |ctx: usize| -> &[u16] {
            match level {
                0 => &c.partition_w8[ctx],
                1 => &c.partition_w16[ctx],
                2 => &c.partition_w32[ctx],
                _ => &c.partition_w64[ctx],
            }
        };
        mean(&[0, 1, 2, 3].map(|ctx| bits(cdf(ctx), v)))
    };
    let s =
        |i: usize, v: bool| mean(&[0, 1, 2].map(|ctx| bits(&c.single_ref[ctx][i], usize::from(v))));
    Box::new(Costs {
        coef,
        y_mode: std::array::from_fn(|m| {
            if key {
                mean(&[
                    bits(&DEFAULT_INTRA_FRAME_Y_MODE_CDF[0][0], m),
                    bits(&DEFAULT_INTRA_FRAME_Y_MODE_CDF[1][1], m),
                    bits(&DEFAULT_INTRA_FRAME_Y_MODE_CDF[2][2], m),
                ])
            } else {
                bits(&c.y_mode[1], m)
            }
        }),
        uv_mode: std::array::from_fn(|y| {
            std::array::from_fn(|m| bits(&c.uv_mode_cfl_allowed[y], m))
        }),
        angle: std::array::from_fn(|d| {
            mean(&std::array::from_fn::<f32, 8, _>(|m| {
                bits(&c.angle_delta[m], d)
            }))
        }),
        whole: std::array::from_fn(|l| partition(l, PARTITION_NONE)),
        split: std::array::from_fn(|l| partition(l, PARTITION_SPLIT)),
        reference: std::array::from_fn(|k| match refs.get(k) {
            None => 0.0,
            Some(&LAST_FRAME) => s(0, false) + s(2, false) + s(3, false),
            Some(&LAST2_FRAME) => s(0, false) + s(2, false) + s(3, true),
            Some(&LAST3_FRAME) => s(0, false) + s(2, true) + s(4, false),
            Some(&GOLDEN_FRAME) => s(0, false) + s(2, true) + s(4, true),
            Some(&BWDREF_FRAME) => s(0, true) + s(1, false) + s(5, false),
            Some(&ALTREF2_FRAME) => s(0, true) + s(1, false) + s(5, true),
            Some(_) => s(0, true) + s(1, true),
        }),
        inter: [0, 1].map(|v| {
            if key {
                0.0
            } else {
                mean(&[0, 1, 2, 3].map(|ctx| bits(&c.is_inter[ctx], v)))
            }
        }),
        compound: [0, 1].map(|v| mean(&[0, 1, 2, 3, 4].map(|ctx| bits(&c.comp_mode[ctx], v)))),
        skip: [0, 1].map(|v| mean(&[0, 1, 2].map(|ctx| bits(&c.skip[ctx], v)))),
        vector: [1.5, 3.0],
    })
}
