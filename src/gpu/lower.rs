//! Lowering: a tile's prediction and reconstruction written down as the
//! kernels' commands, by the walk that decodes its syntax.
//!
//! The tile walker calls in here where it would touch samples (`predict_*`
//! in `predict.rs`, `reconstruct_decode` in `residual.rs`), with the block
//! it is at. Every decision that needs mode info is made here, and each
//! command is given a *level*: the round of launches it runs in. A command
//! that reads samples of the picture itself (an intra edge, the luma of
//! chroma from luma, the source of an intra block copy) goes one level
//! after the last of the 4x4 units it reads; one that reads none of them
//! (inter prediction, palettes) goes in level 0. So the commands of a
//! level depend on nothing of their own level, and a picture of inter
//! blocks is one level however many blocks it has.

use super::kernels::{
    Add, HAVE_ABOVE, HAVE_LEFT, INTER_AVERAGE, INTER_DIFF, INTER_DISTANCE, INTER_INTRA_SMOOTH,
    INTER_INTRA_WEDGE, INTER_PIECE, INTER_SINGLE, INTER_WEDGE, INTRA_CFL, INTRA_DC,
    INTRA_DIRECTIONAL, INTRA_FILTER, INTRA_PAETH, INTRA_PALETTE, INTRA_PIECE, INTRA_SMOOTH,
    INTRA_SMOOTH_H, INTRA_SMOOTH_V, Inter, Intra, NO_RESIDUAL, Overlap, Piece, Pred, TX_LINES, Tx,
    UPSAMPLE_ABOVE, UPSAMPLE_LEFT, Warp,
};
use crate::consts::{
    ANGLE_STEP, BLOCK_8X8, BLOCK_SIZES, COMPOUND_AVERAGE, COMPOUND_DISTANCE, COMPOUND_WEDGE,
    DC_PRED, GLOBAL_GLOBALMV, GLOBALMV, INTRA_FRAME, LAST_FRAME, LOCALWARP, MI_SIZE, OBMC,
    SMOOTH_H_PRED, SMOOTH_PRED, SMOOTH_V_PRED, TRANSLATION, UV_CFL_PRED, block_height, block_width,
};
use crate::decoder::FrameCtx;
use crate::decoder::predict::{
    filter_kinds, intra_edge_filter_strength, intra_edge_upsample, setup_shear, wedge_mask,
};
use crate::decoder::state::Mi;
use crate::decoder::tile::{TileDecoder, is_directional_mode};
use crate::tables::{
    MI_HEIGHT_LOG2, MI_WIDTH_LOG2, MODE_TO_ANGLE, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE,
    TX_HEIGHT, TX_HEIGHT_LOG2, TX_WIDTH, TX_WIDTH_LOG2, WEDGE_BITS,
};

/// An item and the level it runs in.
#[derive(Clone, Copy)]
pub(crate) struct Leveled {
    pub(crate) level: u32,
    pub(crate) piece: Piece,
}

/// What lowering a tile leaves.
#[derive(Default)]
pub(crate) struct Lowered {
    pub(crate) inters: Vec<Inter>,
    pub(crate) inter_items: Vec<Leveled>,
    /// The chroma of difference-weighted blocks, whose masks the luma's
    /// items in level 0 make: after those, before anything else.
    pub(crate) masked_items: Vec<Piece>,
    pub(crate) warps: Vec<Warp>,
    pub(crate) overlaps: Vec<Overlap>,
    pub(crate) intras: Vec<Intra>,
    pub(crate) intra_items: Vec<Leveled>,
    pub(crate) data: Vec<u8>,
    pub(crate) txs: Vec<Tx>,
    pub(crate) row_items: Vec<Piece>,
    pub(crate) column_items: Vec<Piece>,
    pub(crate) coefs: Vec<i32>,
    pub(crate) adds: Vec<Add>,
    pub(crate) add_items: Vec<Leveled>,
    /// The values of residual and of masks the commands write.
    pub(crate) residual: u32,
    pub(crate) masks: u32,
    /// By plane, the level each 4x4 unit of it is final after (rows of
    /// `ms`).
    levels: [Vec<u32>; 3],
    ms: usize,
    /// The mask of the block being lowered.
    mask: u32,
    /// The palette data of the block being lowered.
    palette: u32,
}

/// Samples past the mode info edge of a plane that a filter of an edge
/// inside it may read, rounded up to a piece: what is further out nothing
/// reads, and is not predicted.
const MARGIN: usize = 8;

impl Lowered {
    /// Empties it for a tile of `f`, keeping its memory.
    pub(crate) fn begin(&mut self, f: &FrameCtx) {
        self.inters.clear();
        self.inter_items.clear();
        self.masked_items.clear();
        self.warps.clear();
        self.overlaps.clear();
        self.intras.clear();
        self.intra_items.clear();
        self.data.clear();
        self.txs.clear();
        self.row_items.clear();
        self.column_items.clear();
        self.coefs.clear();
        self.adds.clear();
        self.add_items.clear();
        self.residual = 0;
        self.masks = 0;
        self.ms = f.ms;
        for l in self.levels.iter_mut().take(f.num_planes) {
            l.clear();
            l.resize(f.ms * (f.mi_rows + 32), 0);
        }
    }

    /// The units of a rectangle of samples, inside the map: the first and
    /// last rows, and columns.
    fn units(&self, plane: usize, r: [usize; 4]) -> [usize; 4] {
        let [x, y, w, h] = r;
        let rows = self.levels[plane].len() / self.ms;
        [
            (y / 4).min(rows - 1),
            ((y + h - 1) / 4).min(rows - 1),
            (x / 4).min(self.ms - 1),
            ((x + w - 1) / 4).min(self.ms - 1),
        ]
    }

    /// The latest level any unit of the rectangle `[x, y, w, h]` of a
    /// plane is final after.
    fn latest(&self, plane: usize, r: [usize; 4]) -> u32 {
        let [r0, r1, c0, c1] = self.units(plane, r);
        let mut l = 0;
        for row in r0..=r1 {
            for v in &self.levels[plane][row * self.ms + c0..=row * self.ms + c1] {
                l = l.max(*v);
            }
        }
        l
    }

    /// The rectangle is final after `level`.
    fn done(&mut self, plane: usize, r: [usize; 4], level: u32) {
        let [r0, r1, c0, c1] = self.units(plane, r);
        for row in r0..=r1 {
            self.levels[plane][row * self.ms + c0..=row * self.ms + c1].fill(level);
        }
    }
}

/// The pieces of side `size` of a `w` by `h` block at `(x, y)` that begin
/// before `(x1, y1)`.
fn pieces(
    [x, y, w, h]: [usize; 4],
    size: u32,
    [x1, y1]: [usize; 2],
    cmd: usize,
) -> impl Iterator<Item = Piece> {
    let n = size as usize;
    let cols = w.min(x1.saturating_sub(x)).div_ceil(n) as u16;
    let rows = h.min(y1.saturating_sub(y)).div_ceil(n) as u16;
    (0..rows).flat_map(move |y| {
        (0..cols).map(move |x| Piece {
            cmd: cmd as u32,
            x,
            y,
        })
    })
}

/// How far out the samples of a plane matter.
fn reach(f: &FrameCtx, plane: usize) -> [usize; 2] {
    let (sx, sy) = f.plane_ss(plane);
    [
        ((f.mi_cols * MI_SIZE) >> sx) + MARGIN,
        ((f.mi_rows * MI_SIZE) >> sy) + MARGIN,
    ]
}

impl TileDecoder<'_, '_> {
    /// [`TileDecoder::predict_intra`], as a command; and chroma from luma
    /// with it, whose DC prediction this is.
    #[allow(clippy::too_many_arguments)]
    #[allow(
        clippy::fn_params_excessive_bools,
        reason = "the arguments of `predict_intra`"
    )]
    pub(crate) fn lower_intra(
        &mut self,
        l: &mut Lowered,
        plane: usize,
        x: usize,
        y: usize,
        have_left: bool,
        have_above: bool,
        have_above_right: bool,
        have_below_left: bool,
        mode: usize,
        log2w: usize,
        log2h: usize,
    ) {
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let (sx, sy) = self.f.plane_ss(plane);
        let max_x = ((self.f.mi_cols * MI_SIZE) >> sx) - 1;
        let max_y = ((self.f.mi_rows * MI_SIZE) >> sy) - 1;
        let cfl = plane > 0 && !self.b.is_inter && self.b.uv_mode == UV_CFL_PRED;
        let mut cmd = Intra {
            x: x as u16,
            y: y as u16,
            log2w: log2w as u8,
            log2h: log2h as u8,
            plane: plane as u8,
            flags: if have_left { HAVE_LEFT } else { 0 } | if have_above { HAVE_ABOVE } else { 0 },
            residual: NO_RESIDUAL,
            ..Default::default()
        };
        // How many samples of each edge the mode reads, and whether the
        // corner (as the kernel has it).
        let (mut na, mut nl) = (w, h);
        let corner;
        if plane == 0 && self.b.use_filter_intra {
            cmd.mode = INTRA_FILTER;
            cmd.aux = self.b.filter_intra_mode as u8;
            corner = true;
        } else if is_directional_mode(mode) {
            cmd.mode = INTRA_DIRECTIONAL;
            let delta = if plane == 0 {
                self.b.angle_delta_y
            } else {
                self.b.angle_delta_uv
            };
            let angle = MODE_TO_ANGLE[mode] + delta * ANGLE_STEP;
            cmd.angle = angle as i16;
            (na, nl) = match angle {
                ..90 => (w + h, 0),
                90 => (w, 0),
                91..180 => (w, h),
                180 => (0, h),
                _ => (0, w + h),
            };
            corner = angle != 90 && angle != 180;
            if self.f.seq.enable_intra_edge_filter && corner {
                self.lower_edges(&mut cmd, angle, [x, y], [w, h], [max_x, max_y]);
            }
        } else {
            cmd.mode = match mode {
                DC_PRED if cfl => INTRA_CFL,
                DC_PRED => INTRA_DC,
                SMOOTH_PRED => INTRA_SMOOTH,
                SMOOTH_V_PRED => INTRA_SMOOTH_V,
                SMOOTH_H_PRED => INTRA_SMOOTH_H,
                _ => INTRA_PAETH,
            };
            corner = cmd.mode == INTRA_PAETH;
        }
        // The samples there are, and the level they are all final after.
        let mut level = 0;
        let mut reads = |plane: usize, r: [usize; 4]| {
            level = level.max(l.latest(plane, r) + 1);
        };
        let dc = matches!(cmd.mode, INTRA_DC | INTRA_CFL);
        if na > 0 {
            if have_above {
                let there = if have_above_right { 2 * w } else { w }.min(max_x + 1 - x);
                cmd.above = na.min(there) as u8;
                reads(plane, [x, y - 1, cmd.above as usize, 1]);
            } else if have_left && !dc {
                reads(plane, [x - 1, y, 1, 1]);
            }
        }
        if nl > 0 {
            if have_left {
                let there = if have_below_left { 2 * h } else { h }.min(max_y + 1 - y);
                cmd.left = nl.min(there) as u8;
                reads(plane, [x - 1, y, 1, cmd.left as usize]);
            } else if have_above && !dc {
                reads(plane, [x, y - 1, 1, 1]);
            }
        }
        if corner {
            match (have_above, have_left) {
                (true, true) => reads(plane, [x - 1, y - 1, 1, 1]),
                (true, false) => reads(plane, [x, y - 1, 1, 1]),
                (false, true) => reads(plane, [x - 1, y, 1, 1]),
                _ => {}
            }
        }
        if cfl {
            cmd.alpha = if plane == 1 {
                self.b.cfl_alpha_u
            } else {
                self.b.cfl_alpha_v
            } as i16;
            let (mw, mh) = (self.b.max_luma_w, self.b.max_luma_h);
            (cmd.px, cmd.py) = (mw as u16, mh as u16);
            let x0 = (x << sx).min(mw - (1 << sx));
            let y0 = (y << sy).min(mh - (1 << sy));
            let x1 = ((x + w) << sx).min(mw);
            let y1 = ((y + h) << sy).min(mh);
            reads(0, [x0, y0, x1 - x0, y1 - y0]);
        }
        let k = l.intras.len();
        l.intras.push(cmd);
        l.done(plane, [x, y, w, h], level);
        if matches!(cmd.mode, INTRA_CFL | INTRA_FILTER) {
            let piece = Piece {
                cmd: k as u32,
                x: 0,
                y: 0,
            };
            l.intra_items.push(Leveled { level, piece });
        } else {
            // (All of the block: chroma from luma reads the luma past the
            // frame's edge.)
            l.intra_items.extend(
                pieces([x, y, w, h], INTRA_PIECE, [usize::MAX; 2], k)
                    .map(|piece| Leveled { level, piece }),
            );
        }
    }

    /// The edge filters and upsampling of a directional prediction
    /// (7.11.2.4), for the sides it reads.
    fn lower_edges(
        &self,
        cmd: &mut Intra,
        angle: i32,
        [x, y]: [usize; 2],
        [w, h]: [usize; 2],
        [max_x, max_y]: [usize; 2],
    ) {
        // The corner is filtered too.
        cmd.aux = 1;
        let smooth = self.get_filter_type(cmd.plane as usize);
        let (wi, hi) = (w as i32, h as i32);
        if angle < 180 {
            if cmd.flags & HAVE_ABOVE != 0 {
                cmd.strength_above = intra_edge_filter_strength(wi, hi, smooth, angle - 90) as u8;
                let past = if angle < 90 { h } else { 0 };
                cmd.filter_above = (w.min(max_x - x + 1) + past + 1) as u8;
            }
            if intra_edge_upsample(wi, hi, smooth, angle - 90) {
                cmd.flags |= UPSAMPLE_ABOVE;
            }
        }
        if angle > 90 {
            if cmd.flags & HAVE_LEFT != 0 {
                cmd.strength_left = intra_edge_filter_strength(wi, hi, smooth, angle - 180) as u8;
                let past = if angle > 180 { w } else { 0 };
                cmd.filter_left = (h.min(max_y - y + 1) + past + 1) as u8;
            }
            if intra_edge_upsample(wi, hi, smooth, angle - 180) {
                cmd.flags |= UPSAMPLE_LEFT;
            }
        }
    }

    /// [`TileDecoder::predict_palette`], as a command.
    pub(crate) fn lower_palette(
        &mut self,
        l: &mut Lowered,
        plane: usize,
        [start_x, start_y]: [usize; 2],
        [x, y]: [usize; 2],
        tx_sz: usize,
    ) {
        let size = self.f.plane_residual_size(self.b.mi_size, plane);
        let (bw, bh) = (block_width(size), block_height(size));
        if x == 0 && y == 0 {
            // The block's first: its colours and map.
            let (colors, map) = match plane {
                0 => (&self.b.palette_colors_y, &self.color_map_y),
                1 => (&self.b.palette_colors_u, &self.color_map_uv),
                _ => (&self.b.palette_colors_v, &self.color_map_uv),
            };
            l.palette = l.data.len() as u32;
            for c in colors {
                l.data.extend_from_slice(&c.to_le_bytes());
            }
            for row in &map[..bh] {
                l.data.extend_from_slice(&row[..bw]);
            }
        }
        let k = l.intras.len();
        l.intras.push(Intra {
            x: start_x as u16,
            y: start_y as u16,
            log2w: TX_WIDTH_LOG2[tx_sz] as u8,
            log2h: TX_HEIGHT_LOG2[tx_sz] as u8,
            plane: plane as u8,
            mode: INTRA_PALETTE,
            aux: bw as u8,
            px: 4 * x as u16,
            py: 4 * y as u16,
            data: l.palette,
            residual: NO_RESIDUAL,
            ..Default::default()
        });
        let r = [start_x, start_y, TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]];
        l.done(plane, r, 0);
        l.intra_items.extend(
            pieces(r, INTRA_PIECE, [usize::MAX; 2], k).map(|piece| Leveled { level: 0, piece }),
        );
    }

    /// Where a prediction from reference frame `ref_frame` comes from: the
    /// motion vector scaling process (7.11.3.3) for a `w` by `h` block at
    /// `(x, y)` of a plane.
    fn lower_pred(
        &self,
        plane: usize,
        [x, y, w, h]: [usize; 4],
        cand: &Mi,
        list: usize,
        intrabc: bool,
    ) -> Pred {
        let (uw, fh, slot) = if intrabc {
            let h = &self.f.hdr;
            (h.upscaled_width as i32, h.frame_height as i32, 7)
        } else {
            let k = (i32::from(cand.ref_frame[list]) - LAST_FRAME) as usize;
            let r = self.f.refs[self.f.hdr.ref_frame_idx[k]]
                .as_ref()
                .expect("reference checked at header");
            (r.upscaled_width as i32, r.frame_height as i32, k as u8)
        };
        let (sx, sy, _, _) = self.f.scale_mv(plane, uw, fh, x, y, cand.mv[list]);
        let [filter_y, filter_x] = filter_kinds(cand.interp_filter, w, h);
        Pred {
            x: sx as i32,
            y: sy as i32,
            slot,
            filter_y: filter_y as u8,
            filter_x: filter_x as u8,
            warped: 0,
        }
    }

    /// The parameters block `b`'s prediction from `cand`'s list `list` is
    /// warped with, if it is (7.11.3.1).
    fn lower_warp(&self, cand: &Mi, list: usize, w: usize, h: usize) -> Option<[i32; 6]> {
        if w < 8 || h < 8 || self.f.hdr.force_integer_mv {
            return None;
        }
        if self.b.motion_mode == LOCALWARP && self.b.local_valid {
            return Some(self.b.local_warp_params);
        }
        let ref_frame = i32::from(cand.ref_frame[list]);
        let global = self.b.y_mode == GLOBALMV || self.b.y_mode == GLOBAL_GLOBALMV;
        if !global || ref_frame <= INTRA_FRAME {
            return None;
        }
        let k = ref_frame as usize;
        let params = self.f.hdr.gm_params[k];
        (self.f.hdr.gm_type[k] > TRANSLATION
            && !self.f.is_scaled(ref_frame)
            && setup_shear(&params).0)
            .then_some(params)
    }

    /// [`TileDecoder::predict_inter`] past its warp estimation, as a
    /// command.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_inter(
        &mut self,
        l: &mut Lowered,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        cand_row: usize,
        cand_col: usize,
    ) {
        let cand = *self.mi(cand_row, cand_col);
        let area = [x, y, w, h];
        let compound = i32::from(cand.ref_frame[1]) > INTRA_FRAME;
        let ct = self.b.compound_type;
        let mut cmd = Inter {
            x: x as u16,
            y: y as u16,
            w: w as u8,
            h: h as u8,
            plane: plane as u8,
            first_overlap: l.overlaps.len() as u32,
            ..Default::default()
        };
        for list in 0..=usize::from(compound) {
            cmd.preds[list] = if let Some(params) = self.lower_warp(&cand, list, w, h) {
                if l.warps.last().is_none_or(|w| w.params != params) {
                    let (_, alpha, beta, gamma, delta) = setup_shear(&params);
                    l.warps.push(Warp {
                        params,
                        alpha,
                        beta,
                        gamma,
                        delta,
                    });
                }
                Pred {
                    x: l.warps.len() as i32 - 1,
                    slot: (i32::from(cand.ref_frame[list]) - LAST_FRAME) as u8,
                    warped: 1,
                    ..Default::default()
                }
            } else {
                self.lower_pred(plane, area, &cand, list, self.b.use_intrabc)
            };
        }
        let mi_size = self.b.mi_size;
        let wedge = |cmd: &mut Inter| {
            cmd.mask = wedge_offset(mi_size, self.b.wedge_sign, self.b.wedge_index);
            cmd.mask_stride = block_width(mi_size) as u8;
        };
        cmd.kind = if !compound && !self.b.is_inter_intra {
            INTER_SINGLE
        } else if ct == COMPOUND_AVERAGE {
            INTER_AVERAGE
        } else if ct == COMPOUND_DISTANCE {
            let (w0, w1) = self.distance_weights(cand_row, cand_col);
            (cmd.w0, cmd.w1) = (w0 as u8, w1 as u8);
            INTER_DISTANCE
        } else if self.b.interintra && !self.b.wedge_interintra {
            cmd.mode = self.b.interintra_mode as u8;
            INTER_INTRA_SMOOTH
        } else if self.b.interintra {
            wedge(&mut cmd);
            INTER_INTRA_WEDGE
        } else if ct == COMPOUND_WEDGE {
            wedge(&mut cmd);
            INTER_WEDGE
        } else {
            if plane == 0 {
                l.mask = l.masks;
                l.masks += (w * h) as u32;
            }
            cmd.mask = l.mask;
            cmd.mask_stride = block_width(mi_size) as u8;
            cmd.mode = self.b.mask_type as u8;
            INTER_DIFF
        };
        let level = if self.b.is_inter_intra {
            // With the intra prediction it blends.
            l.latest(plane, area)
        } else if self.b.use_intrabc {
            // The source, as far as its (bilinear) filters reach.
            let (sx, sy) = self.f.plane_ss(plane);
            let last_x = ((self.f.mi_cols * MI_SIZE) >> sx) as i32 - 1;
            let last_y = ((self.f.mi_rows * MI_SIZE) >> sy) as i32 - 1;
            let span = |at: i32, n: usize, last: i32| {
                let more = i32::from((at & 1023) >> 6 != 0);
                let a = (at >> 10).clamp(0, last);
                let b = ((at >> 10) + n as i32 - 1 + more).clamp(0, last);
                (a as usize, (b - a + 1) as usize)
            };
            let (x0, sw) = span(cmd.preds[0].x, w, last_x);
            let (y0, sh) = span(cmd.preds[0].y, h, last_y);
            l.latest(plane, [x0, y0, sw, sh]) + 1
        } else {
            0
        };
        if self.b.motion_mode == OBMC {
            self.lower_overlaps(l, plane, w, h);
            cmd.overlaps = l.overlaps.len() as u32 - cmd.first_overlap;
        }
        let k = l.inters.len();
        l.inters.push(cmd);
        l.done(plane, area, level);
        let items = pieces(area, INTER_PIECE, reach(self.f, plane), k);
        if cmd.kind == INTER_DIFF && plane > 0 {
            l.masked_items.extend(items);
        } else {
            l.inter_items
                .extend(items.map(|piece| Leveled { level, piece }));
        }
    }

    /// The overlapped motion compensation process (7.11.3.9): the
    /// predictions of the blocks above, then of those to the left.
    fn lower_overlaps(&self, l: &mut Lowered, plane: usize, w: usize, h: usize) {
        let (sub_x, sub_y) = self.f.plane_ss(plane);
        let ms = self.b.mi_size;
        let (mi_row, mi_col) = (self.b.mi_row, self.b.mi_col);
        let mut overlap = |cand: &Mi, x4: usize, y4: usize, w: usize, h: usize, pass: u8| {
            let (x, y) = ((x4 * 4) >> sub_x, (y4 * 4) >> sub_y);
            l.overlaps.push(Overlap {
                x: x as u16,
                y: y as u16,
                w: w as u8,
                h: h as u8,
                pass,
                pad: 0,
                pred: self.lower_pred(plane, [x, y, w, h], cand, 0, false),
            });
        };
        if self.b.avail_u && self.f.plane_residual_size(ms, plane) >= BLOCK_8X8 {
            let end = self.f.mi_cols.min(mi_col + NUM_4X4_BLOCKS_WIDE[ms]);
            let mut left = 4.min(MI_WIDTH_LOG2[ms]);
            let mut x4 = mi_col;
            while left > 0 && x4 < end {
                let cand = self.mi(mi_row - 1, x4 | 1);
                let step4 = NUM_4X4_BLOCKS_WIDE[cand.mi_size as usize].clamp(2, 16);
                if i32::from(cand.ref_frame[0]) > INTRA_FRAME {
                    left -= 1;
                    let pw = w.min((step4 * MI_SIZE) >> sub_x);
                    let ph = (h >> 1).min(32 >> sub_y);
                    overlap(cand, x4, mi_row, pw, ph, 0);
                }
                x4 += step4;
            }
        }
        if self.b.avail_l {
            let end = self.f.mi_rows.min(mi_row + NUM_4X4_BLOCKS_HIGH[ms]);
            let mut left = 4.min(MI_HEIGHT_LOG2[ms]);
            let mut y4 = mi_row;
            while left > 0 && y4 < end {
                let cand = self.mi(y4 | 1, mi_col - 1);
                let step4 = NUM_4X4_BLOCKS_HIGH[cand.mi_size as usize].clamp(2, 16);
                if i32::from(cand.ref_frame[0]) > INTRA_FRAME {
                    left -= 1;
                    let pw = (w >> 1).min(32 >> sub_x);
                    let ph = h.min((step4 * MI_SIZE) >> sub_y);
                    overlap(cand, mi_col, y4, pw, ph, 1);
                }
                y4 += step4;
            }
        }
    }

    /// [`TileDecoder::reconstruct_decode`], as commands: the transform,
    /// and where its residual is added.
    pub(crate) fn lower_residual(
        &mut self,
        l: &mut Lowered,
        plane: usize,
        [x, y]: [usize; 2],
        tx_sz: usize,
        eob: usize,
        dequantised: Option<(usize, usize)>,
    ) {
        let (rows, cols) = match dequantised {
            Some(reach) => reach,
            None => self.dequantise(plane, tx_sz, eob),
        };
        let (log2w, log2h) = (TX_WIDTH_LOG2[tx_sz], TX_HEIGHT_LOG2[tx_sz]);
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let (k, residual) = (l.txs.len() as u32, l.residual);
        l.residual += (w * h) as u32;
        l.txs.push(Tx {
            coef: l.coefs.len() as u32,
            residual,
            tx_sz: tx_sz as u8,
            log2w: log2w as u8,
            log2h: log2h as u8,
            tx_type: self.plane_tx_type as u8,
            rows: rows as u8,
            cols: cols as u8,
            lossless: u8::from(self.b.lossless),
            pad: 0,
        });
        for row in &self.dequant.as_chunks::<64>().0[..rows] {
            l.coefs.extend_from_slice(&row[..cols]);
        }
        let line = |i: usize| Piece {
            cmd: k,
            x: i as u16,
            y: i as u16,
        };
        let lines = TX_LINES as usize;
        l.row_items.extend((0..rows.div_ceil(lines)).map(line));
        l.column_items.extend((0..w.div_ceil(lines)).map(line));
        if !self.b.is_inter {
            // Added as the block is predicted.
            let intra = l.intras.last_mut().expect("the block's prediction");
            intra.residual = residual;
            return;
        }
        let area = [x, y, w, h];
        let level = l.latest(plane, area);
        l.done(plane, area, level);
        let k = l.adds.len();
        l.adds.push(Add {
            x: x as u16,
            y: y as u16,
            plane: plane as u8,
            log2w: log2w as u8,
            log2h: log2h as u8,
            pad: 0,
            residual,
        });
        l.add_items.extend(
            pieces(area, INTRA_PIECE, reach(self.f, plane), k)
                .map(|piece| Leveled { level, piece }),
        );
    }
}

/// Where the wedge mask of a block size, sign and index is among all of
/// them ([`wedges`]).
fn wedge_offset(bsize: usize, sign: usize, index: usize) -> u32 {
    let before: usize = (0..bsize)
        .filter(|&b| WEDGE_BITS[b] != 0)
        .map(|b| 32 * block_width(b) * block_height(b))
        .sum();
    (before + (sign * 16 + index) * block_width(bsize) * block_height(bsize)) as u32
}

/// Every wedge mask (7.11.3.11), one after the other.
pub(crate) fn wedges() -> Vec<u8> {
    let mut all = Vec::new();
    for bsize in (0..BLOCK_SIZES).filter(|&b| WEDGE_BITS[b] != 0) {
        for sign in 0..2 {
            for index in 0..16 {
                debug_assert_eq!(all.len(), wedge_offset(bsize, sign, index) as usize);
                all.extend_from_slice(wedge_mask(bsize, sign, index));
            }
        }
    }
    all
}
