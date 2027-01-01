//! What parsing a superblock row leaves for its reconstruction.
//!
//! A tile's symbols are read in order by one thread: every symbol's
//! meaning depends on the CDFs and contexts the ones before it left. What
//! the symbols say to *do* (predict, add a residual) reads no symbol and
//! decides nothing the parsing depends on: the syntax of 5.11 never looks
//! at a sample of `CurrFrame`. So the two can be taken apart
//! (`docs/threading.md`): a parsing walk ([`Pass::Parse`]) that reads the
//! block's mode info and coefficients and writes down what the block's
//! reconstruction needs, and a reconstructing walk ([`Pass::Recon`]) that
//! replays the row from that record on another thread, later. With one
//! thread (and in the encoder) the tile walker does both as it goes
//! ([`Pass::Both`]), as the specification writes it.

use crate::consts::{LOCALWARP, block_height, block_width};
use crate::decoder::CoefficientReader;
use crate::decoder::tile::{Block, TileDecoder};
use crate::tables::{TX_HEIGHT, TX_WIDTH};

/// Which part of decoding a block the tile walker does.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Pass {
    /// Everything, block by block: `decode_block()` as written.
    #[default]
    Both,
    /// The syntax alone: mode info and coefficients are read (and the
    /// frame's mode info arrays written), nothing is predicted or
    /// reconstructed, and a [`RowRecord`] is written.
    Parse,
    /// Prediction and reconstruction alone, from a [`RowRecord`].
    Recon,
    /// The syntax alone, and nothing recorded: the encoder's, writing what
    /// a device decided and reconstructed.
    #[cfg_attr(not(all(feature = "encoder", feature = "gpu")), allow(dead_code))]
    Write,
}

/// A block as its reconstruction needs it: the fields of [`Block`] that
/// prediction (7.11) and reconstruction (7.12.3) read, in their ranges.
#[derive(Clone, Copy, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the specification's flags, each by its own name"
)]
pub(crate) struct BlockRec {
    mi_row: u16,
    mi_col: u16,
    mi_size: u8,
    has_chroma: bool,
    avail_u: bool,
    avail_l: bool,
    avail_u_chroma: bool,
    avail_l_chroma: bool,
    skip: bool,
    is_inter: bool,
    lossless: bool,
    use_filter_intra: bool,
    interintra: bool,
    wedge_interintra: bool,
    y_mode: u8,
    uv_mode: u8,
    angle_delta_y: i8,
    angle_delta_uv: i8,
    filter_intra_mode: u8,
    cfl_alpha_u: i8,
    cfl_alpha_v: i8,
    palette_size_y: u8,
    palette_size_uv: u8,
    ref_frame: [i8; 2],
    mv: [[i32; 2]; 2],
    interintra_mode: u8,
    wedge_index: u8,
    wedge_sign: u8,
    mask_type: u8,
    motion_mode: u8,
    compound_type: u8,
    tx_size: u8,
    segment_id: u8,
    num_samples: u8,
    /// `CurrentQIndex`, which the reference `reconstruct` dequantises with.
    q_index: u8,
}

/// One transform block's `coeffs()`: `eob`, and for a block that has
/// coefficients its transform type and how they were written to
/// [`RowRecord::coefs`].
#[derive(Clone, Copy)]
pub(crate) struct TxRec {
    eob: u16,
    tx_type: u8,
    /// The rows and columns of `Dequant` the block's coefficients reach, of
    /// which those that exist were written; or 0 for a block left to the
    /// reference `reconstruct` (lossless, 12 bits, or the reference
    /// coefficient reader), whose `Quant` was written whole.
    rows: u8,
    cols: u8,
    /// How many coefficients were written, each with its position.
    n: u16,
}

/// A dequantised coefficient and its position in the block (below 1024) in
/// one word of a record. The value has 18 bits at most: it is clamped to
/// `7 + BitDepth` and a sign, and blocks of more than 10 bits a sample are
/// recorded otherwise.
#[inline(always)]
pub(crate) fn packed(pos: usize, v: i32) -> i32 {
    debug_assert!(pos < 1024 && (-(1 << 17)..1 << 17).contains(&v));
    v << 10 | pos as i32
}

/// The position and the value of [`packed`].
#[inline(always)]
fn unpacked(c: i32) -> (usize, i32) {
    ((c & 1023) as usize, c >> 10)
}

/// A parsed superblock row, in decoding order.
#[derive(Default)]
pub(crate) struct RowRecord {
    blocks: Vec<BlockRec>,
    /// The first block of each superblock, and the number of blocks.
    sb_starts: Vec<u32>,
    txs: Vec<TxRec>,
    /// A block's coefficients: dequantised, each over the ten bits of its
    /// position ([`packed`]), or the whole of its `Quant`.
    pub(crate) coefs: Vec<i32>,
    /// The end in `coefs` of the last block recorded.
    coefs_done: usize,
    /// Palette colour maps, a block's rows one after the other.
    bytes: Vec<u8>,
    /// Palette colours and warp candidates.
    words: Vec<i32>,
}

impl RowRecord {
    /// Empties the record, keeping its memory.
    pub(crate) fn clear(&mut self) {
        self.blocks.clear();
        self.sb_starts.clear();
        self.txs.clear();
        self.coefs.clear();
        self.coefs_done = 0;
        self.bytes.clear();
        self.words.clear();
    }

    /// A superblock begins here (parsing).
    pub(crate) fn begin_sb(&mut self) {
        self.sb_starts.push(self.blocks.len() as u32);
    }

    /// The row is complete (parsing).
    pub(crate) fn finish(&mut self) {
        self.sb_starts.push(self.blocks.len() as u32);
    }

    /// The blocks of superblock `k` of the row.
    pub(crate) fn sb_blocks(&self, k: usize) -> std::ops::Range<usize> {
        self.sb_starts[k] as usize..self.sb_starts[k + 1] as usize
    }
}

/// Where a replay has got to in a [`RowRecord`]'s streams.
#[derive(Clone, Copy, Default)]
pub(crate) struct Cursor {
    tx: usize,
    coef: usize,
    byte: usize,
    word: usize,
}

impl TileDecoder<'_, '_> {
    /// Writes the block just parsed (its mode info, palette and transform
    /// size) to the row's record.
    pub(crate) fn record_block(&mut self) {
        let b = &self.b;
        let rec = &mut self.rec;
        rec.blocks.push(BlockRec {
            mi_row: b.mi_row as u16,
            mi_col: b.mi_col as u16,
            mi_size: b.mi_size as u8,
            has_chroma: b.has_chroma,
            avail_u: b.avail_u,
            avail_l: b.avail_l,
            avail_u_chroma: b.avail_u_chroma,
            avail_l_chroma: b.avail_l_chroma,
            skip: b.skip,
            is_inter: b.is_inter,
            lossless: b.lossless,
            use_filter_intra: b.use_filter_intra,
            interintra: b.interintra,
            wedge_interintra: b.wedge_interintra,
            y_mode: b.y_mode as u8,
            uv_mode: b.uv_mode as u8,
            angle_delta_y: b.angle_delta_y as i8,
            angle_delta_uv: b.angle_delta_uv as i8,
            filter_intra_mode: b.filter_intra_mode as u8,
            cfl_alpha_u: b.cfl_alpha_u as i8,
            cfl_alpha_v: b.cfl_alpha_v as i8,
            palette_size_y: b.palette_size_y as u8,
            palette_size_uv: b.palette_size_uv as u8,
            ref_frame: [b.ref_frame[0] as i8, b.ref_frame[1] as i8],
            mv: b.mv,
            interintra_mode: b.interintra_mode as u8,
            wedge_index: b.wedge_index as u8,
            wedge_sign: b.wedge_sign as u8,
            mask_type: b.mask_type as u8,
            motion_mode: b.motion_mode as u8,
            compound_type: b.compound_type as u8,
            tx_size: b.tx_size as u8,
            segment_id: b.segment_id as u8,
            num_samples: b.num_samples as u8,
            q_index: self.current_q_index as u8,
        });
        let (bw, bh) = (block_width(b.mi_size), block_height(b.mi_size));
        if b.palette_size_y > 0 {
            rec.words
                .extend(b.palette_colors_y.iter().map(|&c| i32::from(c)));
            for row in &self.color_map_y[..bh] {
                rec.bytes.extend_from_slice(&row[..bw]);
            }
        }
        if b.palette_size_uv > 0 {
            rec.words
                .extend(b.palette_colors_u.iter().map(|&c| i32::from(c)));
            rec.words
                .extend(b.palette_colors_v.iter().map(|&c| i32::from(c)));
            let (uw, uh) = palette_uv_size(bw, bh, self.f.ssx, self.f.ssy);
            for row in &self.color_map_uv[..uh] {
                rec.bytes.extend_from_slice(&row[..uw]);
            }
        }
        if b.motion_mode == LOCALWARP {
            for cand in &b.cand_list[..b.num_samples.min(8)] {
                rec.words.extend_from_slice(cand);
            }
        }
    }

    /// Makes block `i` of the row's record the current block, as
    /// [`Self::record_block`] saw it.
    fn load_block(&mut self, i: usize) {
        let r = self.rec.blocks[i];
        self.b = Block {
            mi_row: r.mi_row as usize,
            mi_col: r.mi_col as usize,
            mi_size: r.mi_size as usize,
            has_chroma: r.has_chroma,
            avail_u: r.avail_u,
            avail_l: r.avail_l,
            avail_u_chroma: r.avail_u_chroma,
            avail_l_chroma: r.avail_l_chroma,
            skip: r.skip,
            is_inter: r.is_inter,
            lossless: r.lossless,
            use_filter_intra: r.use_filter_intra,
            interintra: r.interintra,
            wedge_interintra: r.wedge_interintra,
            y_mode: r.y_mode as usize,
            uv_mode: r.uv_mode as usize,
            angle_delta_y: i32::from(r.angle_delta_y),
            angle_delta_uv: i32::from(r.angle_delta_uv),
            filter_intra_mode: r.filter_intra_mode as usize,
            cfl_alpha_u: i32::from(r.cfl_alpha_u),
            cfl_alpha_v: i32::from(r.cfl_alpha_v),
            palette_size_y: r.palette_size_y as usize,
            palette_size_uv: r.palette_size_uv as usize,
            ref_frame: [i32::from(r.ref_frame[0]), i32::from(r.ref_frame[1])],
            mv: r.mv,
            interintra_mode: r.interintra_mode as usize,
            wedge_index: r.wedge_index as usize,
            wedge_sign: r.wedge_sign as usize,
            mask_type: r.mask_type as usize,
            motion_mode: u32::from(r.motion_mode),
            compound_type: u32::from(r.compound_type),
            tx_size: r.tx_size as usize,
            segment_id: r.segment_id as usize,
            num_samples: r.num_samples as usize,
            ..Block::default()
        };
        self.current_q_index = i32::from(r.q_index);
        let rec = &self.rec;
        let cur = &mut self.cursor;
        let (bw, bh) = (block_width(self.b.mi_size), block_height(self.b.mi_size));
        let colors = |cur: &mut Cursor| {
            let mut c = [0u16; 8];
            for (o, &v) in c.iter_mut().zip(&rec.words[cur.word..cur.word + 8]) {
                *o = v as u16;
            }
            cur.word += 8;
            c
        };
        if self.b.palette_size_y > 0 {
            self.b.palette_colors_y = colors(cur);
            for row in &mut self.color_map_y[..bh] {
                row[..bw].copy_from_slice(&rec.bytes[cur.byte..cur.byte + bw]);
                cur.byte += bw;
            }
        }
        if self.b.palette_size_uv > 0 {
            self.b.palette_colors_u = colors(cur);
            self.b.palette_colors_v = colors(cur);
            let (uw, uh) = palette_uv_size(bw, bh, self.f.ssx, self.f.ssy);
            for row in &mut self.color_map_uv[..uh] {
                row[..uw].copy_from_slice(&rec.bytes[cur.byte..cur.byte + uw]);
                cur.byte += uw;
            }
        }
        if self.b.motion_mode == LOCALWARP {
            for cand in &mut self.b.cand_list[..self.b.num_samples.min(8)] {
                cand.copy_from_slice(&rec.words[cur.word..cur.word + 4]);
                cur.word += 4;
            }
        }
    }

    /// Predicts and reconstructs block `i` of the row's record: the second
    /// half of `decode_block()`, the first being what
    /// [`Self::record_block`] followed.
    pub(crate) fn replay_block(&mut self, i: usize) {
        self.load_block(i);
        self.compute_prediction();
        self.residual();
    }

    /// Starts replaying the row's record from its beginning.
    pub(crate) fn rewind(&mut self) {
        self.cursor = Cursor::default();
    }

    /// Writes the outcome of `coeffs()` for the transform block just
    /// read: `eob`, and the coefficients, from which [`Self::replay_tx`] puts
    /// together what [`Self::reconstruct_decode`] will look at (`Dequant`
    /// over the rows and columns the reader says they reach, else `Quant`).
    pub(crate) fn record_tx(
        &mut self,
        tx_sz: usize,
        eob: usize,
        dequantised: Option<(usize, usize)>,
    ) {
        let rec = &mut self.rec;
        if eob == 0 {
            rec.txs.push(TxRec {
                eob: 0,
                tx_type: 0,
                rows: 0,
                cols: 0,
                n: 0,
            });
            return;
        }
        let (rows, cols, n) = if let Some((rows, cols)) = dequantised {
            // `coeffs_decode` wrote them here as it read them, unless the
            // read was checked: then they are in `Dequant`.
            if self.coeff_reader != CoefficientReader::Fast {
                let tw = TX_WIDTH[tx_sz].min(32);
                for (i, row) in self.dequant.as_chunks::<64>().0[..rows].iter().enumerate() {
                    for (j, &v) in row[..cols].iter().enumerate().filter(|c| *c.1 != 0) {
                        rec.coefs.push(packed(i * tw + j, v));
                    }
                }
            }
            (rows, cols, rec.coefs.len() - rec.coefs_done)
        } else {
            let n = TX_WIDTH[tx_sz].min(32) * TX_HEIGHT[tx_sz].min(32);
            rec.coefs.extend_from_slice(&self.quant[..n]);
            // The next block may be one `coeffs_decode` expects zeros for
            // (lossless is a segment's choice).
            self.quant[..n].fill(0);
            (0, 0, 0)
        };
        rec.coefs_done = rec.coefs.len();
        rec.txs.push(TxRec {
            eob: eob as u16,
            tx_type: self.plane_tx_type as u8,
            rows: rows as u8,
            cols: cols as u8,
            n: n as u16,
        });
    }

    /// The next transform block of the row's record, put back where
    /// `coeffs()` left it: returns what `coeffs_dequantised` returned.
    pub(crate) fn replay_tx(&mut self, tx_sz: usize) -> (usize, Option<(usize, usize)>) {
        let t = self.rec.txs[self.cursor.tx];
        self.cursor.tx += 1;
        if t.eob == 0 {
            return (0, None);
        }
        self.plane_tx_type = t.tx_type as usize;
        let (tw, th) = (TX_WIDTH[tx_sz].min(32), TX_HEIGHT[tx_sz].min(32));
        let at = self.cursor.coef;
        if t.rows == 0 {
            let n = tw * th;
            self.quant[..n].copy_from_slice(&self.rec.coefs[at..at + n]);
            self.cursor.coef += n;
            return (t.eob as usize, None);
        }
        let (rows, cols) = (t.rows as usize, t.cols as usize);
        // `Dequant` as the reader's `Dequantiser::clear` and `put`s left
        // it: zero wherever the inverse transform may read (whole groups
        // of eight rows), the coefficients over them.
        let dq = self.dequant.as_chunks_mut::<64>().0;
        for row in &mut dq[..th.next_multiple_of(8)] {
            row[..tw].fill(0);
        }
        let log2w = tw.trailing_zeros();
        let n = t.n as usize;
        for &c in &self.rec.coefs[at..at + n] {
            let (pos, v) = unpacked(c);
            dq[pos >> log2w & 31][pos & (tw - 1)] = v;
        }
        self.cursor.coef += n;
        (t.eob as usize, Some((rows, cols)))
    }
}

/// The size of a block's chroma colour map (`palette_tokens()`'s
/// `blockWidth` and `blockHeight` for the chroma planes).
fn palette_uv_size(bw: usize, bh: usize, ssx: usize, ssy: usize) -> (usize, usize) {
    let (mut uw, mut uh) = (bw >> ssx, bh >> ssy);
    if uw < 4 {
        uw += 2;
    }
    if uh < 4 {
        uh += 2;
    }
    (uw, uh)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A coefficient comes out of a record as it went in, the largest the
    /// dequantiser makes at 8 and 10 bits included, at every position.
    #[test]
    fn packed_coefficients_come_back() {
        for lim in [1 << 15, 1 << 17] {
            for v in [-lim, 1 - lim, -1025, -1, 0, 1, 1023, 1024, lim - 1] {
                for pos in 0..1024 {
                    assert_eq!(unpacked(packed(pos, v)), (pos, v));
                }
            }
        }
    }
}
