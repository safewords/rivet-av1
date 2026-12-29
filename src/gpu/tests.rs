//! The device decoder against the software one, frame by frame, on streams
//! that between them use what the kernels do, and the kernels on their own
//! where no stream here reaches (`kernel_tests`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};

use super::device::{Buf, Device, DeviceError, DeviceResult, HostDevice, Kernel, Read};
use super::kernels::{self, tables};
use crate::{Decoder, Error, Frame};

mod kernel_tests;

/// Commands by kind and items by kernel, over a test's streams.
type Coverage = BTreeMap<String, u64>;

/// Fails unless the streams had every one of `kinds`, and says how many.
/// (A debug build codes with fewer tools: there it only says.)
fn covers(coverage: &Coverage, kinds: impl IntoIterator<Item = String>) {
    println!("{coverage:#?}");
    for k in kinds {
        let n = coverage.get(&k).copied().unwrap_or(0);
        assert!(n > 0 || cfg!(debug_assertions), "no {k}");
    }
}

fn device(threads: usize) -> Decoder {
    let mut d = Decoder::new();
    d.set_device(Box::new(HostDevice::new(threads)));
    d
}

/// Decodes `units` with and without a device: the same results, frame for
/// frame and error for error.
fn same(name: &str, units: &[Vec<u8>], set: impl Fn(&mut Decoder), coverage: &mut Coverage) {
    let mut plain = Decoder::new();
    set(&mut plain);
    let want: Vec<_> = units
        .iter()
        .map(|u| plain.decode_all(u).map_err(|e| e.to_string()))
        .collect();
    for threads in [1, 3] {
        let mut dec = device(threads);
        set(&mut dec);
        // The tiles of a frame parsed side by side, too.
        dec.set_threads(threads);
        for (i, (u, want)) in units.iter().zip(&want).enumerate() {
            let got = dec.decode_all(u).map_err(|e| e.to_string());
            compare(&format!("{name}: unit {i}, {threads} threads"), &got, want);
        }
        let g = dec.gpu.as_ref().unwrap();
        for (k, n) in &g.coverage {
            *coverage.entry(k.clone()).or_default() += n;
        }
    }
    // Queued: decoded ahead of the frames being taken.
    let mut dec = device(2);
    set(&mut dec);
    dec.set_frames_in_flight(4);
    dec.set_threads(2);
    let mut taken = 0;
    for (i, u) in units.iter().enumerate() {
        dec.queue(u);
        while dec.queued() > 3 || (i + 1 == units.len() && dec.queued() > 0) {
            let got = dec.wait().unwrap().map_err(|e| e.to_string());
            compare(&format!("{name}: queued unit {taken}"), &got, &want[taken]);
            taken += 1;
        }
    }
    assert_eq!(taken, units.len());
}

type Outcome = Result<Vec<Frame>, String>;

fn compare(name: &str, got: &Outcome, want: &Outcome) {
    let (g, w) = match (got, want) {
        (Ok(g), Ok(w)) => (g, w),
        (g, w) => {
            let e = |r: &Outcome| r.as_ref().err().cloned();
            assert_eq!(e(g), e(w), "{name}");
            return;
        }
    };
    assert_eq!(g.len(), w.len(), "{name}: frames");
    for (g, w) in g.iter().zip(w) {
        assert_eq!((g.width, g.height), (w.width, w.height), "{name}");
        for p in 0..w.planes.len() {
            let pl = w.planes[p];
            for y in 0..pl.height {
                for x in 0..pl.width {
                    let (a, b) = (g.sample(p, x, y), w.sample(p, x, y));
                    assert_eq!(a, b, "{name}: plane {p} at ({x}, {y})");
                }
            }
        }
        assert!(g == w, "{name}: what comes with the samples");
    }
}

fn vector(name: &str) -> Vec<Vec<u8>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    let data = std::fs::read(path).unwrap();
    crate::ivf::IvfReader::new(&data)
        .unwrap()
        .map(|f| f.unwrap().data.to_vec())
        .collect()
}

const VECTORS: [&str; 9] = [
    "av1-1-b10-00-quantizer-10.ivf",
    "av1-1-b10-23-film_grain-50.ivf",
    "av1-1-b8-00-quantizer-20.ivf",
    "av1-1-b8-01-size-226x226.ivf",
    "av1-1-b8-01-size-66x66.ivf",
    "av1-1-b8-04-cdfupdate.ivf",
    "av1-1-b8-05-mv.ivf",
    "av1-1-b8-06-mfmv.ivf",
    "av1-1-b8-24-monochrome.ivf",
];

#[test]
fn committed_vectors_match_the_software_decoder() {
    let mut coverage = Coverage::new();
    for name in VECTORS {
        same(name, &vector(name), |_| {}, &mut coverage);
    }
    covers(
        &coverage,
        (0..16)
            .map(|t| format!("tx type {t}"))
            .chain((0..19).map(|t| format!("tx size {t}")))
            .chain((0..3).map(|k| format!("restore kind {k}")))
            .chain(["warp", "overlaps"].map(String::from)),
    );
}

#[test]
fn the_kernels_tables_are_the_specifications() {
    use crate::tables as spec;
    macro_rules! same {
        ($($t:ident)*) => { $( assert!(tables::$t == spec::$t, stringify!($t)); )* };
    }
    same!(CDEF_DIRECTIONS CDEF_PRI_TAPS CDEF_SEC_TAPS CDEF_UV_DIR COS128_LOOKUP DIV_TABLE
        DR_INTRA_DERIVATIVE II_WEIGHTS_1D INTRA_EDGE_KERNEL INTRA_FILTER_TAPS OBMC_MASK_2
        OBMC_MASK_4 OBMC_MASK_8 OBMC_MASK_16 OBMC_MASK_32 SGR_PARAMS SM_WEIGHTS_TX_4X4
        SM_WEIGHTS_TX_8X8 SM_WEIGHTS_TX_16X16 SM_WEIGHTS_TX_32X32 SM_WEIGHTS_TX_64X64
        SUBPEL_FILTERS TRANSFORM_ROW_SHIFT UPSCALE_FILTER WARPED_FILTERS);
}

/// The commands are uploaded as bytes, and read by code another compiler
/// made: sizes to the byte, no padding.
#[test]
fn commands_have_the_sizes_of_their_fields() {
    use kernels::*;
    assert_eq!(size_of::<Piece>(), 8);
    assert_eq!(size_of::<Pred>(), 12);
    assert_eq!(size_of::<Warp>(), 40);
    assert_eq!(size_of::<Inter>(), 8 + 24 + 4 + 4 + 8);
    assert_eq!(size_of::<Overlap>(), 8 + 12);
    assert_eq!(size_of::<Intra>(), 4 + 4 + 4 + 4 + 4 + 4 + 8);
    assert_eq!(size_of::<Tx>(), 16);
    assert_eq!(size_of::<Add>(), 12);
    assert_eq!(size_of::<Edge>(), 8);
    assert_eq!(size_of::<Restore>(), 8 + 8 + 4 + 24);
    assert_eq!(size_of::<Reference>(), 24 + 12 * 3 + 12);
    let pointers = 5 * 3 + 20;
    assert_eq!(
        size_of::<Picture>(),
        pointers * 8 + 8 * size_of::<Reference>() + (8 * 3 + 8 + 32) * 4
    );
}

/// A device that fails after so many calls, and counts them.
pub(super) struct Failing(
    pub(super) HostDevice,
    pub(super) u32,
    pub(super) std::sync::Arc<AtomicU32>,
);

impl Failing {
    fn count(&mut self) -> DeviceResult<()> {
        if self.1 == 0 {
            return Err(DeviceError("it broke".into()));
        }
        self.1 -= 1;
        self.2.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Device for Failing {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        self.count()?;
        self.0.alloc(len)
    }
    fn free(&mut self, buf: Buf) {
        self.0.free(buf);
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.count()?;
        self.0.upload(dst, offset, data)
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.count()?;
        self.0.fill(dst, offset, len, value)
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.count()?;
        self.0.download(src, offset, out)
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        self.count()?;
        self.0.read(src, offset, len)
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        self.count()?;
        self.0.take(read, out)
    }
    fn run(&mut self, kernel: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.count()?;
        self.0.run(kernel, params, first, count)
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.count()?;
        self.0.finish()
    }
}

/// Whichever call fails, the unit gives the device's error, so does every
/// unit after it, frames before it were right, and another device works.
#[test]
fn a_device_that_fails_is_an_error_from_then_on() {
    let units = vector("av1-1-b8-01-size-66x66.ivf");
    let mut plain = Decoder::new();
    let want: Vec<_> = units.iter().map(|u| plain.decode_all(u).unwrap()).collect();
    // How many calls decoding them all takes: every one fails once.
    let made = std::sync::Arc::new(AtomicU32::new(0));
    let mut dec = Decoder::new();
    dec.set_device(Box::new(Failing(
        HostDevice::new(1),
        u32::MAX,
        made.clone(),
    )));
    for (u, want) in units.iter().zip(&want) {
        assert!(dec.decode_all(u).unwrap() == *want, "other frames");
    }
    let calls = made.load(Ordering::Relaxed);
    assert!(calls > 25, "{calls}");
    for conceal in [false, true] {
        for n in 0..=calls {
            let mut dec = Decoder::new();
            dec.set_concealment(conceal);
            dec.set_device(Box::new(Failing(HostDevice::new(1), n, made.clone())));
            let mut failed = false;
            for (u, want) in units.iter().zip(&want) {
                match dec.decode_all(u) {
                    Ok(f) => {
                        assert!(!failed, "a frame after the device failed");
                        assert!(f == *want, "other frames");
                    }
                    Err(Error::Device(_)) => failed = true,
                    Err(e) => panic!("{e}"),
                }
            }
            assert_eq!(failed, n < calls, "call {n}");
            dec.set_device(Box::new(HostDevice::new(1)));
            assert!(
                dec.decode_all(&units[0]).unwrap() == want[0],
                "other frames"
            );
        }
    }
}

/// Units cut and garbled: the same errors, the same frames withheld or
/// concealed as without a device.
#[test]
fn damage_is_met_as_without_a_device() {
    let mut coverage = Coverage::new();
    for name in [
        "av1-1-b8-01-size-226x226.ivf",
        "av1-1-b10-00-quantizer-10.ivf",
        "av1-1-b8-24-monochrome.ivf",
        "av1-1-b8-23-film_grain-50.ivf",
    ] {
        let units = vector(name);
        for (k, seed) in [(0, 7u32), (1, 5), (3, 11), (4, 3)] {
            let k = k % units.len();
            for cut in [false, true] {
                let mut bad = units.clone();
                let u = &mut bad[k];
                let n = u.len();
                if cut {
                    u.truncate(n - n / seed as usize);
                } else {
                    for i in 0..4 {
                        let at = n / 3 + i * n / 7 + seed as usize;
                        u[at.min(n - 1)] ^= 0x55;
                    }
                }
                for conceal in [false, true] {
                    let name = format!("{name}, unit {k} damaged");
                    same(&name, &bad, |d| d.set_concealment(conceal), &mut coverage);
                }
            }
        }
    }
}

#[test]
fn tile_lists_are_refused() {
    let mut dec = device(1);
    let units = vector("av1-1-b8-01-size-66x66.ivf");
    dec.decode_all(&units[0]).unwrap();
    // OBU_TILE_LIST, with a size and four bytes.
    let r = dec.decode_all(&[8 << 3 | 2, 4, 0, 0, 0, 0]);
    assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
}

#[cfg(feature = "encoder")]
mod encoded {
    use super::*;
    use crate::encoder::{self, Config, Encoder, Tools};
    use crate::frame::ChromaFormat;

    /// Frames of a natural stream in another size, depth and format, taken
    /// a few samples apart so that they move.
    fn natural(n: usize, w: u32, h: u32, bit_depth: u32, chroma: ChromaFormat) -> Vec<Frame> {
        let mut dec = Decoder::new();
        dec.set_apply_grain(false);
        let src: Vec<Frame> = vector("av1-1-b8-23-film_grain-50.ivf")
            .iter()
            .flat_map(|u| dec.decode_all(u).unwrap())
            .take(n)
            .collect();
        let (sx, sy) = chroma.shifts();
        src.iter()
            .map(|s| {
                let mut f = Frame::new(w, h, bit_depth, chroma);
                for p in 0..chroma.num_planes() {
                    let pl = f.planes[p];
                    for y in 0..pl.height {
                        for x in 0..pl.width {
                            let (x1, y1) = match p {
                                0 => (x + 20, y + 30),
                                _ => (((x << sx) >> 1) + 10, ((y << sy) >> 1) + 15),
                            };
                            let from = s.planes[p];
                            let v = s.sample(p, x1 % from.width, y1 % from.height);
                            f.set_sample(p, x, y, v << (bit_depth - 8));
                        }
                    }
                }
                f
            })
            .collect()
    }

    /// Text-like glyphs that repeat, for palettes and block copies.
    fn screen(n: u32, w: u32, h: u32, chroma: ChromaFormat) -> Vec<Frame> {
        (0..n)
            .map(|t| {
                let mut f = Frame::new(w, h, 8, chroma);
                for p in 0..chroma.num_planes() {
                    let pl = f.planes[p];
                    for y in 0..pl.height {
                        for x in 0..pl.width {
                            let (line, row) = ((y + t) / 10, (y + t) % 10);
                            let (cell, col) = (x / 6, x % 6);
                            let word = (line * 7 + cell / 4).wrapping_mul(2654435761) >> 30;
                            let glyph = (word * 3 + cell % 4).wrapping_mul(0x9E37_79B9);
                            let on = cell % 4 != 3
                                && row < 7
                                && col < 5
                                && glyph.wrapping_shr(row * 5 + col) & 1 == 1;
                            let v = if on { 30 } else { 220 - 30 * p as u16 };
                            f.set_sample(p, x, y, v);
                        }
                    }
                }
                f
            })
            .collect()
    }

    fn encode(cfg: Config, frames: &[Frame]) -> Vec<Vec<u8>> {
        let mut enc = Encoder::new(cfg);
        let mut units = Vec::new();
        for f in frames {
            let u = enc.encode(f).unwrap();
            if !u.is_empty() {
                units.push(u);
            }
        }
        while let Some(u) = enc.flush().unwrap() {
            units.push(u);
        }
        units
    }

    fn config(frames: &[Frame], speed: u32, quantizer: u32) -> Config {
        let f = &frames[0];
        let mut c = Config::new(f.width, f.height);
        c.bit_depth = f.bit_depth;
        c.chroma = f.chroma;
        c.quantizer = quantizer;
        c.speed = if cfg!(debug_assertions) { 8 } else { speed };
        c.tools = Tools::for_speed(c.speed);
        c.altref = 3;
        c
    }

    const FORMATS: [(ChromaFormat, u32); 7] = [
        (ChromaFormat::Yuv420, 8),
        (ChromaFormat::Yuv420, 10),
        (ChromaFormat::Yuv444, 8),
        (ChromaFormat::Yuv422, 10),
        (ChromaFormat::Yuv420, 12),
        (ChromaFormat::Yuv444, 12),
        (ChromaFormat::Mono, 8),
    ];

    /// Every format, at sizes that are not whole blocks, coarse, fine and
    /// lossless.
    #[test]
    fn every_format_and_odd_sizes() {
        let mut coverage = Coverage::new();
        let sizes = [
            (90, 66),
            (65, 33),
            (130, 70),
            (17, 41),
            (8, 8),
            (31, 100),
            (72, 24),
        ];
        for (i, (chroma, depth)) in FORMATS.into_iter().enumerate() {
            for (k, q) in [0, 40, 150].into_iter().enumerate() {
                let (w, h) = sizes[(i + k) % sizes.len()];
                let src = natural(4, w, h, depth, chroma);
                let mut cfg = config(&src, 5, q);
                cfg.tools.filter_intra = true;
                cfg.tools.partition_4x4 = true;
                cfg.tools.full_tx_set = true;
                let units = encode(cfg, &src);
                let name = format!("{chroma:?} {depth}-bit {w}x{h} q{q}");
                same(&name, &units, |_| {}, &mut coverage);
            }
        }
        let kinds = (0..8).map(|m| format!("intra mode {m}"));
        let kinds = kinds.chain((0..4).map(|t| format!("tx type {t}")));
        let kinds = kinds.chain(["lossless", "edge filtered", "edge upsampled"].map(String::from));
        covers(&coverage, kinds);
    }

    /// How much there is to launch: a frame of nothing but inter blocks is
    /// one round, whatever its size, and a picture of any kind takes far
    /// fewer launches than it has blocks.
    #[test]
    fn launches() {
        let src = natural(8, 350, 280, 8, ChromaFormat::Yuv420);
        for key in [1, 240] {
            let mut cfg = config(&src, 6, 110);
            cfg.keyframe_interval = key;
            let units = encode(cfg, &src);
            let mut dec = device(2);
            let mut before = dec.device_stats().unwrap();
            for u in &units {
                dec.decode_all(u).unwrap();
                let s = dec.device_stats().unwrap();
                let n = s.frames - before.frames;
                println!(
                    "key {key}: {n} frames, {} launches, {} levels, {} items, {} up, {} down",
                    s.launches - before.launches,
                    s.levels - before.levels,
                    s.items - before.items,
                    s.uploaded - before.uploaded,
                    s.downloaded - before.downloaded
                );
                assert!(s.launches - before.launches <= 3 * (s.levels - before.levels) + 9 * n);
                before = s;
            }
        }
    }

    /// What a 1080p stream costs, printed: launches, bytes, and the time the
    /// kernels take on the host next to the software decoder's.
    #[test]
    #[ignore = "a measurement"]
    fn cost_at_1080p() {
        let src = natural(8, 1920, 1080, 8, ChromaFormat::Yuv420);
        for quantizer in [60, 140] {
            let units = encode(config(&src, 6, quantizer), &src);
            let bytes: usize = units.iter().map(Vec::len).sum();
            let time = |mut dec: Decoder| {
                let mut stats = vec![];
                let start = std::time::Instant::now();
                for u in &units {
                    dec.decode_all(u).unwrap();
                    stats.extend(dec.device_stats());
                }
                (start.elapsed(), stats)
            };
            let (software, _) = time(Decoder::new());
            println!("quantizer {quantizer}: {bytes} bytes, software, 1 thread: {software:?}");
            for threads in [1, 8] {
                let (host, stats) = time(device(threads));
                println!("  on the host, {threads} threads: {host:?}");
                let mut before = crate::gpu::Stats::default();
                for s in stats.iter().filter(|_| threads == 1) {
                    println!(
                        "  {} frames, {} launches, {} levels, {} items, {} kB up, {} kB down",
                        s.frames - before.frames,
                        s.launches - before.launches,
                        s.levels - before.levels,
                        s.items - before.items,
                        (s.uploaded - before.uploaded) / 1000,
                        (s.downloaded - before.downloaded) / 1000
                    );
                    before = *s;
                }
            }
        }
    }

    /// Every inter tool, searched and forced, in every format.
    #[test]
    fn inter_tools() {
        let mut coverage = Coverage::new();
        for (chroma, depth) in FORMATS {
            let src = natural(5, 90, 66, depth, chroma);
            for force in 0..=encoder::FORCE_WEDGE_INTERINTRA {
                let mut cfg = config(&src, 4, 100);
                let t = &mut cfg.tools;
                t.switchable_filter = true;
                t.dual_filter = true;
                t.obmc = true;
                t.warped_motion = true;
                t.global_motion = true;
                t.masked_compound = true;
                t.jnt_comp = true;
                t.interintra = true;
                t.force_inter_tool = force;
                let units = encode(cfg, &src);
                let name = format!("{chroma:?} {depth}-bit, tool {force}");
                same(&name, &units, |_| {}, &mut coverage);
            }
        }
        let kinds = (0..7).map(|k| format!("inter kind {k}"));
        covers(
            &coverage,
            kinds.chain(["warp", "overlaps"].map(String::from)),
        );
    }

    /// References of other sizes than the frame's: the inter frames of a
    /// stream after the key frame of another. What the frames then hold is
    /// nothing anybody coded, and their tiles may fail; it is the same
    /// nothing with a device and without.
    #[test]
    fn scaled_references() {
        let mut coverage = Coverage::new();
        let sizes = [
            (180, 130),
            (90, 66),
            (46, 34),
            (12, 10),
            (100, 100),
            (91, 65),
        ];
        for (i, (chroma, depth)) in FORMATS.into_iter().enumerate() {
            for (k, (w, h)) in sizes.into_iter().enumerate() {
                let src = natural(6, 90, 66, depth, chroma);
                let mut cfg = config(&src, 5, 100);
                cfg.altref = 0;
                let t = &mut cfg.tools;
                t.switchable_filter = true;
                t.obmc = true;
                t.masked_compound = true;
                t.interintra = true;
                t.force_inter_tool = ((i + k) % 10) as u8;
                let inter = encode(cfg, &src);
                let other = natural(1, w, h, depth, chroma);
                let mut units = encode(config(&other, 6, 60), &other);
                units.extend_from_slice(&inter[1..]);
                // The sequence header the inter frames are of.
                let at = inter[0].windows(1).position(|b| (b[0] >> 3) & 15 == 1);
                let at = at.expect("a sequence header");
                let len = 2 + inter[0][at + 1] as usize;
                let header = &inter[0][at..at + len];
                let mut first = units[1][..2].to_vec();
                assert_eq!(first, [2 << 3 | 2, 0], "a temporal delimiter");
                first.extend_from_slice(header);
                first.extend_from_slice(&units[1][2..]);
                units[1] = first;
                let name = format!("{chroma:?} {depth}-bit after {w}x{h}");
                same(&name, &units, |d| d.set_concealment(true), &mut coverage);
            }
        }
        covers(&coverage, ["scaled reference".to_string()]);
    }

    /// Palettes and intra block copy, key frames and inter frames; tiles;
    /// larger pictures, with restoration.
    #[test]
    fn screen_content_tiles_and_restoration() {
        let mut coverage = Coverage::new();
        for chroma in [ChromaFormat::Yuv420, ChromaFormat::Yuv444] {
            for intrabc in [false, true] {
                let src = screen(3, 160, 96, chroma);
                let mut cfg = config(&src, 5, 80);
                cfg.tools.palette = true;
                cfg.tools.intrabc = intrabc;
                cfg.keyframe_interval = 2;
                let units = encode(cfg, &src);
                let name = format!("screen {chroma:?}, copies {intrabc}");
                same(&name, &units, |_| {}, &mut coverage);
            }
        }
        for depth in [8, 10] {
            let src = natural(4, 200, 180, depth, ChromaFormat::Yuv420);
            let mut cfg = config(&src, 5, 120);
            cfg.tile_cols_log2 = 1;
            cfg.tools.restoration = true;
            cfg.tools.restoration_thorough = true;
            cfg.tools.cdef = true;
            let units = encode(cfg, &src);
            same(&format!("tiles {depth}"), &units, |_| {}, &mut coverage);
            // And a tile that fails among them.
            let mut bad = units;
            for k in [0, 2] {
                let n = bad[k].len();
                bad[k][n / 4] ^= 0x5A;
                bad[k].truncate(n - n / 5);
            }
            let set = |d: &mut Decoder| d.set_concealment(true);
            same(&format!("bad tiles {depth}"), &bad, set, &mut coverage);
        }
        let kinds = (0..2).map(|k| format!("restore kind {k}"));
        let more = ["intra mode 8", "intrabc", "tiles 2"].map(String::from);
        covers(&coverage, kinds.chain(more));
    }
}
