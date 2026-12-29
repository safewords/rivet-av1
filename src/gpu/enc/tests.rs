//! The encoder on the host's device: every stream decodes, with the
//! software decoder, to exactly what the kernels reconstructed.

use super::super::device::{Buf, Device, DeviceResult, HostDevice, Kernel, Read};
use super::{host, kernels};
use crate::{ChromaFormat, Config, Decoder, Encoder, Frame};

/// A small generator of numbers (xorshift).
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n.max(1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Content {
    Flat,
    Noise,
    /// Texture that moves, by parts of a sample, with a second layer over
    /// it that moves the other way.
    Moving,
    /// The same with a cut in the middle.
    Cut,
    /// Rectangles and lines of few colours.
    Screen,
}

/// Frame `t` of a clip.
pub(super) fn picture(cfg: &Config, content: Content, t: usize, seed: u64) -> Frame {
    let mut f = Frame::new(cfg.width, cfg.height, cfg.bit_depth, cfg.chroma_format());
    let max = (1i64 << cfg.bit_depth) - 1;
    let shift = cfg.bit_depth - 8;
    let mut rng = Rng(seed | 1);
    let scene = if content == Content::Cut && t >= 5 {
        7
    } else {
        0
    };
    // A smooth field of waves, sampled at eighths.
    let wave = |x: f64, y: f64, k: f64| -> f64 {
        ((x * 0.11 + k).sin() * (y * 0.07 - k).cos() * 40.0)
            + ((x * 0.31 - y * 0.23 + k * 2.0).sin() * 22.0)
            + ((x * 0.05 + y * 0.041).sin() * 35.0)
    };
    for p in 0..f.planes.len() {
        let pl = f.planes[p];
        let (sx, sy) = if p == 0 {
            (0, 0)
        } else {
            cfg.chroma_format().shifts()
        };
        for y in 0..pl.height {
            for x in 0..pl.width {
                let (lx, ly) = (f64::from(x << sx), f64::from(y << sy));
                let v = match content {
                    Content::Flat => 90 + 20 * p as i64,
                    Content::Noise => rng.below(256) as i64,
                    Content::Moving | Content::Cut => {
                        let tt = t as f64;
                        let k = f64::from(scene) + p as f64 * 0.7;
                        let front = (lx - 40.0 - 3.0 * tt).hypot(ly - 30.0 - tt) < 22.0;
                        let v = if front {
                            wave(lx * 1.7 - 5.1 * tt, ly * 1.7 - 1.7 * tt, k + 3.0)
                        } else {
                            wave(lx + 1.25 * tt, ly - 0.5 * tt, k)
                        };
                        let grain = rng.below(5) as i64 - 2;
                        128 + v as i64 + grain
                    }
                    Content::Screen => {
                        let (x, y) = (lx as usize + 2 * (t / 3), ly as usize);
                        let cell = (x / 24 + y / 16 * 7) % 5;
                        let line = x % 24 == 0 || y % 16 == 3 || (x + y) % 40 == 0;
                        if line { 20 } else { 60 + 40 * cell as i64 }
                    }
                };
                f.set_sample(p, x, y, (v.clamp(0, 255) << shift).min(max) as u16);
            }
        }
    }
    f
}

/// Encodes a clip and gives each temporal unit with its reconstruction.
pub(super) fn encode(
    cfg: &Config,
    device: Box<dyn Device>,
    frames: &[Frame],
) -> crate::Result<Vec<(Vec<u8>, Frame)>> {
    let mut e = Encoder::with_device(cfg.clone(), device)?;
    let mut out = Vec::new();
    let mut got = |e: &Encoder, tu: Vec<u8>| {
        out.push((tu, e.reconstruction().expect("a reconstruction").clone()));
    };
    for f in frames {
        let tu = e.encode(f)?;
        if !tu.is_empty() {
            got(&e, tu);
        }
    }
    while let Some(tu) = e.flush()? {
        got(&e, tu);
    }
    assert_eq!(out.len(), frames.len(), "a unit a frame");
    Ok(out)
}

pub(super) fn psnr(a: &Frame, b: &Frame) -> f64 {
    let pl = a.planes[0];
    let mut s = 0f64;
    for y in 0..pl.height {
        for x in 0..pl.width {
            s += (f64::from(a.sample(0, x, y)) - f64::from(b.sample(0, x, y))).powi(2);
        }
    }
    let max = f64::from((1u32 << a.bit_depth) - 1);
    10.0 * (max * max * f64::from(pl.width * pl.height) / s.max(1e-9)).log10()
}

/// Encodes, decodes in software and compares sample for sample.
pub(super) fn check(cfg: &Config, content: Content, n: usize, seed: u64) -> (usize, f64) {
    let frames: Vec<Frame> = (0..n)
        .map(|t| picture(cfg, content, t, seed + t as u64))
        .collect();
    let units = encode(cfg, Box::new(HostDevice::new(4)), &frames).expect("encodes");
    let mut d = Decoder::new();
    d.set_strict(true);
    let (mut bytes, mut quality) = (0, 0.0);
    for (i, (tu, recon)) in units.iter().enumerate() {
        let shown = d
            .decode(tu)
            .expect("a stream that decodes")
            .expect("a frame");
        for p in 0..shown.planes.len() {
            if shown.plane(p) != recon.plane(p) {
                let pl = shown.planes[p];
                let at = (0..pl.width * pl.height)
                    .map(|k| (k % pl.width, k / pl.width))
                    .find(|&(x, y)| shown.sample(p, x, y) != recon.sample(p, x, y));
                panic!("{content:?} frame {i} plane {p} differs first at {at:?}: {cfg:?}");
            }
        }
        bytes += tu.len();
        quality += psnr(&frames[i], recon);
    }
    (bytes, quality / n as f64)
}

pub(super) fn config(w: u32, h: u32, q: u32) -> Config {
    let mut c = Config::new(w, h);
    c.quantizer = q;
    c
}

#[test]
fn key_frames_decode_to_the_reconstruction() {
    for content in [
        Content::Flat,
        Content::Moving,
        Content::Noise,
        Content::Screen,
    ] {
        for (w, h, q) in [(128, 64, 100), (197, 131, 40), (16, 16, 160)] {
            let mut c = config(w, h, q);
            c.keyframe_interval = 1;
            let r = check(&c, content, 2, 1);
            eprintln!("{content:?} {w}x{h} q{q}: {} bytes, {:.2} dB", r.0, r.1);
        }
    }
}

#[test]
fn groups_decode_to_the_reconstruction() {
    for content in [
        Content::Moving,
        Content::Flat,
        Content::Cut,
        Content::Noise,
        Content::Screen,
    ] {
        for (w, h, q) in [(192, 128, 100), (197, 131, 40)] {
            let c = config(w, h, q);
            let r = check(&c, content, 12, 1);
            eprintln!("{content:?} {w}x{h} q{q}: {} bytes, {:.2} dB", r.0, r.1);
        }
    }
}

/// The parameters are uploaded as bytes, and read by code another compiler
/// made: sizes to the byte, no padding.
#[test]
fn parameters_have_the_sizes_of_their_fields() {
    use super::kernels::*;
    use std::mem::size_of;
    assert_eq!(size_of::<Cand>(), 8 + 7 + 1 + 2 + 2 + 4);
    assert_eq!(size_of::<TxOut>(), 12);
    assert_eq!(size_of::<TxInfo>(), 28 + 28);
    assert_eq!(size_of::<Fixed>(), 8 * 56 + WEIGHTS * 4 + 2 * SCANS * 2);
    let coef = 2 * (42 * 4 + 21 * 4 + 4 * 4 + 12 + 20 + 2 + 2);
    assert_eq!(size_of::<CoefCosts>(), coef);
    let bits = 13 + 13 * 14 + 7 + 4 * 3 + 2 * 4;
    assert_eq!(size_of::<Costs>(), 8 * coef + 4 * bits);
    assert_eq!(size_of::<State>(), 4 * (1 + 2 * CDEF_SETS + 6));
    let pointers =
        3 + 2 + 2 + 5 * REFS as usize + 3 + 3 * 3 + 2 + 2 + 2 + 3 + 3 + 1 + 2 + 5 + 3 + 6;
    let words = 3 + 1 + 6 + 2 + 6 + 4 + 3 + 2 + 2 + 3 + 3 + 2 + 3 + 6;
    assert_eq!(
        size_of::<EncPicture>(),
        2 * size_of::<super::super::kernels::Picture>() + 8 * pointers + 4 * words
    );
}

/// The sum of the absolute values of the 8x8 Hadamard transform of `d`:
/// eight times what an orthonormal one's is.
fn hadamard8(d: &mut [i32; 64]) -> u32 {
    hadamard(d, 4)
}

/// The sum of the absolute values of the Hadamard transforms of `d`: of
/// all of it with `half` 4, of each 4x4 with 2.
fn hadamard(d: &mut [i32; 64], first: usize) -> u32 {
    let mut pass = 0;
    while pass < 2 {
        let (step, along) = if pass == 0 { (1, 8) } else { (8, 1) };
        let mut l = 0;
        while l < 8 {
            let mut half = first;
            while half > 0 {
                let mut i = 0;
                while i < 8 {
                    if i & half == 0 {
                        let (a, b) = (
                            (l * along + i * step) & 63,
                            (l * along + (i + half) * step) & 63,
                        );
                        let (x, y) = (d[a], d[b]);
                        d[a] = x + y;
                        d[b] = x - y;
                    }
                    i += 1;
                }
                half >>= 1;
            }
            l += 1;
        }
        pass += 1;
    }
    let mut s = 0;
    for v in d.iter() {
        s += v.unsigned_abs();
    }
    s
}

/// The transform done in registers is the one done in an array, to the
/// largest differences of 10 bits.
#[test]
fn the_two_hadamard_transforms_agree() {
    let mut rng = Rng(5);
    for t in 0..2000 {
        let mut d: [i32; 64] = std::array::from_fn(|_| match t % 3 {
            0 => rng.below(2047) as i32 - 1023,
            1 => 1023 - 2046 * rng.below(2) as i32,
            _ => rng.below(9) as i32 - 4,
        });
        let rows = std::array::from_fn(|j| kernels::pairs(|i| d[j * 8 + i as usize]));
        assert_eq!(kernels::satd4(rows), hadamard(&mut d.clone(), 2));
        assert_eq!(kernels::satd(rows), hadamard8(&mut d));
    }
}

/// Every kernel there is, once, by the names the device looks them up by.
#[test]
fn kernels_have_names_of_their_own() {
    let mut names: Vec<_> = host::ALL.iter().map(|k| k.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), host::ALL.len());
    assert!(names.iter().all(|n| n.starts_with("av1_enc_")));
}

/// The kernels' own statement of when an intra edge is filtered and when
/// it is upsampled is the decoder's.
#[test]
fn edges_are_filtered_as_the_decoder_does() {
    use crate::decoder::predict::{intra_edge_filter_strength, intra_edge_upsample};
    for (w, h) in [
        (4, 4),
        (4, 8),
        (8, 8),
        (8, 16),
        (16, 16),
        (16, 32),
        (32, 32),
        (64, 64),
    ] {
        for smooth in [false, true] {
            for delta in -180..=180 {
                assert_eq!(
                    kernels::edge_strength(w + h, smooth, delta) as usize,
                    intra_edge_filter_strength(w, h, smooth, delta),
                    "{w}x{h} {smooth} {delta}"
                );
                assert_eq!(
                    kernels::edge_upsampled(w + h, smooth, delta),
                    intra_edge_upsample(w, h, smooth, delta),
                    "{w}x{h} {smooth} {delta}"
                );
            }
        }
    }
}

/// Every setting that is honoured, at random: sizes, depths, formats,
/// quantisers, tiles, groups, key frames, rate control.
pub(super) fn random(rng: &mut Rng) -> (Config, Content, usize) {
    let mut size = || match rng.below(4) {
        0 => 16 + rng.below(40) as u32,
        _ => 16 + rng.below(240) as u32,
    };
    let mut c = Config::new(size(), size());
    c.bit_depth = [8, 10][rng.below(2) as usize];
    c.chroma = [
        ChromaFormat::Yuv420,
        ChromaFormat::Yuv422,
        ChromaFormat::Yuv444,
    ][[0, 0, 0, 1, 2][rng.below(5) as usize]];
    c.monochrome = rng.below(8) == 0;
    c.quantizer = 1 + rng.below(255) as u32;
    c.keyframe_interval = [1, 3, 7, 30, 0][rng.below(5) as usize];
    c.tile_cols_log2 = rng.below(3) as u32;
    c.threads = 1 + rng.below(3) as usize;
    c.altref = [0, 4, 8, 16][rng.below(4) as usize];
    c.search_range = rng.below(120) as i32;
    c.frame_ids = rng.below(4) == 0;
    c.tools.chroma_weight = [rng.below(9) as u8, rng.below(9) as u8];
    if rng.below(4) == 0 {
        c.loop_filter = Some(rng.below(64) as u32);
    }
    if rng.below(4) == 0 {
        c.target_bits_per_frame = Some(200 + rng.below(40000));
    }
    let content = [
        Content::Flat,
        Content::Noise,
        Content::Moving,
        Content::Moving,
        Content::Cut,
        Content::Screen,
    ][rng.below(6) as usize];
    (c, content, 1 + rng.below(18) as usize)
}

#[test]
fn random_settings_decode_to_the_reconstruction() {
    // (`AV1_ENC_SEEDS=first..last` for others, or more.)
    let seeds = std::env::var("AV1_ENC_SEEDS").ok().and_then(|v| {
        let (a, b) = v.split_once("..")?;
        Some(a.parse().ok()?..b.parse().ok()?)
    });
    let few = if cfg!(debug_assertions) {
        1..7u64
    } else {
        1..41
    };
    for seed in seeds.unwrap_or(few) {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        rng.next();
        let (c, content, n) = random(&mut rng);
        let r = std::panic::catch_unwind(|| check(&c, content, n, seed));
        assert!(r.is_ok(), "seed {seed}: {content:?} {n} frames, {c:?}");
    }
}

/// A picture too large for one tile, and for one row of them.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in a debug build")]
fn a_large_picture_has_the_tiles_it_must() {
    let mut c = config(4096, 2320, 180);
    c.altref = 0;
    c.threads = 4;
    check(&c, Content::Moving, 2, 1);
}

/// The same bytes from one thread and from several, the host's and the
/// writer's; and whether or not the reconstruction is brought back.
#[test]
fn threads_do_not_change_the_stream() {
    let mut c = config(300, 140, 90);
    c.tile_cols_log2 = 2;
    for target in [None, Some(6000)] {
        c.target_bits_per_frame = target;
        let frames: Vec<Frame> = (0..13)
            .map(|t| picture(&c, Content::Moving, t, 3))
            .collect();
        let run = |threads: usize, host: usize, keep: bool| {
            let mut c = c.clone();
            c.threads = threads;
            let mut e = Encoder::with_device(c, Box::new(HostDevice::new(host))).unwrap();
            e.keep_reconstruction(keep);
            let mut out: Vec<Vec<u8>> = frames.iter().map(|f| e.encode(f).unwrap()).collect();
            while let Some(u) = e.flush().unwrap() {
                assert_eq!(e.reconstruction().is_some(), keep);
                out.push(u);
            }
            out
        };
        let one = run(1, 1, true);
        assert!(one == run(4, 1, true), "not the same stream");
        assert!(one == run(1, 5, true), "not the same stream");
        assert!(one == run(3, 3, false), "not the same stream");
    }
}

/// Clips of any length come out whole and in order, no more than a group
/// and a few frames late, with the key frames where they were asked for;
/// and the same from a frame as from its samples.
#[test]
fn a_clip_of_any_length_comes_out_in_order() {
    for (n, altref, forced, threads) in [
        (1, 16, None, 1),
        (2, 16, None, 4),
        (5, 4, Some(3), 1),
        (21, 16, Some(9), 4),
        (38, 16, None, 4),
        (19, 8, Some(16), 1),
    ] {
        let mut c = config(64, 48, 90);
        c.altref = altref;
        c.keyframe_interval = 30;
        c.threads = threads;
        let frames: Vec<Frame> = (0..n).map(|t| picture(&c, Content::Moving, t, 5)).collect();
        let run = |samples: bool| {
            let mut e = Encoder::with_device(c.clone(), Box::new(HostDevice::new(2))).unwrap();
            let mut d = Decoder::new();
            d.set_strict(true);
            let mut out = Vec::new();
            let mut got = |e: &Encoder, tu: Vec<u8>| {
                let i = out.len();
                let key = i % 30 == 0 || forced == Some(i);
                assert!(
                    !key || e.last_was_keyframe(),
                    "{n} frames: {i} is no key frame"
                );
                let shown = d.decode(&tu).unwrap().expect("a frame");
                let q = psnr(&frames[i], &shown);
                assert!(q > 35.0, "{n} frames: {q:.1} dB at {i}");
                out.push(tu);
                i + 1
            };
            let mut came = 0;
            for (i, f) in frames.iter().enumerate() {
                if forced == Some(i) {
                    e.force_keyframe();
                }
                let tu = if samples {
                    assert!(e.encode_samples(&packed(f)[1..]).is_err());
                    e.encode_samples(&packed(f)).unwrap()
                } else {
                    e.encode(f).unwrap()
                };
                if !tu.is_empty() {
                    came = got(&e, tu);
                }
                let late = i + 1 - came;
                assert!(late <= 2 * altref as usize + 8, "{n} frames: {late} late");
            }
            while let Some(tu) = e.flush().unwrap() {
                came = got(&e, tu);
            }
            assert_eq!(came, n);
            out
        };
        assert!(run(false) == run(true), "{n} frames");
    }
}

/// A frame's samples, a byte each in 8 bits.
fn packed(f: &Frame) -> Vec<u8> {
    let mut out = Vec::new();
    for (p, pl) in f.planes.iter().enumerate() {
        for y in 0..pl.height {
            for x in 0..pl.width {
                let v = f.sample(p, x, y).to_le_bytes();
                out.extend_from_slice(&v[..if f.bit_depth > 8 { 2 } else { 1 }]);
            }
        }
    }
    out
}

/// Whichever call fails, the frame gives the device's error, and so does
/// everything after it.
#[test]
fn a_device_that_fails_is_an_error_from_then_on() {
    use super::super::tests::Failing;
    use std::sync::atomic::{AtomicU32, Ordering};
    let mut c = config(40, 24, 120);
    c.keyframe_interval = 7;
    // (With rate control frames are coded again too: every fifth call of
    // those, which are many.)
    for (target, step) in [(None, 1), (Some(900), 5)] {
        c.target_bits_per_frame = target;
        let frames: Vec<Frame> = (0..9).map(|t| picture(&c, Content::Moving, t, 3)).collect();
        let made = std::sync::Arc::new(AtomicU32::new(0));
        let failing = |n| Box::new(Failing(HostDevice::new(1), n, made.clone()));
        encode(&c, failing(u32::MAX), &frames).unwrap();
        let calls = made.load(Ordering::Relaxed);
        assert!(calls > 500, "{calls}");
        for n in (0..calls).step_by(step) {
            let mut e = Encoder::with_device(c.clone(), failing(n)).unwrap();
            let mut failed = false;
            let mut said = |r: crate::Result<()>| match r {
                Ok(()) => assert!(!failed, "call {n}: work after the device failed"),
                Err(crate::Error::Device(_)) => failed = true,
                Err(e) => panic!("call {n}: {e}"),
            };
            for f in &frames {
                said(e.encode(f).map(drop));
            }
            for _ in 0..12 {
                said(e.flush().map(drop));
            }
            assert!(failed, "call {n} failed and nothing said so");
        }
    }
}

#[test]
fn what_cannot_be_done_is_said_at_once() {
    type Set<'a> = &'a dyn Fn(&mut Config);
    let new = |f: &dyn Fn(&mut Config)| {
        let mut c = config(64, 64, 100);
        f(&mut c);
        match Encoder::with_device(c, Box::new(HostDevice::new(1))) {
            Ok(_) => String::new(),
            Err(e) => e.to_string(),
        }
    };
    let cases: [(&str, Set); 7] = [
        ("film_grain", &|c| c.film_grain = true),
        ("quantizer", &|c| c.quantizer = 0),
        ("bit_depth", &|c| c.bit_depth = 12),
        ("tools.aq", &|c| c.tools.aq = true),
        ("tools.force_inter_tool", &|c| c.tools.force_inter_tool = 1),
        ("width", &|c| c.width = 15),
        ("height", &|c| c.height = 8),
    ];
    for (name, set) in cases {
        let said = new(set);
        assert!(said.contains(name), "{name}: {said:?}");
    }
    assert_eq!(new(&|_| ()), "");
}

/// The kernels search as well as they did: what a stage that finds nothing
/// costs is bytes and quality, not a stream that does not decode.
#[test]
fn the_searches_find_what_they_should() {
    let run = |name: &str, c: &Config, content: Content, n: usize, most: usize, least: f64| {
        let (bytes, quality) = check(c, content, n, 9);
        eprintln!("{name}: {bytes} bytes, {quality:.2} dB");
        assert!(bytes <= most, "{name}: {bytes} bytes, not {most}");
        assert!(quality >= least, "{name}: {quality:.2} dB, not {least}");
    };
    let c = config(206, 146, 100);
    run("group", &c, Content::Moving, 9, 9200, 42.58);
    let mut low = c.clone();
    low.altref = 0;
    run("low delay", &low, Content::Moving, 6, 7150, 42.39);
    let mut key = c.clone();
    key.keyframe_interval = 1;
    run("intra", &key, Content::Moving, 2, 10130, 43.69);
    run("screen", &key, Content::Screen, 1, 13570, 49.0);
}

/// A device that says how long it was at work, so that what is left is the
/// CPU's.
struct Timed(HostDevice, std::sync::Arc<std::sync::atomic::AtomicU64>);

impl Timed {
    fn time<T>(&mut self, f: impl FnOnce(&mut HostDevice) -> T) -> T {
        let start = std::time::Instant::now();
        let r = f(&mut self.0);
        let ns = start.elapsed().as_nanos() as u64;
        self.1.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        r
    }
}

impl Device for Timed {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        self.time(|d| d.alloc(len))
    }
    fn free(&mut self, buf: Buf) {
        self.time(|d| d.free(buf));
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.time(|d| d.upload(dst, offset, data))
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.time(|d| d.fill(dst, offset, len, value))
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.time(|d| d.download(src, offset, out))
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        self.time(|d| d.read(src, offset, len))
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        self.time(|d| d.take(read, out))
    }
    fn run(&mut self, kernel: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.time(|d| d.run(kernel, params, first, count))
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.time(|d| d.finish())
    }
}

/// What docs/gpu-encode.md says a 1080p picture takes.
#[test]
#[ignore = "a measurement"]
fn cost_at_1080p() {
    use std::sync::atomic::{AtomicU64, Ordering};
    for (content, q) in [
        (Content::Moving, 100),
        (Content::Moving, 160),
        (Content::Noise, 160),
        (Content::Screen, 100),
    ] {
        for (kind, interval, n) in [("intra", 1, 2), ("group", 100, 9)] {
            let mut c = config(1920, 1080, q);
            c.keyframe_interval = interval;
            let frames: Vec<Frame> = (0..n).map(|t| picture(&c, content, t, 5)).collect();
            let work = std::sync::Arc::new(AtomicU64::new(0));
            let device = Box::new(Timed(HostDevice::new(8), work.clone()));
            let mut e = Encoder::with_device(c.clone(), device).unwrap();
            e.keep_reconstruction(false);
            let run = |e: &mut Encoder| {
                let start = std::time::Instant::now();
                let mut bytes = 0;
                for f in &frames {
                    bytes += e.encode(f).unwrap().len();
                }
                while let Some(u) = e.flush().unwrap() {
                    bytes += u.len();
                }
                (start.elapsed().as_secs_f64() * 1e3 / n as f64, bytes / n)
            };
            let (all, bytes) = run(&mut e);
            let s = e.device_stats().unwrap();
            let device = work.load(Ordering::Relaxed) as f64 / 1e6 / n as f64;
            let pictures = s.frames as f64;
            println!(
                "{content:?} q{q} {kind}: {bytes} bytes; a picture: {:.0} launches, {:.1} M items, \
                 {:.2} MB up, {:.2} MB down; the CPU {:.1} ms, the kernels here {device:.0} ms",
                s.launches as f64 / pictures,
                s.items as f64 / pictures / 1e6,
                s.uploaded as f64 / pictures / 1e6,
                s.downloaded as f64 / pictures / 1e6,
                all - device,
            );
            for speed in [10, crate::Config::new(16, 16).speed] {
                let mut c = c.clone();
                c.speed = speed;
                c.tools = crate::Tools::for_speed(speed);
                let (ms, bytes) = run(&mut Encoder::new(c));
                println!("  software, speed {speed}, one thread: {ms:.0} ms, {bytes} bytes");
            }
        }
    }
}

/// The average bitrate comes out as it was asked for, in groups and
/// without them.
#[test]
fn the_bitrate_is_what_was_asked_for() {
    let frames = if cfg!(debug_assertions) { 25 } else { 81 };
    for (altref, target) in [(16, 3000), (16, 12000), (0, 6000)] {
        let mut c = config(256, 144, 100);
        c.altref = altref;
        c.target_bits_per_frame = Some(target);
        c.keyframe_interval = 40;
        let (bytes, quality) = check(&c, Content::Moving, frames, 2);
        let got = bytes as f64 * 8.0 / frames as f64;
        eprintln!("altref {altref}: {got:.0} bits a frame of {target}, {quality:.2} dB");
        assert!((0.85..1.1).contains(&(got / target as f64)) || frames < 80);
    }
}

/// A device whose copies out have a word changed now and then.
struct Lying(HostDevice, Rng);

impl Lying {
    fn change(&mut self, out: &mut [u8]) {
        if self.1.below(3) == 0 && !out.is_empty() {
            // (More often than not where a picture's words begin.)
            let within = [out.len(), 64, 1024][self.1.below(3) as usize].min(out.len());
            let at = self.1.below(within as u64) as usize;
            out[at] = self.1.below(256) as u8;
        }
    }
}

impl Device for Lying {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        self.0.alloc(len)
    }
    fn free(&mut self, buf: Buf) {
        self.0.free(buf);
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.0.upload(dst, offset, data)
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.0.fill(dst, offset, len, value)
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.0.download(src, offset, out)?;
        self.change(out);
        Ok(())
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        self.0.read(src, offset, len)
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        self.0.take(read, out)?;
        self.change(out);
        Ok(())
    }
    fn run(&mut self, kernel: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.0.run(kernel, params, first, count)
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.0.finish()
    }
}

/// What comes back from a device is not trusted: whatever it says, there
/// is a stream or an error, and no panic.
#[test]
fn a_device_that_lies_is_not_believed() {
    let mut refused = 0;
    let runs = if cfg!(debug_assertions) { 40 } else { 400 };
    for seed in 1..=runs {
        let mut c = config(72, 40, 60 + seed as u32 % 120);
        c.keyframe_interval = 4;
        c.chroma = [ChromaFormat::Yuv420, ChromaFormat::Yuv444][seed as usize % 2];
        let frames: Vec<Frame> = (0..5)
            .map(|t| picture(&c, Content::Moving, t, seed))
            .collect();
        let device = Box::new(Lying(HostDevice::new(1), Rng(seed)));
        match encode(&c, device, &frames) {
            Ok(_) => {}
            Err(crate::Error::Device(_)) => refused += 1,
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    assert!(refused > runs / 4, "{refused} of {runs}");
}
