//! The driver: a frame's commands uploaded, its kernels launched, its
//! planes in the device's memory from one frame to the next.

use std::sync::{Arc, Mutex};

use super::Stats;
use super::device::{Buf, Device, DeviceError, DeviceResult, Kernel, bytes_of};
use super::kernels::{
    self as k, INTER_DIFF, NO_RESIDUAL, Picture, Piece, RESTORE_COPY, RESTORE_PIECE, RESTORE_SGR,
    Reference, Restore, UPSCALE_H, UPSCALE_W,
};
use super::lower::{Leveled, Lowered};
use crate::consts::{MI_SIZE, RESTORE_NONE, RESTORE_SGRPROJ, round2};
use crate::decoder::FrameCtx;
use crate::decoder::postfilter;
use crate::decoder::state::{FrameBuf, Pool, RefData};

/// The kernels, with their bodies on the host.
mod host {
    use super::{Kernel, k};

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
        };
    }
    k::av1_kernels!(statics,);
}

/// Buffers nothing uses any more, on their way back to the driver.
type Returned = Arc<Mutex<Vec<Buf>>>;

/// A decoded frame in the device's memory: its planes, 16 bits a sample.
pub(crate) struct DeviceFrame {
    planes: Vec<Plane>,
    /// The encoder's: luma at half and a quarter of its size.
    #[cfg_attr(not(feature = "encoder"), allow(dead_code))]
    small: Vec<Plane>,
    returned: Returned,
}

/// What the encoder's driver (`super::enc`) does with a [`Gpu`].
#[cfg(feature = "encoder")]
mod encoding {
    use super::{Buf, DeviceFrame, DeviceResult, Gpu, Plane};
    use crate::gpu::device::Read;

    impl DeviceFrame {
        pub(crate) fn planes(&self) -> &[Plane] {
            &self.planes
        }

        pub(crate) fn small(&self) -> &[Plane] {
            &self.small
        }
    }

    impl Plane {
        pub(crate) fn buf(&self) -> Buf {
            self.buf
        }
    }

    impl Gpu {
        pub(crate) fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
            self.device.get().alloc(len)
        }

        /// Gives back memory: what is launched may still use it.
        pub(crate) fn free(&mut self, buf: Buf) {
            self.device.get().free(buf);
        }

        /// Sets the first `len` bytes.
        pub(crate) fn fill(&mut self, dst: Buf, len: usize, v: u8) -> DeviceResult<()> {
            self.device.get().fill(dst, 0, len, v)
        }

        pub(crate) fn read(&mut self, src: Buf, len: usize) -> DeviceResult<Read> {
            self.device.get().read(src, 0, len)
        }

        pub(crate) fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
            self.stats.downloaded += out.len() as u64;
            self.device.get().take(read, out)
        }

        pub(crate) fn download(&mut self, src: Buf, out: &mut [u8]) -> DeviceResult<()> {
            self.download_at(src, 0, out)
        }

        pub(crate) fn download_at(
            &mut self,
            src: Buf,
            offset: usize,
            out: &mut [u8],
        ) -> DeviceResult<()> {
            self.stats.downloaded += out.len() as u64;
            self.device.get().download(src, offset, out)
        }

        pub(crate) fn frame_of(&self, planes: Vec<Plane>, small: Vec<Plane>) -> DeviceFrame {
            DeviceFrame {
                planes,
                small,
                returned: self.returned.clone(),
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Plane {
    buf: Buf,
    pub(crate) stride: usize,
    pub(crate) rows: usize,
}

impl Plane {
    pub(crate) fn at(&self) -> *mut u16 {
        self.buf.ptr as usize as *mut u16
    }
}

impl Drop for DeviceFrame {
    fn drop(&mut self) {
        let mut r = self.returned.lock().unwrap_or_else(|e| e.into_inner());
        r.extend(self.planes.iter().chain(&self.small).map(|p| p.buf));
    }
}

/// A device only ever reached through `&mut`, so that the decoder that has
/// it is still `Sync`.
struct Exclusive(Box<dyn Device>);

// SAFETY: a shared reference gives access to nothing.
unsafe impl Sync for Exclusive {}

impl Exclusive {
    fn get(&mut self) -> &mut dyn Device {
        &mut *self.0
    }
}

/// A buffer that grows to what is asked of it.
#[derive(Default)]
struct Scratch(Buf);

/// How many buffers of planes wait for the frames after, at most: what a
/// frame of three planes takes is up to four copies of each.
const SPARE: usize = 24;

/// A device and what the decoder keeps in its memory.
pub(crate) struct Gpu {
    device: Exclusive,
    /// The first failure: nothing is asked of the device after it.
    failed: Option<DeviceError>,
    spare: Vec<Buf>,
    returned: Returned,
    /// The wedge masks (`lower::wedges`), there from the first frame.
    wedges: Scratch,
    commands: Scratch,
    params: Scratch,
    residual: Scratch,
    masks: Scratch,
    /// The commands of a frame, as they are uploaded.
    arena: Vec<u8>,
    /// The memory of tiles' commands, for the tiles to come.
    // Boxed, as a tile's decoder takes it and puts it back for every block.
    #[allow(clippy::vec_box)]
    pub(crate) lowered: Vec<Box<Lowered>>,
    pub(crate) stats: Stats,
    #[cfg(test)]
    pub(crate) coverage: std::collections::BTreeMap<String, u64>,
    /// `CurrFrame` as the next frame starts with it.
    #[cfg(test)]
    pub(crate) preset: Option<FrameBuf>,
}

/// An array among the uploaded ones: where it starts in the arena.
#[derive(Clone, Copy)]
struct Array(usize);

impl Array {
    fn at<T>(self, commands: Buf) -> *const T {
        (commands.ptr as usize + self.0) as *const T
    }
}

/// Starts an array in the arena.
fn array(arena: &mut Vec<u8>) -> Array {
    arena.resize(arena.len().next_multiple_of(16), 0);
    Array(arena.len())
}

/// Appends commands to the array started last.
fn put<T: Copy>(arena: &mut Vec<u8>, v: &[T]) {
    // SAFETY: the types put here are the kernels' commands and integers,
    // which have no padding (a test holds their sizes to it).
    arena.extend_from_slice(unsafe { bytes_of(v) });
}

/// The items of every tile in the order of their levels, `ranges[ level ]`
/// the first of each (and the end after the last).
fn by_level(lists: &[&[Leveled]]) -> (Vec<Piece>, Vec<u32>) {
    let levels = lists
        .iter()
        .flat_map(|l| l.iter())
        .map(|i| i.level as usize + 1)
        .max()
        .unwrap_or(0);
    let mut ranges = vec![0u32; levels + 1];
    for i in lists.iter().flat_map(|l| l.iter()) {
        ranges[i.level as usize + 1] += 1;
    }
    for l in 0..levels {
        ranges[l + 1] += ranges[l];
    }
    let mut next = ranges.clone();
    let mut items = vec![Piece::default(); ranges[levels] as usize];
    for i in lists.iter().flat_map(|l| l.iter()) {
        let n = &mut next[i.level as usize];
        items[*n as usize] = i.piece;
        *n += 1;
    }
    (items, ranges)
}

impl Lowered {
    /// Makes the tile's indices the frame's, after `b`, what the tiles
    /// before it left, and counts it to `b`.
    fn rebase(&mut self, b: &mut Bases) {
        let first = b.is_zero();
        if !first {
            let shift = |items: &mut Vec<Leveled>, by: u32| {
                for i in items {
                    i.piece.cmd += by;
                }
            };
            shift(&mut self.inter_items, b.inters);
            shift(&mut self.intra_items, b.intras);
            shift(&mut self.add_items, b.adds);
            for i in &mut self.masked_items {
                i.cmd += b.inters;
            }
            for i in self.row_items.iter_mut().chain(&mut self.column_items) {
                i.cmd += b.txs;
            }
            for c in &mut self.inters {
                c.first_overlap += b.overlaps;
                if c.kind == INTER_DIFF {
                    c.mask += b.masks;
                }
                for p in c.preds.iter_mut().filter(|p| p.warped != 0) {
                    p.x += b.warps as i32;
                }
            }
            for c in &mut self.intras {
                c.data += b.data;
                if c.residual != NO_RESIDUAL {
                    c.residual += b.residual;
                }
            }
            for c in &mut self.txs {
                c.coef += b.coefs;
                c.residual += b.residual;
            }
            for c in &mut self.adds {
                c.residual += b.residual;
            }
        }
        b.inters += self.inters.len() as u32;
        b.intras += self.intras.len() as u32;
        b.adds += self.adds.len() as u32;
        b.txs += self.txs.len() as u32;
        b.warps += self.warps.len() as u32;
        b.overlaps += self.overlaps.len() as u32;
        b.data += self.data.len() as u32;
        b.coefs += self.coefs.len() as u32;
        b.residual += self.residual;
        b.masks += self.masks;
    }
}

/// How much of each array the tiles so far take.
#[derive(Default, PartialEq)]
struct Bases {
    inters: u32,
    intras: u32,
    adds: u32,
    txs: u32,
    warps: u32,
    overlaps: u32,
    data: u32,
    coefs: u32,
    residual: u32,
    masks: u32,
}

impl Bases {
    fn is_zero(&self) -> bool {
        *self == Bases::default()
    }
}

impl Gpu {
    pub(crate) fn new(device: Box<dyn Device>) -> Self {
        Gpu {
            device: Exclusive(device),
            failed: None,
            spare: Vec::new(),
            returned: Arc::default(),
            wedges: Scratch::default(),
            commands: Scratch::default(),
            params: Scratch::default(),
            residual: Scratch::default(),
            masks: Scratch::default(),
            arena: Vec::new(),
            lowered: Vec::new(),
            stats: Stats::default(),
            #[cfg(test)]
            coverage: std::collections::BTreeMap::new(),
            #[cfg(test)]
            preset: None,
        }
    }

    /// Whether the device still works.
    pub(crate) fn check(&self) -> DeviceResult<()> {
        self.failed.clone().map_or(Ok(()), Err)
    }

    /// Runs `what` unless the device has failed, and keeps its failure.
    pub(super) fn guarded<T>(
        &mut self,
        what: impl FnOnce(&mut Self) -> DeviceResult<T>,
    ) -> DeviceResult<T> {
        self.check()?;
        let r = what(self);
        if let Err(e) = &r {
            self.failed = Some(e.clone());
        }
        r
    }

    pub(super) fn plane(&mut self, stride: usize, rows: usize) -> DeviceResult<Plane> {
        let len = stride * rows * 2;
        let mut returned = self.returned.lock().unwrap_or_else(|e| e.into_inner());
        self.spare.append(&mut returned);
        drop(returned);
        let buf = if let Some(i) = self.spare.iter().rposition(|b| b.len == len) {
            self.spare.swap_remove(i)
        } else {
            // A size not seen lately: the oldest make room.
            while self.spare.len() > SPARE {
                let b = self.spare.remove(0);
                self.device.get().free(b);
            }
            self.device.get().alloc(len)?
        };
        Ok(Plane { buf, stride, rows })
    }

    /// Planes as `like`'s.
    fn planes(&mut self, like: &[Plane]) -> DeviceResult<Vec<Plane>> {
        like.iter().map(|p| self.plane(p.stride, p.rows)).collect()
    }

    fn grow(&mut self, which: fn(&mut Self) -> &mut Scratch, len: usize) -> DeviceResult<Buf> {
        let have = which(self).0;
        if have.len >= len {
            return Ok(have);
        }
        if have.len != 0 {
            self.device.get().free(have);
            which(self).0 = Buf::default();
        }
        let b = self
            .device
            .get()
            .alloc(len.next_power_of_two().max(1 << 12))?;
        which(self).0 = b;
        Ok(b)
    }

    pub(super) fn upload(&mut self, dst: Buf, data: &[u8]) -> DeviceResult<()> {
        self.upload_at(dst, 0, data)
    }

    pub(super) fn upload_at(&mut self, dst: Buf, at: usize, data: &[u8]) -> DeviceResult<()> {
        self.stats.uploaded += data.len() as u64;
        self.device.get().upload(dst, at, data)
    }

    pub(super) fn launch(
        &mut self,
        kernel: &Kernel,
        params: Buf,
        first: u32,
        count: u32,
    ) -> DeviceResult<()> {
        if count == 0 {
            return Ok(());
        }
        self.stats.launches += 1;
        self.stats.items += u64::from(count);
        #[cfg(test)]
        {
            *self.coverage.entry(kernel.name.into()).or_default() += u64::from(count);
        }
        self.device.get().run(kernel, params, first, count)
    }

    /// `r`'s planes on the device, sent there if they are not (a frame
    /// decoded before the device was set, or concealed).
    fn resident<'a>(&mut self, r: &'a RefData) -> DeviceResult<&'a DeviceFrame> {
        if let Some(d) = r.device.get() {
            return Ok(d);
        }
        let Some(frame) = r.frame.get() else {
            return Err(DeviceError("a reference frame that was lost".into()));
        };
        let d = self.send(frame)?;
        Ok(r.device.get_or_init(|| Arc::new(d)))
    }

    /// A frame of host memory, on the device.
    fn send(&mut self, frame: &FrameBuf) -> DeviceResult<DeviceFrame> {
        let mut planes = Vec::new();
        for p in &frame.planes {
            let d = self.plane(p.stride, p.h)?;
            // SAFETY: samples have no padding.
            let bytes = unsafe { bytes_of(p.data.as_slice()) };
            self.upload(d.buf, bytes)?;
            planes.push(d);
        }
        Ok(DeviceFrame {
            planes,
            small: Vec::new(),
            returned: self.returned.clone(),
        })
    }

    /// Makes sure `data.frame` holds the frame's samples, downloading them.
    pub(crate) fn fetch(&mut self, data: &RefData, pool: &Pool) -> DeviceResult<()> {
        if data.frame.get().is_some() {
            return Ok(());
        }
        self.guarded(|g| {
            let Some(d) = data.device.get() else {
                return Err(DeviceError("a frame that was lost".into()));
            };
            let frame = g.receive(d, pool)?;
            let _ = data.frame.set(frame);
            Ok(())
        })
    }

    pub(crate) fn receive(&mut self, d: &DeviceFrame, pool: &Pool) -> DeviceResult<FrameBuf> {
        let mut frame = FrameBuf::default();
        for p in &d.planes {
            let mut b = pool.scratch(p.stride, p.rows);
            let v = &mut b.data[0..p.stride * p.rows];
            // SAFETY: a sample is any two bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), v.len() * 2) };
            self.device.get().download(p.buf, 0, bytes)?;
            self.stats.downloaded += bytes.len() as u64;
            frame.planes.push(b);
        }
        Ok(frame)
    }

    /// Reconstructs and filters the frame whose tiles are lowered:
    /// `LrFrame`, on its way in the device's memory.
    pub(crate) fn run(&mut self, f: &mut FrameCtx, damaged: bool) -> DeviceResult<DeviceFrame> {
        self.guarded(|g| {
            let mut tiles = std::mem::take(&mut f.lowered);
            let r = g.frame(f, &mut tiles, damaged);
            // Their memory is the next frame's; a frame of many tiles
            // leaves some.
            g.lowered.extend(tiles);
            g.lowered.truncate(16);
            r
        })
    }

    /// A concealed frame: [`Gpu::run`]'s, with `fill` done to it on the
    /// host after `source`, what it is filled from, is there too.
    pub(crate) fn run_filled(
        &mut self,
        f: &mut FrameCtx,
        source: Option<&RefData>,
        fill: impl FnOnce(&FrameCtx, &mut FrameBuf),
    ) -> DeviceResult<(DeviceFrame, FrameBuf)> {
        let d = self.run(f, true)?;
        let pool = f.pool.clone();
        if let Some(s) = source {
            self.fetch(s, &pool)?;
        }
        self.guarded(|g| {
            let mut frame = g.receive(&d, &pool)?;
            fill(f, &mut frame);
            Ok((g.send(&frame)?, frame))
        })
    }

    fn frame(
        &mut self,
        f: &FrameCtx,
        tiles: &mut [Box<Lowered>],
        damaged: bool,
    ) -> DeviceResult<DeviceFrame> {
        let np = f.num_planes;
        let h = &f.hdr;
        // The planes, of the software decoder's sizes.
        let aw = (f.mi_cols * MI_SIZE + 127) & !127;
        let ah = (f.mi_rows * MI_SIZE + 127) & !127;
        let mut cur = Vec::new();
        for p in 0..np {
            let (sx, sy) = f.plane_ss(p);
            cur.push(self.plane((aw >> sx) + 32, (ah >> sy) + 32)?);
        }
        let mut used = cur.clone();
        if damaged || h.allow_intrabc {
            // Samples nothing predicts may be read: filtered into their
            // neighbours, or by a block vector no valid stream has. The
            // software decoder's are zeros.
            for p in &cur {
                self.device.get().fill(p.buf, 0, p.buf.len, 0)?;
            }
        }

        #[cfg(test)]
        if let Some(preset) = self.preset.take() {
            for (p, from) in cur.iter().zip(&preset.planes) {
                // SAFETY: samples have no padding.
                self.upload(p.buf, unsafe { bytes_of(from.data.as_slice()) })?;
            }
        }

        // The commands of the tiles.
        let mut bases = Bases::default();
        for t in tiles.iter_mut() {
            t.rebase(&mut bases);
        }
        let mut arena = std::mem::take(&mut self.arena);
        arena.clear();
        macro_rules! all {
            ($field:ident) => {{
                let a = array(&mut arena);
                for t in tiles.iter() {
                    put(&mut arena, &t.$field);
                }
                a
            }};
        }
        let inters = all!(inters);
        let warps = all!(warps);
        let overlaps = all!(overlaps);
        let intras = all!(intras);
        let data = all!(data);
        let txs = all!(txs);
        let row_items = all!(row_items);
        let column_items = all!(column_items);
        let coefs = all!(coefs);
        let adds = all!(adds);
        let count = |n: fn(&Lowered) -> usize| tiles.iter().map(|t| n(t)).sum::<usize>() as u32;
        let rows = count(|t| t.row_items.len());
        let columns = count(|t| t.column_items.len());
        let masked = count(|t| t.masked_items.len());
        macro_rules! leveled {
            ($field:ident) => {{
                let lists: Vec<&[Leveled]> = tiles.iter().map(|t| &t.$field[..]).collect();
                let (items, ranges) = by_level(&lists);
                let a = array(&mut arena);
                put(&mut arena, &items);
                (a, ranges)
            }};
        }
        let (intra_items, intra_levels) = leveled!(intra_items);
        let (add_items, add_levels) = leveled!(add_items);
        let (inter_items, inter_levels) = leveled!(inter_items);
        // The inter items end with the ones that read a mask.
        for t in tiles.iter() {
            put(&mut arena, &t.masked_items);
        }

        // The post-filters'.
        let filtered = h.loop_filter_level[0] != 0 || h.loop_filter_level[1] != 0;
        let (edges, passes) = if filtered {
            postfilter::edges(f)
        } else {
            Default::default()
        };
        let edge_array = array(&mut arena);
        put(&mut arena, &edges);
        let cdef_applies = postfilter::cdef_applies(f);
        let cdef_idx = array(&mut arena);
        let cdef_cols = f.mi_cols.div_ceil(2);
        let cdef_items = cdef_cols * f.mi_rows.div_ceil(2);
        if cdef_applies {
            postfilter::cdef_indices(f, &mut arena);
        }
        let (restores, pieces) = restorations(f);
        let restore_array = array(&mut arena);
        put(&mut arena, &restores);
        let restore_items = array(&mut arena);
        put(&mut arena, &pieces);

        // The planes each filter leaves, the ones before it where there is
        // none.
        let mut out = |g: &mut Self, like: &[Plane]| -> DeviceResult<Vec<Plane>> {
            let v = g.planes(like)?;
            used.extend_from_slice(&v);
            Ok(v)
        };
        let cdef = if cdef_applies {
            out(self, &cur)?
        } else {
            cur.clone()
        };
        let restored = |p: usize| h.uses_lr && h.frame_restoration_type[p] != RESTORE_NONE;
        let any_restored = (0..np).any(restored);
        let (mut up_cur, mut up_cdef) = (cur.clone(), cdef.clone());
        let twice = h.use_superres && any_restored && cdef_applies;
        if h.use_superres {
            let like: Vec<Plane> = cur
                .iter()
                .enumerate()
                .map(|(p, c)| Plane {
                    stride: round2(h.upscaled_width as i32, f.plane_ss(p).0 as u32) as usize + 32,
                    ..*c
                })
                .collect();
            up_cdef = out(self, &like)?;
            up_cur = if twice {
                out(self, &like)?
            } else {
                up_cdef.clone()
            };
        }
        let mut lr = up_cdef.clone();
        for (p, l) in lr.iter_mut().enumerate() {
            if restored(p) {
                *l = out(self, &[*l])?[0];
            }
        }

        // The parameters.
        if self.wedges.0.len == 0 {
            let w = super::lower::wedges();
            let b = self.grow(|g| &mut g.wedges, w.len())?;
            self.upload(b, &w)?;
        }
        let residual = self.grow(|g| &mut g.residual, bases.residual as usize * 4)?;
        let masks = self.grow(|g| &mut g.masks, bases.masks as usize)?;
        let commands = self.grow(|g| &mut g.commands, arena.len())?;
        self.upload(commands, &arena)?;
        self.arena = arena;
        let mut refs = [Reference {
            planes: [std::ptr::null(); 3],
            stride: [0; 3],
            last_x: [0; 3],
            last_y: [0; 3],
            step_x: 1024,
            step_y: 1024,
            pad: 0,
        }; 8];
        for p in 0..np {
            let (sx, sy) = f.plane_ss(p);
            let r = &mut refs[7];
            r.planes[p] = cur[p].at();
            r.stride[p] = cur[p].stride as u32;
            r.last_x[p] = ((f.mi_cols * MI_SIZE) >> sx) as i32 - 1;
            r.last_y[p] = ((f.mi_rows * MI_SIZE) >> sy) as i32 - 1;
        }
        if !h.frame_is_intra {
            for (i, r) in refs[..7].iter_mut().enumerate() {
                let Some(from) = &f.refs[h.ref_frame_idx[i]] else {
                    continue;
                };
                let d = self.resident(from)?;
                let (w, hh) = (from.upscaled_width as i32, from.frame_height as i32);
                let (_, _, step_x, step_y) = f.scale_mv(0, w, hh, 0, 0, [0; 2]);
                (r.step_x, r.step_y) = (step_x as i32, step_y as i32);
                for (p, plane) in d.planes.iter().enumerate() {
                    let (sx, sy) = f.plane_ss(p);
                    r.planes[p] = plane.at();
                    r.stride[p] = plane.stride as u32;
                    r.last_x[p] = ((w + sx as i32) >> sx) - 1;
                    r.last_y[p] = ((hh + sy as i32) >> sy) - 1;
                }
            }
        }
        let addresses = |v: &[Plane]| -> [*mut u16; 3] {
            std::array::from_fn(|p| v.get(p).map_or(std::ptr::null_mut(), Plane::at))
        };
        let each = |n: &dyn Fn(usize) -> u32| -> [u32; 3] {
            std::array::from_fn(|p| if p < np { n(p) } else { 0 })
        };
        let scale = |p: usize| {
            if h.use_superres && p < np {
                let (step, start) = postfilter::upscale_steps(f, p);
                (step as i32, start as i32)
            } else {
                (0, 0)
            }
        };
        let picture = [Picture {
            cur: addresses(&cur),
            cdef: addresses(&cdef),
            up_cur: addresses(&up_cur),
            up_cdef: addresses(&up_cdef),
            lr: addresses(&lr),
            refs,
            inters: inters.at(commands),
            inter_items: inter_items.at(commands),
            warps: warps.at(commands),
            overlaps: overlaps.at(commands),
            wedges: self.wedges.0.ptr as usize as *const u8,
            masks: masks.ptr as usize as *mut u8,
            intras: intras.at(commands),
            intra_items: intra_items.at(commands),
            data: data.at(commands),
            txs: txs.at(commands),
            row_items: row_items.at(commands),
            column_items: column_items.at(commands),
            coefs: coefs.at(commands),
            residual: residual.ptr as usize as *mut i32,
            adds: adds.at(commands),
            add_items: add_items.at(commands),
            edges: edge_array.at(commands),
            cdef_idx: cdef_idx.at(commands),
            restores: restore_array.at(commands),
            restore_items: restore_items.at(commands),
            stride: each(&|p| cur[p].stride as u32),
            up_stride: each(&|p| up_cdef[p].stride as u32),
            mi_w: each(&|p| ((f.mi_cols * MI_SIZE) >> f.plane_ss(p).0) as u32),
            mi_h: each(&|p| ((f.mi_rows * MI_SIZE) >> f.plane_ss(p).1) as u32),
            up_w: each(&|p| round2(h.upscaled_width as i32, f.plane_ss(p).0 as u32) as u32),
            up_h: each(&|p| round2(h.frame_height as i32, f.plane_ss(p).1 as u32) as u32),
            up_step: std::array::from_fn(|p| scale(p).0),
            up_start: std::array::from_fn(|p| scale(p).1),
            bit_depth: f.bit_depth,
            ssx: f.ssx as u32,
            ssy: f.ssy as u32,
            num_planes: np as u32,
            sharpness: h.loop_filter_sharpness,
            cdef_damping: h.cdef_damping,
            cdef_cols: cdef_cols as u32,
            upscale_cur: u32::from(twice),
            cdef_strengths: [
                h.cdef_y_pri_strength,
                h.cdef_y_sec_strength,
                h.cdef_uv_pri_strength,
                h.cdef_uv_sec_strength,
            ],
        }];
        let params = self.grow(|g| &mut g.params, size_of::<Picture>())?;
        // SAFETY: a `Picture` has no padding.
        self.upload(params, unsafe { bytes_of(&picture) })?;

        // The launches.
        self.launch(&host::av1_tx_rows, params, 0, rows)?;
        self.launch(&host::av1_tx_columns, params, 0, columns)?;
        let levels = [&intra_levels, &inter_levels, &add_levels]
            .iter()
            .map(|r| r.len() - 1)
            .max()
            .unwrap_or(0);
        let range = |r: &[u32], l: usize| match r.get(l + 1) {
            Some(end) => (r[l], end - r[l]),
            None => (0, 0),
        };
        for l in 0..levels {
            let (first, n) = range(&intra_levels, l);
            self.launch(&host::av1_intra, params, first, n)?;
            let (first, n) = range(&inter_levels, l);
            self.launch(&host::av1_inter, params, first, n)?;
            if l == 0 {
                let after = *inter_levels.last().unwrap_or(&0);
                self.launch(&host::av1_inter, params, after, masked)?;
            }
            let (first, n) = range(&add_levels, l);
            self.launch(&host::av1_add, params, first, n)?;
        }
        self.launch(&host::av1_deblock, params, 0, passes[0])?;
        self.launch(&host::av1_deblock, params, passes[0], passes[1])?;
        if cdef_applies {
            self.launch(&host::av1_cdef, params, 0, cdef_items as u32)?;
        }
        if h.use_superres {
            let n = (0..np)
                .map(|p| {
                    picture[0].up_w[p].div_ceil(UPSCALE_W) * picture[0].up_h[p].div_ceil(UPSCALE_H)
                })
                .sum();
            self.launch(&host::av1_upscale, params, 0, n)?;
        }
        self.launch(&host::av1_restore, params, 0, pieces.len() as u32)?;
        self.stats.frames += 1;
        self.stats.levels += levels as u64;
        #[cfg(test)]
        self.cover(f, tiles, &edges, &restores);

        // What the frame is not made of is free for the next: its launches
        // come after these.
        used.retain(|u| lr.iter().all(|l| l.buf != u.buf));
        self.spare.extend(used.iter().map(|u| u.buf));
        Ok(DeviceFrame {
            planes: lr,
            small: Vec::new(),
            returned: self.returned.clone(),
        })
    }

    /// Counts what kinds of commands a frame had, for the tests to know
    /// what they tested.
    #[cfg(test)]
    fn cover(&mut self, f: &FrameCtx, tiles: &[Box<Lowered>], edges: &[k::Edge], lr: &[Restore]) {
        let mut hit = |what: String| *self.coverage.entry(what).or_default() += 1;
        for t in tiles {
            for c in &t.inters {
                hit(format!("inter kind {}", c.kind));
                if c.overlaps > 0 {
                    hit("overlaps".into());
                }
                for p in c.preds {
                    if p.warped != 0 {
                        hit("warp".into());
                    } else if p.slot == 7 {
                        hit("intrabc".into());
                    }
                }
            }
            for c in &t.intras {
                hit(format!("intra mode {}", c.mode));
                if c.flags & (k::UPSAMPLE_ABOVE | k::UPSAMPLE_LEFT) != 0 {
                    hit("edge upsampled".into());
                }
                if c.strength_above | c.strength_left != 0 {
                    hit("edge filtered".into());
                }
            }
            for c in &t.txs {
                hit(format!("tx size {}", c.tx_sz));
                hit(format!("tx type {}", c.tx_type));
                if c.lossless != 0 {
                    hit("lossless".into());
                }
            }
        }
        for e in edges {
            hit(format!(
                "edge size {} plane {}",
                e.size,
                u8::from(e.plane > 0)
            ));
        }
        for r in lr {
            hit(format!("restore kind {}", r.kind));
        }
        if f.hdr.use_superres {
            hit("superres".into());
        }
        if (1..8).any(|r| f.is_scaled(r)) && !f.hdr.frame_is_intra {
            hit("scaled reference".into());
        }
        hit(format!("tiles {}", tiles.len().min(2)));
    }
}

/// The loop restoration of the frame (7.17): a command for each unit's
/// part of each stripe, and their pieces.
fn restorations(f: &FrameCtx) -> (Vec<Restore>, Vec<Piece>) {
    let (mut units, mut items) = (Vec::new(), Vec::new());
    if !f.hdr.uses_lr {
        return (units, items);
    }
    let stripes = (f.hdr.frame_height as usize + 8).div_ceil(64);
    for plane in 0..f.num_planes {
        if f.hdr.frame_restoration_type[plane] == RESTORE_NONE {
            continue;
        }
        let lp = &f.lr[plane];
        for s in 0..stripes {
            let Some((start, end, y0, y1, row)) = postfilter::lr_stripe(f, plane, s) else {
                continue;
            };
            for uc in 0..lp.unit_cols {
                let (x0, x1) = postfilter::lr_unit_cols(f, plane, uc);
                if x1 < x0 {
                    continue;
                }
                let i = row * lp.unit_cols + uc;
                let mut u = Restore {
                    x: x0 as u16,
                    y: y0 as u16,
                    w: (x1 - x0 + 1) as u16,
                    h: (y1 - y0 + 1) as u16,
                    start,
                    end,
                    plane: plane as u8,
                    kind: RESTORE_COPY,
                    ..Default::default()
                };
                match lp.lr_type[i] {
                    crate::consts::RESTORE_WIENER => {
                        u.kind = k::RESTORE_WIENER;
                        u.v[..3].copy_from_slice(&lp.wiener[i][0]);
                        u.v[3..].copy_from_slice(&lp.wiener[i][1]);
                    }
                    RESTORE_SGRPROJ => {
                        u.kind = RESTORE_SGR;
                        u.set = lp.sgr_set[i];
                        u.v[..2].copy_from_slice(&lp.sgr_xqd[i]);
                    }
                    _ => {}
                }
                let cmd = units.len() as u32;
                for y in 0..u32::from(u.h).div_ceil(RESTORE_PIECE) as u16 {
                    for x in 0..u32::from(u.w).div_ceil(RESTORE_PIECE) as u16 {
                        items.push(Piece { cmd, x, y });
                    }
                }
                units.push(u);
            }
        }
    }
    (units, items)
}
