//! Encoding on a device (`gpu::enc`): the pictures planned and queued, and
//! what the device decided written down.
//!
//! The software encoder's groups, references, quantisers and rate control
//! are used as they are; what is searched for each block, there, is here
//! read from [`Decisions`]. The tile walker writes it, as it writes the
//! software encoder's choices, with every sample left out
//! ([`Pass::Write`]).
//!
//! Pictures are queued in coding order without waiting for the ones before
//! to be written, up to [`DEPTH`] of them, so the state that says which
//! picture is in which slot runs ahead of the decoder's (`Encoder::dec`),
//! which has the header state as of the last picture whose writing began,
//! and the CDFs of those whose writing ended. [`Encoder::prepare_picture`]
//! works from the first, [`Encoder::start`] from the second.

use std::collections::VecDeque;
use std::sync::Arc;

use super::{
    BitReader, Config, Encoder, Error, Frame, FrameHeader, FrameParams, NUM_REF_FRAMES, REDO_RULES,
    Result, Role, TileDecoder, Tools, cdef, code_tile, frame_obu, gop, lookahead, luma_dc_delta,
    packed, ratio, rc, rd_lambda, tile,
};
use crate::cdf::CdfContext;
use crate::consts::{
    BWDREF_FRAME, CLASS0_SIZE, COMP_NEWMV_CTXS, DCT_DCT, GLOBALMV, INTRA_FRAME, LAST_FRAME,
    NEAREST_NEARESTMV, NEARESTMV, NEARMV, NEW_NEWMV, NEWMV, NONE, PARTITION_NONE, PARTITION_SPLIT,
    block_width,
};
use crate::decoder::FrameCtx;
use crate::decoder::record::Pass;
use crate::decoder::residual::scan_for;
use crate::decoder::state::{FrameBuf, RefData};
use crate::decoder::tile::{Plan, get_mode, has_nearmv};
use crate::gpu::device::{Buf, Device};
use crate::gpu::enc::kernels::{KIND_COMPOUND, KIND_INTRA};
use crate::gpu::enc::{
    Block, Decisions, EncGpu, INTER_ROUNDS, Job, Launched, Shape, Source, costs,
};
use crate::gpu::{DeviceFrame, Gpu, Stats};
use crate::symbol::Coder;
use crate::tables::COMPOUND_MODE_CTX_MAP;

/// Pictures queued before the oldest is waited for.
const DEPTH: usize = 4;
/// Pictures being written at once: as a rule neither of two that follow each
/// other starts from the CDFs the other ends with.
const WRITING: usize = 3;
/// Of the rows of blocks of two frames compared, one in so many is: on a
/// slow CPU that thread was the one the others waited for.
const LOOK_STEP: usize = 2;

/// What an encoder with a device has besides.
pub(super) struct OnDevice {
    enc: EncGpu,
    /// The frame in each slot, as of the last picture queued.
    slots: [Option<Arc<DeviceFrame>>; NUM_REF_FRAMES],
    flight: VecDeque<Step>,
    /// Those being written, and the frames shown between them.
    writing: VecDeque<Writing>,
    /// The CDFs the last inter frame of each layer ended with (all above
    /// the second as one), of those written: what bits are estimated with.
    cdfs: [Option<Box<CdfContext>>; 3],
    /// And the rounds of intra blocks those of each layer should have.
    rounds: [Option<u32>; 3],
    /// Frame OBUs not shown, for the next temporal unit.
    hidden: Vec<u8>,
    /// Reconstructions are brought back.
    keep: bool,
    /// The frames taken and not planned, in display order.
    held: VecDeque<Held>,
    /// What is planned, in coding order.
    planned: VecDeque<Todo>,
}

/// A frame whose samples are in the device's memory.
struct Held {
    key: bool,
    source: Buf,
    /// Its half-size luma, and what [`ratio`] says of it and the frame four
    /// before, if that was thought to be asked for.
    small: Option<Arc<lookahead::Plane>>,
    ratio: Option<f64>,
}

/// A step of the coding order still to come.
enum Todo {
    Picture(Buf, Role),
    /// The frame of this display order, coded before, is shown.
    Show(u64),
}

/// A frame just taken: its samples, still the caller's.
struct New<'a> {
    data: &'a [u8],
    source: Buf,
    look: Option<Look<'a>>,
}

/// What [`Encoder::follow_content`] will want to know of a frame.
struct Look<'a> {
    luma: &'a [u8],
    size: [usize; 2],
    bit_depth: u32,
    /// The frame four before, if the two are to be compared.
    before: Option<Arc<lookahead::Plane>>,
}

impl Look<'_> {
    fn run(&self) -> (Arc<lookahead::Plane>, Option<f64>) {
        let [w, h] = self.size;
        let small = lookahead::Plane::of(self.luma, w, h, self.bit_depth);
        let r = self.before.as_ref().map(|b| ratio(&small, b, LOOK_STEP));
        (Arc::new(small), r)
    }
}

/// What is queued to be written.
enum Step {
    Picture(Box<Queued>),
    /// `show_existing_frame` of a slot.
    Show(usize),
}

/// A picture's decisions, and its samples if they were asked for.
type Taken = (Decisions, Vec<Vec<u16>>);

/// A picture's work, and what its symbols' costs are worked out from.
struct Prepared<'a> {
    job: Job<'a>,
    cdfs: Box<CdfContext>,
    key: bool,
    ssx: u32,
    ssy: u32,
    refs: Vec<i32>,
}

/// A picture about to be launched.
struct Next<'a> {
    job: Prepared<'a>,
    p: FrameParams,
    role: Role,
    planned: Option<rc::Planned>,
    golden: bool,
    shown: bool,
    refs: Vec<i32>,
}

impl Next<'_> {
    fn queued(self, launched: Launched) -> Queued {
        Queued {
            launched,
            p: self.p,
            role: self.role,
            planned: self.planned,
            golden: self.golden,
            shown: self.shown,
            refs: self.refs,
        }
    }
}

/// Launches a picture's work: nothing but the device is needed, so that
/// another picture can be written meanwhile.
fn launch(enc: &mut EncGpu, gpu: &mut Gpu, p: &mut Prepared) -> Result<Launched> {
    p.job.costs = Some(costs(&p.cdfs, p.key, p.ssx, p.ssy, &p.refs));
    Ok(enc.launch(gpu, &p.job)?)
}

struct Queued {
    launched: Launched,
    p: FrameParams,
    role: Role,
    planned: Option<rc::Planned>,
    golden: bool,
    shown: bool,
    refs: Vec<i32>,
}

/// A picture whose symbols are to be written.
struct Begun {
    f: FrameCtx,
    header: Vec<u8>,
    tiles: Vec<tile::EncCtx>,
}

/// What writing it gives: its OBU, and the CDFs it ended with.
type Wrote = (Vec<u8>, Option<Box<CdfContext>>);

/// A picture written and in no slot yet, with its samples if they were
/// brought back.
type Tried = (FrameCtx, Vec<Vec<u16>>, Wrote);

impl Begun {
    /// The state it leaves too, whatever came of the tiles.
    fn write(self) -> (FrameCtx, Result<Wrote>) {
        let mut f = self.f;
        let mut out = Vec::with_capacity(self.tiles.len());
        let mut failed = None;
        for (t, enc) in self.tiles.into_iter().enumerate() {
            match code_tile(&mut f, Box::new(enc), t) {
                Ok((bytes, _, saved)) => {
                    f.saved_cdfs = saved.or(f.saved_cdfs.take());
                    out.push(bytes);
                }
                Err(e) => failed = failed.or(Some(e)),
            }
        }
        let wrote = match failed {
            Some(e) => Err(e),
            None => Ok((frame_obu(&self.header, &out), f.saved_cdfs.clone())),
        };
        (f, wrote)
    }
}

/// A picture being written, or a frame shown in its place in the order.
enum Writing {
    Picture {
        q: Box<Queued>,
        data: Arc<RefData>,
        recon: Option<Frame>,
        work: Work,
    },
    Show(Vec<u8>, Option<Frame>),
}

enum Work {
    Done(Result<Wrote>),
    Thread(std::thread::JoinHandle<Result<Wrote>>),
}

/// A picture's decisions, for the tile walker.
#[derive(Debug)]
pub(crate) struct Written {
    d: Decisions,
    /// The reference each number of the search stands for.
    refs: Vec<i32>,
}

impl Written {
    /// The block that starts at a place, in 4x4 units.
    fn block(&self, r: usize, c: usize) -> Block {
        // (The device's blocks cover the picture, each at its own place:
        // `Decisions::parse` holds them to it.)
        *self
            .d
            .block(c / 2, r / 2)
            .expect("a block where one starts")
    }
}

impl Encoder {
    /// An encoder whose work on samples runs on `device` (`docs/gpu-encode.md`):
    /// the same frames in, a temporal unit a frame out, in the same order,
    /// but a stream of its own, coded with the tools the kernels have.
    ///
    /// Where frames are coded in alt-ref groups and there is no rate
    /// control, one picture is coded with each frame that comes, not a
    /// group at once: every call takes about as long, and a unit comes out
    /// up to a group and a few frames later than [`Encoder::new`]'s.
    /// [`Encoder::encode_samples`] saves a copy of each frame.
    ///
    /// The settings of [`Config`] mean what they do in software, but:
    ///
    /// - `threads` over 1 is leave to write up to three pictures, launch
    ///   the next and look at the frame that comes at the same time; the
    ///   output does not depend on it, and tiles are not needed for it;
    /// - `speed` and `tools` are search effort, which here is the device's:
    ///   only `tools.rdo` (whether frames are coded in alt-ref groups) and
    ///   `tools.chroma_weight` count, and [`Encoder::config`] says which
    ///   tools are in use;
    /// - `search_range` is at least 64 samples across and 32 down.
    ///
    /// What cannot be done is an [`Error::Unsupported`] that names the
    /// setting: 12 bits, `film_grain`, a lossless `quantizer` of 0,
    /// `tools.aq`, `tools.force_inter_tool`, and frames smaller than 16x16.
    /// A device that fails gives [`Error::Device`], then and from then on.
    ///
    /// # Errors
    /// [`Error::Unsupported`] for the settings above, and for frames larger than
    /// 65535 across or down.
    pub fn with_device(mut cfg: Config, device: Box<dyn Device>) -> Result<Self> {
        let no = |what: &str| Err(Error::unsupported(format!("on a device: {what}")));
        if cfg.width < 16 || cfg.height < 16 {
            return no("frames smaller than 16x16 (width, height)");
        }
        if cfg.width > 65535 || cfg.height > 65535 {
            return no("frames larger than 65535 (width, height)");
        }
        if ![8, 10].contains(&cfg.bit_depth) {
            return no("a bit_depth other than 8 and 10");
        }
        if cfg.film_grain {
            return no("film_grain");
        }
        if cfg.quantizer == 0 && cfg.target_bits_per_frame.is_none() {
            return no("a quantizer of 0 (lossless)");
        }
        if cfg.tools.aq {
            return no("tools.aq");
        }
        if cfg.tools.force_inter_tool != 0 {
            return no("tools.force_inter_tool");
        }
        // The tools the kernels have.
        cfg.tools = Tools {
            partition_rect: false,
            partition_4x4: false,
            tx_size: false,
            full_tx_set: false,
            cdef: true,
            lf_search: false,
            multi_ref: true,
            cfl: true,
            restoration: false,
            compound: true,
            palette: false,
            filter_intra: false,
            intrabc: false,
            wavefront: false,
            switchable_filter: false,
            dual_filter: false,
            obmc: false,
            warped_motion: false,
            global_motion: false,
            masked_compound: false,
            jnt_comp: false,
            interintra: false,
            ..cfg.tools
        };
        let chroma = cfg.chroma_format();
        let (ssx, ssy) = chroma.shifts();
        let weight = std::array::from_fn(|p| cfg.tools.plane_weight(p) as f32 / 4.0);
        let shape = Shape {
            width: cfg.width,
            height: cfg.height,
            bit_depth: cfg.bit_depth,
            planes: chroma.num_planes(),
            ssx,
            ssy,
            reach: [
                (2 * cfg.search_range).clamp(64, 256),
                cfg.search_range.clamp(32, 128),
            ],
            weight,
        };
        let mut e = Encoder::new(cfg);
        // Vectors projected from the references as candidates are worth
        // nothing to this search, which does not know of them, and working
        // them out takes the CPU as long as the rest of a picture does.
        Arc::make_mut(&mut e.seq).enable_ref_frame_mvs = false;
        e.dec.set_device(device);
        e.dec.syntax_only = true;
        e.device = Some(Box::new(OnDevice {
            enc: EncGpu::new(shape),
            slots: Default::default(),
            flight: VecDeque::new(),
            writing: VecDeque::new(),
            cdfs: Default::default(),
            rounds: Default::default(),
            hidden: Vec::new(),
            keep: true,
            held: VecDeque::new(),
            planned: VecDeque::new(),
        }));
        Ok(e)
    }

    /// What the device has been made to do so far; `None` without one.
    #[must_use]
    pub fn device_stats(&self) -> Option<Stats> {
        self.dec.device_stats()
    }

    /// Whether reconstructions are brought back from the device
    /// ([`Encoder::reconstruction`]): they are unless this turns it off,
    /// which saves the download of every frame. No effect without a device.
    pub fn keep_reconstruction(&mut self, keep: bool) {
        if let Some(d) = &mut self.device {
            d.keep = keep;
            self.dec.unseen = !keep;
        }
    }

    fn on_device(&mut self) -> (&mut OnDevice, &mut Gpu) {
        (
            self.device.as_mut().expect("a device"),
            self.dec.gpu.as_mut().expect("its device"),
        )
    }

    /// The first failure of the device, for ever after.
    pub(super) fn check_device(&self) -> Result<()> {
        match &self.dec.gpu {
            Some(g) => Ok(g.check()?),
            None => Ok(()),
        }
    }

    /// [`Encoder::code_one`] and its temporal unit, on the device.
    pub(super) fn encode_one_on_device(&mut self, frame: &Frame, role: Role) -> Result<Vec<u8>> {
        self.queue_picture(frame, role)?;
        self.write_all()?;
        Ok(self.pop_ready().unwrap_or_default())
    }

    /// [`Encoder::code_group`], on the device.
    pub(super) fn code_group_on_device(&mut self, g: usize) -> Result<()> {
        let steps = gop::plan(g as u32);
        let top = gop::top(&steps);
        let base = self.shown;
        for step in steps {
            match step {
                gop::Step::Code { idx, layer, show } => {
                    let at = idx as usize - 1;
                    // (Coded once each: the samples are not needed again.)
                    let held = &mut self.queue[at].0;
                    let data = std::mem::take(&mut held.data);
                    let frame = Frame {
                        data,
                        ..held.clone()
                    };
                    let role = Role::Group {
                        hint: base + at as u64,
                        layer,
                        top: layer == top,
                        depth: top,
                        show,
                    };
                    self.queue_picture(&frame, role)?;
                }
                gop::Step::Show { idx } => {
                    let hint = base + u64::from(idx) - 1;
                    let slot = self.existing(hint);
                    self.on_device().0.flight.push_back(Step::Show(slot));
                }
            }
        }
        self.queue.drain(..g);
        if self.rc.is_some() {
            // The next group is planned with what this one cost.
            self.write_all()?;
        }
        self.group_plan = None;
        Ok(())
    }

    /// Queues a picture's work, once there is room.
    pub(super) fn queue_picture(&mut self, frame: &Frame, role: Role) -> Result<()> {
        let golden = self.is_golden(role);
        if self.rc.is_none() {
            while self.in_flight_now() >= DEPTH {
                self.write_oldest()?;
            }
            let q = self.launch_picture(frame, role, None)?;
            self.fly(q);
            return Ok(());
        }
        // Until rate control's models have met frames like this one, each
        // frame is planned with what the last cost, and may be coded again
        // as in software; a key frame always, and a frame that is waited
        // for in any case.
        let wait = self.rc.as_ref().is_some_and(|rc| match role {
            Role::Group { layer, .. } => !rc.has_fitted(rc::Class::Layer(layer)),
            _ => true,
        });
        let depth = if wait { 1 } else { DEPTH };
        while self.in_flight_now() >= depth {
            self.write_oldest()?;
        }
        let shown = !matches!(role, Role::Group { show: false, .. });
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        let plans = self.rc.is_some() && self.group_plan.is_none();
        let source = plans.then(|| self.source_planes(frame));
        let measured = match (self.rc.as_mut(), source) {
            (Some(rc), Some((src, stride))) => Some(rc.measure(&src[0], stride[0], w, h, shown)),
            _ => None,
        };
        let planned = self.plan_frame(role, golden, measured);
        let mut q = self.launch_picture(frame, role, planned)?;
        if wait {
            let mut done = self.try_picture(&mut q)?;
            for rule in 0..REDO_RULES {
                let bits = done.2.0.len() as u64 * 8;
                if let Some(pl) = &q.planned
                    && let Some(again) = self.plan_again(rule, role, golden, &pl.clone(), bits)
                {
                    q = self.launch_picture(frame, role, Some(again))?;
                    done = self.try_picture(&mut q)?;
                }
            }
            self.queued(&q);
            let (f, planes, wrote) = done;
            let (data, recon) = self.refer(&f, &q, planes);
            crate::decoder::coded(f, &data);
            self.finish_picture(&q, wrote, recon);
        } else {
            self.queued(&q);
            self.on_device()
                .0
                .flight
                .push_back(Step::Picture(Box::new(q)));
        }
        Ok(())
    }

    fn in_flight_now(&self) -> usize {
        self.device.as_ref().map_or(0, |d| d.flight.len())
    }

    fn fly(&mut self, q: Queued) {
        self.queued(&q);
        let step = Step::Picture(Box::new(q));
        self.on_device().0.flight.push_back(step);
    }

    /// Whether frames go to the device as they come and pictures are coded
    /// one a call: in groups without rate control, which plans a picture
    /// with what those before it took.
    pub(super) fn streams(&self) -> bool {
        self.device.is_some() && self.in_a_stream()
    }

    fn in_a_stream(&self) -> bool {
        self.rc.is_none() && self.altref_groups()
    }

    /// [`Encoder::encode`] of a frame's samples where [`Self::streams`].
    ///
    /// The frames of a group are coded one with each frame taken after it,
    /// so that every call does the same work and the three parts of it can
    /// be done at once: the device is given the frame and the next
    /// picture, the oldest picture in flight is written, and the frame is
    /// compared with one before.
    pub(super) fn stream(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        let key = self.receive();
        let (d, gpu) = self.on_device();
        let source = d.enc.source(gpu)?;
        // Which frame of its group it will be, if groups are as long as
        // they can be.
        let held = &self.device.as_ref().expect("a device").held;
        let first = held.iter().rposition(|h| h.key).map_or(0, |i| i + 1);
        let at = (held.len() - first) % self.group_len() as usize;
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        let bytes = if self.cfg.bit_depth > 8 { 2 } else { 1 };
        let mut new = New {
            data,
            source,
            look: (at.is_multiple_of(2) && !key).then(|| Look {
                luma: &data[..w * h * bytes],
                size: [w, h],
                bit_depth: self.cfg.bit_depth,
                before: (4..=14)
                    .contains(&at)
                    .then(|| held[held.len() - 4].small.clone())
                    .flatten(),
            }),
        };
        let d = self.on_device().0;
        d.held.push_back(Held {
            key,
            source,
            small: None,
            ratio: None,
        });
        if d.planned.is_empty()
            && let Some(look) = new.look.take()
        {
            // (It may be asked for at once.)
            self.looked(look.run());
        }
        let mut new = Some(new);
        loop {
            if self.on_device().0.planned.is_empty() && !self.plan_stream(false) {
                break;
            }
            self.code_next(new.take())?;
            // (A key frame came between, and a whole group is waiting.)
            if (self.on_device().0.held.len() as u64) < self.group_len() {
                break;
            }
        }
        if let Some(new) = new {
            let (d, gpu) = self.on_device();
            d.enc.fill_source(gpu, new.source, new.data)?;
            if let Some(look) = new.look {
                self.looked(look.run());
            }
        }
        Ok(self.pop_ready().unwrap_or_default())
    }

    /// Codes every frame taken, and writes every picture.
    pub(super) fn finish_stream(&mut self) -> Result<()> {
        while !self.on_device().0.planned.is_empty() || self.plan_stream(true) {
            self.code_next(None)?;
        }
        self.write_all()
    }

    fn looked(&mut self, (small, ratio): (Arc<lookahead::Plane>, Option<f64>)) {
        let h = self.on_device().0.held.back_mut().expect("just taken");
        (h.small, h.ratio) = (Some(small), ratio);
    }

    /// [`Encoder::ratios`] of the frames held.
    pub(super) fn stream_ratios(&self, pairs: usize) -> Vec<f64> {
        let held = &self.device.as_ref().expect("a device").held;
        (0..pairs)
            .map(|k| {
                let (cur, before) = (&held[2 * k + 4], &held[2 * k]);
                // (Every other frame from the group's first was looked at.)
                let now = || {
                    Some(ratio(
                        cur.small.as_ref()?,
                        before.small.as_ref()?,
                        LOOK_STEP,
                    ))
                };
                cur.ratio.or_else(now).unwrap_or(0.0)
            })
            .collect()
    }

    /// Plans the key frame or the group held first, as [`Encoder::pump`]
    /// does; false if it is not complete (and not `all` there is).
    fn plan_stream(&mut self, all: bool) -> bool {
        let held = &self.on_device().0.held;
        let len = held.len();
        let Some(first) = held.front() else {
            return false;
        };
        if first.key {
            let d = self.on_device().0;
            let h = d.held.pop_front().expect("a frame");
            d.planned.push_back(Todo::Picture(h.source, Role::Key));
            return true;
        }
        let to_key = held.iter().position(|h| h.key);
        // (Every key frame planned is coded: the count since it is right.)
        let interval = u64::from(self.cfg.keyframe_interval.max(1));
        let most = interval.saturating_sub(self.since_key).max(1);
        let g = self.group_len().min(most) as usize;
        let g = to_key.map_or(g, |k| g.min(k));
        if len < g && !all {
            return false;
        }
        let g = self.follow_content(0, g.min(len));
        let steps = gop::plan(g as u32);
        let top = gop::top(&steps);
        let base = self.shown;
        let d = self.on_device().0;
        let group: Vec<Held> = d.held.drain(..g).collect();
        d.planned.extend(steps.into_iter().map(|step| match step {
            gop::Step::Code { idx, layer, show } => {
                let at = idx as usize - 1;
                let role = Role::Group {
                    hint: base + at as u64,
                    layer,
                    top: layer == top,
                    depth: top,
                    show,
                };
                Todo::Picture(group[at].source, role)
            }
            gop::Step::Show { idx } => Todo::Show(base + u64::from(idx) - 1),
        }));
        true
    }

    /// Codes the next picture planned, and shows those that then can be;
    /// meanwhile the oldest in flight is written, if there is no room for
    /// more, and a frame just taken is given to the device and looked at.
    fn code_next(&mut self, new: Option<New>) -> Result<()> {
        let Some(Todo::Picture(source, role)) = self.on_device().0.planned.pop_front() else {
            unreachable!("a plan starts with a picture, and shows follow one");
        };
        let mut next = self.prepare_picture(Source::There(source), role, None);
        let mut oldest: Option<(Box<Queued>, Taken)> = None;
        while self.in_flight_now() >= DEPTH && oldest.is_none() {
            match self.on_device().0.flight.pop_front() {
                Some(Step::Picture(mut q)) => {
                    let taken = self.take_picture(&mut q)?;
                    self.settle_before(&q)?;
                    oldest = Some((q, taken));
                }
                Some(Step::Show(slot)) => self.write_show(slot)?,
                None => break,
            }
        }
        let mut device = self.device.take().expect("a device");
        let mut gpu = self.dec.gpu.take().expect("its device");
        let (up, look) = match new {
            Some(n) => (Some((n.data, n.source)), n.look),
            None => (None, None),
        };
        let job = &mut next.job;
        let (enc, g) = (&mut device.enc, &mut gpu);
        let threads = self.cfg.threads;
        let mut launching = move || {
            if let Some((data, to)) = up {
                enc.fill_source(g, to, data)?;
            }
            let launched = launch(enc, g, job)?;
            g.free(source);
            Ok(launched)
        };
        let writing = || oldest.map(|(q, taken)| self.start(q, taken));
        let looking = look.as_ref().map(|l| || l.run());
        let (launched, looked, started): (Result<Launched>, _, _) = if threads > 1 {
            std::thread::scope(|s| {
                let launching = s.spawn(launching);
                let looking = looking.map(|l| s.spawn(l));
                let started = writing();
                (
                    launching
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                    looking.map(|l| l.join().unwrap_or_else(|e| std::panic::resume_unwind(e))),
                    started,
                )
            })
        } else {
            (launching(), looking.map(|l| l()), writing())
        };
        self.device = Some(device);
        self.dec.gpu = Some(gpu);
        if let Some(l) = looked {
            self.looked(l);
        }
        let launched = launched?;
        if let Some(w) = started {
            self.on_device().0.writing.push_back(w?);
        }
        self.settle(WRITING - 1)?;
        self.fly(next.queued(launched));
        while let Some(&Todo::Show(hint)) = self.on_device().0.planned.front() {
            self.on_device().0.planned.pop_front();
            let slot = self.existing(hint);
            self.on_device().0.flight.push_back(Step::Show(slot));
        }
        Ok(())
    }

    fn queued(&mut self, q: &Queued) {
        let d = self.on_device().0;
        for i in 0..NUM_REF_FRAMES {
            if (q.p.refresh >> i) & 1 != 0 {
                d.slots[i] = Some(q.launched.frame.clone());
            }
        }
        self.advance(q.role, &q.p);
        self.in_flight += q.planned.map_or(0.0, |x| x.predicted);
    }

    fn launch(&mut self, job: &mut Prepared) -> Result<Launched> {
        let (d, gpu) = self.on_device();
        launch(&mut d.enc, gpu, job)
    }

    /// Launches a picture's work.
    fn launch_picture(
        &mut self,
        frame: &Frame,
        role: Role,
        planned: Option<rc::Planned>,
    ) -> Result<Queued> {
        let data = packed(frame);
        let mut next = self.prepare_picture(Source::Here(&data), role, planned);
        let launched = self.launch(&mut next.job)?;
        Ok(next.queued(launched))
    }

    /// What a picture's work is.
    fn prepare_picture<'a>(
        &mut self,
        source: Source<'a>,
        role: Role,
        planned: Option<rc::Planned>,
    ) -> Next<'a> {
        let key = role == Role::Key;
        let mut p = self.frame_params(role, planned.map(|x| x.qidx));
        // The levels the quantiser gives are where the software encoder's
        // search of them starts. There is none here: they are what does
        // best for each kind of frame over the clips of docs/gpu-encode.md.
        // (Half as much again saves 0.7 % on Big Buck Bunny at 720p and
        // costs 2 % at 1080p.)
        let scale = match role {
            Role::Key => 0.65,
            Role::Group { layer: 0, .. } => 0.7,
            Role::Group { top: true, .. } => 0.4,
            _ => 0.5,
        };
        if self.cfg.loop_filter.is_none() {
            p.lf = p.lf.map(|l| (l as f32 * scale).round() as u32);
        }
        // The references, those numbered before BWDREF first: a compound
        // prediction takes one of each kind, or LAST and another.
        let mut refs = p.search_refs.clone();
        refs.sort_by_key(|&r| r >= BWDREF_FRAME);
        let past = refs.iter().filter(|&&r| r < BWDREF_FRAME).count() as u32;
        let (tile_cols, tile_rows) = self.tile_starts(&p);
        let (_, ssy) = self.cfg.chroma_format().shifts();
        let (ssx, _) = self.cfg.chroma_format().shifts();
        let qidx = p.qidx;
        let lambda = rd_lambda(&self.cfg, qidx);
        let y_dc = luma_dc_delta(qidx, self.cfg.bit_depth);
        let d = self.device.as_ref().expect("a device");
        // The bits of things: by the CDFs of the last frame of its layer
        // that is written. Which one that is depends on how many are in
        // flight, which is the same however fast they are written.
        let like = layer_of(role).and_then(|l| d.cdfs[l].clone());
        let cdfs = like.unwrap_or_else(|| CdfContext::new(qidx));
        let job = Job {
            source,
            rounds: layer_of(role)
                .and_then(|l| d.rounds[l])
                .unwrap_or(INTER_ROUNDS),
            refs: refs
                .iter()
                .map(|&r| {
                    let slot = p.ref_slots[(r - LAST_FRAME) as usize];
                    d.slots[slot].clone().expect("a frame in every slot")
                })
                .collect(),
            past,
            pairs: p.reference_select,
            qidx,
            y_dc,
            filter: [p.lf[0], p.lf[2], p.lf[3]],
            cdef_damping: cdef::damping_for(qidx) as i32 + 3,
            lambda,
            tile_cols,
            tile_rows,
            costs: None,
            keep: d.keep,
        };
        let golden = self.is_golden(role);
        Next {
            job: Prepared {
                job,
                cdfs,
                key,
                ssx,
                ssy,
                refs: refs.clone(),
            },
            p,
            role,
            planned,
            golden,
            shown: !matches!(role, Role::Group { show: false, .. }),
            refs,
        }
    }

    /// Writes everything queued.
    pub(super) fn write_all(&mut self) -> Result<()> {
        if self.device.is_none() {
            return Ok(());
        }
        while self.in_flight_now() > 0 {
            self.write_oldest()?;
        }
        self.settle(0)
    }

    /// Waits for what the oldest picture was decided to be, and writes it.
    fn write_oldest(&mut self) -> Result<()> {
        match self.on_device().0.flight.pop_front() {
            None => return Ok(()),
            Some(Step::Show(slot)) => self.write_show(slot)?,
            Some(Step::Picture(mut q)) => {
                let taken = self.take_picture(&mut q)?;
                self.settle_before(&q)?;
                let w = self.start(q, taken)?;
                self.on_device().0.writing.push_back(w);
            }
        }
        // (Rate control has to know what each took.)
        self.settle(if self.streams() { WRITING - 1 } else { 0 })
    }

    fn write_show(&mut self, slot: usize) -> Result<()> {
        let (obu, recon) = self.write_existing(slot)?;
        let d = self.on_device().0;
        d.writing.push_back(Writing::Show(obu, recon));
        Ok(())
    }

    fn take_picture(&mut self, q: &mut Queued) -> Result<Taken> {
        let (d, gpu) = self.on_device();
        Ok(d.enc.take(gpu, &mut q.launched, q.refs.len())?)
    }

    /// Finishes what is being written but the last `but` pictures. How many
    /// are is a matter of the order alone, never of how fast they are
    /// written: what bits are estimated with depends on it.
    fn settle(&mut self, but: usize) -> Result<()> {
        loop {
            let w = &mut self.on_device().0.writing;
            let pictures = w.iter().filter(|w| matches!(w, Writing::Picture { .. }));
            if pictures.count() <= but && !matches!(w.front(), Some(Writing::Show(..))) {
                return Ok(());
            }
            match w.pop_front() {
                None => return Ok(()),
                Some(Writing::Show(obu, recon)) => self.shown(false, &obu, recon),
                Some(Writing::Picture { q, work, recon, .. }) => {
                    let wrote = match work {
                        Work::Done(r) => r,
                        Work::Thread(t) => {
                            t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
                        }
                    };
                    self.finish_picture(&q, wrote?, recon);
                }
            }
        }
    }

    /// Finishes the picture whose CDFs `q` starts from, if it is being
    /// written.
    fn settle_before(&mut self, q: &Queued) -> Result<()> {
        if q.role == Role::Key {
            return Ok(());
        }
        // (`primary_ref_frame` is LAST_FRAME.)
        let from = self.dec.refs[q.p.ref_slots[0]].clone();
        let w = &self.on_device().0.writing;
        let at = w.iter().rposition(|w| match w {
            Writing::Picture { data, .. } => from.as_ref().is_some_and(|f| Arc::ptr_eq(f, data)),
            Writing::Show(..) => false,
        });
        let Some(at) = at else {
            return Ok(());
        };
        let pictures = w.iter().skip(at + 1);
        let after = pictures.filter(|w| matches!(w, Writing::Picture { .. }));
        let after = after.count();
        self.settle(after)
    }

    /// Starts writing a picture as it was decided to be, and puts it in the
    /// decoder's slots.
    fn start(&mut self, mut q: Box<Queued>, (decisions, planes): Taken) -> Result<Writing> {
        let begun = self.begin(&mut q, decisions)?;
        let (data, recon) = self.refer(&begun.f, &q, planes);
        let to = data.clone();
        let write = move || {
            let (f, wrote) = begun.write();
            crate::decoder::coded(f, &to);
            wrote
        };
        // (The device may be out with the thread that launches.)
        let work = if self.in_a_stream() && self.cfg.threads > 1 {
            Work::Thread(std::thread::spawn(write))
        } else {
            Work::Done(write())
        };
        Ok(Writing::Picture {
            q,
            data,
            recon,
            work,
        })
    }

    /// The header of a picture as it was decided to be, and what its tiles
    /// are written with.
    fn begin(&mut self, q: &mut Queued, decisions: Decisions) -> Result<Begun> {
        if q.role == Role::Key {
            self.dec.seq = Some(self.seq.clone());
        }
        let p = &mut q.p;
        let both = |v: &[[u8; 2]]| {
            v.iter()
                .map(|s| (u32::from(s[0]), u32::from(s[1])))
                .collect()
        };
        p.cdef = Some(cdef::CdefParams {
            damping_minus_3: cdef::damping_for(p.qidx),
            bits: decisions.cdef_y.len().trailing_zeros(),
            y: both(&decisions.cdef_y),
            uv: both(&decisions.cdef_uv),
        });
        let device = Arc::new(Written {
            d: decisions,
            refs: q.refs.clone(),
        });
        p.device = Some(device.clone());
        let header = self.write_frame_header(p);
        let seq = self.seq.clone();
        let mut r = BitReader::new(&header);
        let hdr = FrameHeader::parse(&mut r, &seq, &mut self.dec.ref_state, 0, 0)?;
        let f = self.dec.setup_frame(seq, hdr)?;
        let ti = &f.hdr.tile_info;
        let tiles = (0..ti.cols * ti.rows)
            .map(|_| {
                let mut enc = *self.enc_ctx(p, &Arc::default(), &[]);
                enc.cdef_table = Some(device.cdef_table(&f));
                enc
            })
            .collect();
        Ok(Begun { f, header, tiles })
    }

    /// Puts a picture in the decoder's slots, and gives its reconstruction
    /// if it is shown.
    fn refer(
        &mut self,
        f: &FrameCtx,
        q: &Queued,
        planes: Vec<Vec<u16>>,
    ) -> (Arc<RefData>, Option<Frame>) {
        let frame = q.launched.frame.clone();
        self.dec.shown.clear();
        // The frame's samples, where they were brought back, as if they
        // had been asked for when it is shown.
        let samples = (!planes.is_empty()).then(|| FrameBuf {
            planes: frame
                .planes()
                .iter()
                .zip(planes)
                .map(|(pl, v)| crate::decoder::state::PlaneBuf::from_samples(v, pl.stride, pl.rows))
                .collect(),
        });
        let data = self.dec.refer(f, |data| {
            let _ = data.device.set(frame);
            if let Some(f) = samples {
                let _ = data.frame.set(f);
            }
        });
        let mut recon = self.dec.shown.pop();
        if let Some(r) = recon.as_mut() {
            r.hdr = self.cfg.hdr;
        }
        (data, recon)
    }

    /// Writes a picture that may have to be coded again: into no slot.
    fn try_picture(&mut self, q: &mut Queued) -> Result<Tried> {
        let (decisions, planes) = self.take_picture(q)?;
        let (f, wrote) = self.begin(q, decisions)?.write();
        Ok((f, planes, wrote?))
    }

    /// A temporal unit is complete.
    fn shown(&mut self, key: bool, obu: &[u8], recon: Option<Frame>) {
        let hidden = std::mem::take(&mut self.on_device().0.hidden);
        let tu = self.temporal_unit(key, &hidden, obu);
        self.ready.push_back((tu, recon, key));
    }

    /// Puts a picture written in its temporal unit, and counts its bits.
    fn finish_picture(&mut self, q: &Queued, (obus, cdfs): Wrote, recon: Option<Frame>) {
        if let Some(l) = layer_of(q.role) {
            let d = self.on_device().0;
            d.cdfs[l] = cdfs;
            d.rounds[l] = q.p.device.as_ref().map(|w| w.d.rounds);
        }
        let bits = obus.len() as u64 * 8;
        if let (Some(pl), Some(rc)) = (q.planned.as_ref(), self.rc.as_mut()) {
            let plain = match q.role {
                Role::Inter => !q.golden,
                Role::Group { top, .. } => top,
                Role::Key => false,
            };
            // (The models may have changed since it was planned.)
            rc.update(&rc.expected(pl), bits, plain, q.shown);
            self.q = f64::from(rc.base_q);
            self.in_flight -= pl.predicted;
            if q.role != Role::Key {
                self.replan_group();
            }
        }
        if q.shown {
            self.shown(q.role == Role::Key, &obus, recon);
        } else {
            self.on_device().0.hidden.extend_from_slice(&obus);
        }
    }

    /// Where the tiles of a frame start, in 8x8 units, and the end.
    fn tile_starts(&self, p: &FrameParams) -> (Vec<u32>, Vec<u32>) {
        let split = self.tile_split(p.tile_cols_log2);
        let starts = |size: u32, log2: u32| {
            let units = size.div_ceil(8);
            let sbs = units.div_ceil(8);
            // (tile_info(), uniform spacing.)
            let step = (sbs + (1 << log2) - 1) >> log2;
            (0..sbs)
                .step_by(step as usize)
                .map(|s| s * 8)
                .chain([units])
                .collect::<Vec<_>>()
        };
        (
            starts(self.cfg.width, split.cols_log2),
            starts(self.cfg.height, split.min_rows),
        )
    }
}

/// Which of `OnDevice::cdfs` a frame's are.
fn layer_of(role: Role) -> Option<usize> {
    match role {
        Role::Key => None,
        Role::Inter => Some(0),
        Role::Group { layer, .. } => Some((layer as usize).min(2)),
    }
}

/// The bits, in 1/256, of a component of a vector's difference as
/// `read_mv_component()` codes it, without high precision.
fn component_cost(c: &CdfContext, comp: usize, d: i32) -> u32 {
    let v = d.unsigned_abs() - 1;
    let class = if v < 16 {
        0
    } else {
        crate::bits::floor_log2(v) as usize - 3
    };
    let rest = if class == 0 {
        v
    } else {
        v - ((CLASS0_SIZE as u32) << (class + 2))
    };
    let (int, fr) = ((rest >> 3) as usize, (rest >> 1 & 3) as usize);
    let mut r = Coder::cost(&c.mv_sign[0][comp], usize::from(d < 0))
        + Coder::cost(&c.mv_class[0][comp], class);
    if class == 0 {
        r += Coder::cost(&c.mv_class0_bit[0][comp], int)
            + Coder::cost(&c.mv_class0_fr[0][comp][int], fr);
    } else {
        for i in 0..class {
            r += Coder::cost(&c.mv_bit[0][comp][i], int >> i & 1);
        }
        r += Coder::cost(&c.mv_fr[0][comp], fr);
    }
    r
}

fn vector_cost(c: &CdfContext, v: [i32; 2], pred: [i32; 2]) -> u32 {
    let d = [v[0] - pred[0], v[1] - pred[1]];
    let joint = usize::from(d[0] != 0) << 1 | usize::from(d[1] != 0);
    let mut r = Coder::cost(&c.mv_joint[0], joint);
    for (comp, &d) in d.iter().enumerate() {
        if d != 0 {
            r += component_cost(c, comp, d);
        }
    }
    r
}

impl TileDecoder<'_, '_> {
    /// The walk that writes a device's decisions: the syntax alone.
    pub(super) fn write_only(&mut self) {
        if self.device().is_some() {
            self.pass = Pass::Write;
        }
    }

    #[inline]
    fn device(&self) -> Option<&Arc<Written>> {
        self.enc.as_ref()?.device.as_ref()
    }

    /// The partition of a block, as the device decided it.
    pub(crate) fn device_partition(&self, r: usize, c: usize, b_size: usize) -> Option<usize> {
        let w = self.device()?;
        let b = w.block(r, c);
        Some(if 8 << b.level == block_width(b_size) {
            PARTITION_NONE
        } else {
            PARTITION_SPLIT
        })
    }

    /// Plants the block as the device decided it; false without a device.
    pub(crate) fn device_decide_block(&mut self) -> bool {
        let Some(w) = self.device().cloned() else {
            return false;
        };
        let b = w.block(self.b.mi_row, self.b.mi_col);
        let mv = b.mv.map(|v| [i32::from(v[0]), i32::from(v[1])]);
        let mut plan = Plan {
            skip: b.skip,
            tx_type: b.tx_type as usize,
            ref_frame: INTRA_FRAME,
            ref_frame2: INTRA_FRAME,
            ..Default::default()
        };
        if b.kind == KIND_INTRA {
            plan.y_mode = b.mode as usize;
            plan.uv_mode = b.uv_mode as usize;
            plan.angle_delta_y = i32::from(b.angle);
            plan.angle_delta_uv = i32::from(b.uv_angle);
            plan.cfl_alpha_u = i32::from(b.cfl[0]);
            plan.cfl_alpha_v = i32::from(b.cfl[1]);
        } else {
            plan.is_inter = true;
            plan.ref_frame = w.refs[b.refs[0] as usize];
            plan.mv = mv;
            if b.kind == KIND_COMPOUND {
                plan.ref_frame2 = w.refs[b.refs[1] as usize];
                let refs = [plan.ref_frame, plan.ref_frame2];
                if b.skip && self.f.hdr.skip_mode_present && refs == self.f.hdr.skip_mode_frame {
                    // Skip mode, when its vectors are the block's.
                    self.b.ref_frame = refs;
                    self.b.is_inter = true;
                    self.find_mv_stack(true);
                    plan.skip_mode = self.b.ref_stack_mv[0] == mv;
                    self.b.is_inter = false;
                    self.b.ref_frame = [INTRA_FRAME, NONE];
                }
            }
        }
        self.plan = plan;
        true
    }

    /// The cheapest syntax for the block's vectors, once its stack is
    /// known: the mode and `ref_mv_idx` planted.
    pub(crate) fn enc_choose_mv_mode(&mut self, is_compound: bool) {
        if self.device().is_none() || self.b.skip_mode {
            return;
        }
        let (b, c, mv) = (&self.b, &self.cdf, self.plan.mv);
        let n = 1 + usize::from(is_compound);
        // The bits of a vector as mode `m` of `ref_mv_idx` `idx` codes it.
        let one = |m: usize, idx: usize, i: usize| -> Option<u32> {
            let same = |p: [i32; 2]| (p == mv[i]).then_some(0);
            match m {
                NEARESTMV => same(b.ref_stack_mv[0][i]),
                GLOBALMV => same(b.global_mvs[i]),
                NEWMV => {
                    let at = if b.num_mv_found <= 1 { 0 } else { idx };
                    Some(vector_cost(c, mv[i], b.ref_stack_mv[at][i]))
                }
                _ => same(b.ref_stack_mv[idx][i]),
            }
        };
        let modes = if is_compound {
            NEAREST_NEARESTMV..=NEW_NEWMV
        } else {
            NEARESTMV..=NEWMV
        };
        let mut best = (u32::MAX, 0, 0);
        for m in modes {
            let near = has_nearmv(m);
            let new = m == NEWMV || m == NEW_NEWMV;
            let mut bits = if is_compound {
                let ctx = COMPOUND_MODE_CTX_MAP[b.ref_mv_context >> 1]
                    [b.new_mv_context.min(COMP_NEWMV_CTXS - 1)];
                Coder::cost(&c.compound_mode[ctx], m - NEAREST_NEARESTMV)
            } else {
                let mut r = Coder::cost(&c.new_mv[b.new_mv_context], usize::from(m != NEWMV));
                if m != NEWMV {
                    r += Coder::cost(&c.zero_mv[b.zero_mv_context], usize::from(m != GLOBALMV));
                    if m != GLOBALMV {
                        r += Coder::cost(&c.ref_mv[b.ref_mv_context], usize::from(m == NEARMV));
                    }
                }
                r
            };
            // `drl_mode`: up to two steps from the first place.
            let first = usize::from(near);
            let steps = if near || new { 2 } else { 0 };
            for idx in first..=first + steps {
                let more = idx < first + steps && b.num_mv_found > idx + 1;
                let stop = if more {
                    Coder::cost(&c.drl_mode[b.drl_ctx_stack[idx]][..], 0)
                } else {
                    0
                };
                let vectors = (0..n).try_fold(0, |s, i| {
                    let part = if is_compound { get_mode(m, i) } else { m };
                    Some(s + one(part, idx, i)?)
                });
                if let Some(v) = vectors
                    && bits + stop + v < best.0
                {
                    best = (bits + stop + v, m, idx);
                }
                if !more {
                    break;
                }
                bits += Coder::cost(&c.drl_mode[b.drl_ctx_stack[idx]], 1);
            }
        }
        (self.plan.y_mode, self.plan.ref_mv_idx) = (best.1, best.2);
    }

    /// The levels of a transform block as the device chose them; `None`
    /// without a device.
    pub(crate) fn device_coeffs(&mut self, plane: usize, tx_sz: usize) -> Option<usize> {
        let w = self.device()?.clone();
        let b = w.block(self.b.mi_row, self.b.mi_col);
        if plane == 0 {
            self.enc_tx_type = b.tx_type as usize;
        }
        // (Its types are all of the class with the one scan.)
        let scan = scan_for(tx_sz, DCT_DCT);
        let coefs = &mut self.enc.as_mut().expect("encode mode").coefs;
        w.d.levels(&b, plane, scan, coefs);
        Some(b.eob[plane] as usize)
    }
}

impl Written {
    /// Each 64x64's CDEF index, in `cdef_idx`'s layout.
    pub(super) fn cdef_table(&self, f: &crate::decoder::FrameCtx) -> Vec<i8> {
        let mut t = vec![0i8; f.cdef_idx.len()];
        for r in 0..f.mi_rows.div_ceil(16) {
            for c in 0..f.mi_cols.div_ceil(16) {
                // The first block with a residual says; they all do.
                let set = (0..64)
                    .filter_map(|i| self.d.block(c * 8 + i % 8, r * 8 + i / 8))
                    .find(|b| !b.skip)
                    .map_or(0, |b| b.cdef);
                t[r * f.cdef_stride + c] = set as i8;
            }
        }
        t
    }
}
