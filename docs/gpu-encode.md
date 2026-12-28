# Encoding on a GPU

With the `gpu` feature, an `Encoder` can have its work on samples done by a
device:

```rust,ignore
let mut enc = av1::Encoder::with_device(cfg, device)?;  // Box<dyn av1::gpu::device::Device>
let unit = enc.encode(&frame)?;      // as with Encoder::new, but later: see "The queue"
let unit = enc.encode_samples(&data)?; // the same without a copy of the frame
enc.device_stats();                  // launches, items, bytes
```

The searches, the decisions, the transforms, the quantisation, the
reconstruction and the in-loop filters are kernels. The CPU decides what kind
of picture comes next, its references and its quantiser, and writes the
symbols. It does no prediction, no transform and no search. This is for the
compute cores of NVIDIA cards whose NVENC does not write AV1; it uses no
fixed-function encoder.

It has run on three cards, a GeForce GTX 1080, an RTX 2060 SUPER and an RTX
5060, through rivet's
CUDA device: the same bytes as the kernels run on the CPU by `HostDevice`.
["On the card"](#on-the-card) has what was run and how fast it is. The other
tables, where they do not say "card", are of `HostDevice`'s runs.

Without a call to `with_device` nothing changes: `Encoder::new` writes the
streams it wrote.

## The parts

| file | what it does |
|---|---|
| `src/gpu/enc/kernels.rs`, `kernels/*.rs` | the kernels, `core` only: `motion`, `intra`, `transform`, `decide`, `filter`, `pack` |
| `src/gpu/enc/mod.rs` | the driver: buffers, launches, tables of costs, and the reading of what comes back |
| `src/encoder/device.rs` | `Encoder::with_device`: the queue of pictures, and the tile walker's answers |
| `src/encoder/mod.rs` | groups, references, quantisers, rate control, headers: the software encoder's |

The software encoder codes a tile with the decoder's own walker, which has
every context, vector stack and CDF, and asks the encoder what each block is.
Here the answers come from the device's decisions, and the walk is
`Pass::Write`: the syntax alone, with no sample touched.

## What runs for a picture

A picture is a grid of 8x8 *units*. Blocks are square, 8x8 to 64x64: *levels*
0 to 3. Every level is searched over the whole picture, and the sizes are
chosen last, so nothing in a launch waits for its neighbours.

A card wants many small items that do the same. So an item is a unit of a
block or a few lines of its transform, seldom a block: costs are worked out a
unit at a time and added up by a second kernel. Samples are read eight at a
time, as words, and compared two to a register.

1. The source is unpacked, padded to whole units, and halved twice.
2. Motion, for each of up to four references: a whole search at a quarter of
   the size, a refinement at half, then for each level a few candidates in
   whole samples and the vectors of the blocks around, by plain differences.
   Then half and quarter samples with the codec's filters, by transformed
   differences, for three references a block: the best before the picture,
   the best after it, and the best of the rest. All against *reconstructed*
   references.
3. The better of each side's references averaged, as a compound candidate.
4. Intra modes, by their transformed difference, predicted from the source
   around the block; then angles, chroma's modes and chroma from luma.
5. The best of those is chosen for each block of each level. Which blocks are
   worth the next step is decided from what they look to cost: not one that
   looks three times as costly as what it can be split in, nor what is in one
   that looks cheaper whole. The rest go in a list, and are predicted,
   transformed, and quantised by rate and distortion (one pass from the last
   coefficient to the first). That gives each a real cost, and from the 8x8s
   up each block is left whole or split.
6. Reconstruction: inter blocks in one go; intra blocks in rounds, each
   taking the blocks whose neighbours are done, its luma beside the chroma of
   the round before. An inter picture has as many rounds as the last of its
   layer needed and a quarter more, 16 at most, and what is not done by then
   becomes inter. An intra picture has as many as it takes: it is asked after
   every 64 whether any block is left, which is the only place where
   launching waits for the device.
7. Deblocking; CDEF, where every strength is measured on every other unit
   (as a chessboard) and up to four pairs are picked for the picture, each
   64x64 taking its best.
8. The decisions and the nonzero levels are packed for the CPU.

What a block's bits cost is estimated from the CDFs that the last picture of
the same layer *written* ended with. Which picture that is depends on the
order of the pictures only, so the output does not depend on timing.

The CPU then spells each vector the cheapest way: `NEARESTMV`, `NEARMV`,
`GLOBALMV` or `NEWMV` with its `ref_mv_idx`, by the CDFs of that moment.

### The queue

Up to 4 pictures are queued before the oldest is waited for, so the device
works on the next pictures while the CPU writes the last.

With alt-ref groups and no rate control, each frame goes to the device as it
comes, and *one* picture is coded a call instead of a group at once. A call
then has four things to do that do not need each other, and with `threads`
over 1 they are done at once: the frame is copied out and the next picture
launched; the frame is compared with one before, for where groups should end;
and up to three pictures' symbols are written. That works because a picture
is put in the decoder's slots before it is written, all but its CDFs, and in
coding order hardly any picture starts from the CDFs of the one or two just
before it. (One that does waits.) A unit comes out up to a group and a few
frames after its frame went in.

Otherwise the queue is emptied before `encode` returns: with rate control a
group comes out at once, as from the software encoder, and without groups
each frame is waited for.

### Work for a 1080p picture

`cargo test --release --features gpu --lib cost_at -- --ignored --nocapture`,
8-bit 4:2:0, one tile, one thread, reconstruction left on the device. The
CPU's time is everything outside the device's calls, on an Apple M-series
machine that was busy with other work.

(These counts are from before most blocks were left out of step 5 and before
items were made smaller; the launches are about 165 now.)

| content | quantizer | picture | launches | items | up | down | CPU | software, speed 10 |
|---|---|---|---|---|---|---|---|---|
| moving | 100 | intra | 360 | 16.4 M | 3.1 MB | 1.0 MB | 26 ms | 177 ms |
| moving | 100 | in a group | 113 | 14.0 M | 3.1 MB | 1.0 MB | 6.7 ms | 154 ms |
| moving | 160 | in a group | 113 | 14.0 M | 3.1 MB | 0.5 MB | 4.9 ms | 138 ms |
| noise | 160 | in a group | 113 | 14.0 M | 3.1 MB | 6.8 MB | 17 ms | 144 ms |
| screen | 100 | in a group | 127 | 14.5 M | 3.1 MB | 4.1 MB | 11 ms | 173 ms |

("In a group" averages a key frame and the eight pictures after it.) With
average bitrate there is also the software encoder's look at each group
before it is coded, on the CPU.

The words that come back are read by a guess of how many there will be, from
the pictures before; a picture with more takes a second copy.

## Quality

Bjøntegaard rate over PSNR, from quantisers 60, 96, 130, 165 and 200, by
`examples/av1_rdcurve.rs` with `--set device=1`, at the first version (what
changed since is under "On the card"), which also decodes every
unit and compares it with the reconstruction. Two clips are committed test
vectors decoded (4 and 8 frames); three are 17 frames made by moving, turning
and zooming a decoded frame under noise, two of them with an object that
moves on its own.

| clip | against speed 10 | against the default (speed 4) |
|---|---|---|
| pan, 320x240, 8 bits | -56.9 % | +10.6 % |
| zoom, 320x240, 8 bits | -54.4 % | +18.4 % |
| pan and zoom, 576x320, 10 bits | -47.7 % | +11.0 % |
| `av1-1-b8-06-mfmv`, 352x288 | -26.5 % | +8.4 % |
| `av1-1-b8-22-svc-L1T2`, 640x360 | -44.0 % | +13.3 % |
| average, PSNR-Y | **-45.9 %** | **+12.4 %** |
| average, PSNR-YUV | -48.1 % | +14.7 % |

(Negative is fewer bits.) Speed 10 has no groups and one reference, which is
most of that difference. Intra pictures alone are 17.5 % smaller than speed
10's and 7.4 % larger than the default's. Speeds 6 and 8 of the software
encoder are 3 % from its default, so this sits between 8 and 10. The clips
are short and few: these are not numbers for content at large.

What the software encoder has at its default setting and this has not, by
turning it off there: rectangular blocks (4.3 %), warped motion (1.9 %), the
search of deblocking levels (1.6 %), a split of the transform (1.3 %),
overlapped blocks (0.6 %), the choice of filter (0.5 %). Rectangular blocks
are what to add next: they need two more shapes in each level's arrays, and
about twice the trial transforms.

Screen content is far worse than the software encoder's when that uses its
palettes and copies from the same picture, which are not here: on a pattern
that repeats exactly it is tens of times larger.

## What is chosen, and from what

- Blocks: `PARTITION_NONE` and `PARTITION_SPLIT`, 8x8 to 64x64; intra blocks
  to 32x32. In 4:2:2 and 4:4:4 blocks go to 32x32, so that a block has one
  transform in each plane.
- Transforms: the block's size; `DCT_DCT` for inter, for intra the type its
  mode implies.
- Vectors: quarter samples, `EIGHTTAP`. One reference or the average of two.
- Deblocking levels are the ones the quantiser gives times a constant for each
  kind of picture, found on the clips above.
- Not used: palettes, intra block copy, filter intra, OBMC, warped and global
  motion, wedges and other masks, distance weights, switchable filters,
  loop restoration, segmentation.

## Settings

`Config` means what it does for `Encoder::new`, with these differences.

- `speed` and `tools` are search effort, and here the effort is the device's.
  `tools.rdo` still says whether there are alt-ref groups, and
  `tools.chroma_weight` what chroma counts. `Encoder::config` shows the tools
  in use.
- `threads` over 1 is leave to do a call's work on threads ("The queue").
  Tiles are not needed for it, and cost bits.
- `search_range` is at least 64 samples across and 32 down, and at most 256
  and 128.
- `Encoder::keep_reconstruction(false)` leaves the reconstruction on the
  device, which saves 6 MB a picture at 1080p.

`Error::Unsupported`, naming the setting, at construction: `bit_depth` 12,
`film_grain`, a `quantizer` of 0 (lossless), `tools.aq`,
`tools.force_inter_tool`, and pictures under 16x16.

8 and 10 bits, 4:2:0, 4:2:2, 4:4:4 and monochrome, any size from 16x16,
key frame intervals, forced key frames, alt-ref groups, tiles, frame ids and
average bitrate all work.

### Average bitrate

The rate control is the software encoder's. The software encoder codes a
frame again when it cost far more than planned. Here that is done only for
frames that are waited for in any case: key frames, the first frame of each
layer, and every frame when there are no groups. The others are queued
before the cost of the ones ahead of them is known. The bits planned for
frames in flight count as spent until they are written, and within a group
the quantiser may fall only 24 below where the group started.

`examples/av1_ratetest.rs --device`, 240 frames at 30 a second, PSNR-Y beside
the software encoder's at speed 6:

| clip | asked for | got | PSNR | software got | PSNR |
|---|---|---|---|---|---|
| motion | 150 kb/s | 148.2 | 31.32 dB | 149.1 | 32.07 dB |
| motion | 600 kb/s | 595.6 | 41.05 dB | 598.5 | 41.39 dB |
| noise | 150 kb/s | 150.2 | 28.51 dB | 150.3 | 28.67 dB |
| noise | 600 kb/s | 611.4 | 29.66 dB | 603.5 | 29.76 dB |
| cuts | 150 kb/s | 145.0 | 32.79 dB | 150.2 | 33.65 dB |
| cuts | 600 kb/s | 601.6 | 40.35 dB | 600.3 | 41.06 dB |

A clip of 60 frames is less exact: up to 17 % under what was asked for, where
the software encoder is within 2 % on the same moving clips. A still picture
stays under a high target in both, once it can get no better.

## When something fails

A device's error is `Error::Device` from the call that met it and from every
`encode` and `flush` after it. What comes back from the device is checked
before the walker sees it (sizes, places, modes, that the blocks cover the
picture), so a device that returns nonsense is an error too.

## On the card

The kernels compile to PTX with no unresolved symbol, no `f64`, and three
kinds of atomic, on `u32` (add, max, exchange).
Decisions use `f32`. Every such operation in the PTX is rounded by itself
(`add.rn`, `mul.rn`, `div.rn`; no `fma`, no flushing to zero), which leaves a
card no room to decide differently from the CPU, and the cards do not: rivet's
`cuda_encode`, `cuda_many` and `cuda_trace` compare the packets, and all of the
device's memory after every launch, with `HostDevice`'s. The memory differs only
in the order of two lists, which is the order items happened to run in.

Speed, by rivet's `cuda_quality` with nothing else on the card: Big Buck
Bunny, 8-bit 4:2:0, level 27, groups of 16, one tile, no reconstruction
brought back. "Before" is the first version that was exact on cards, which
coded a group at once and searched every reference and tried every block in
full.

| card | clip | before | now |
|---|---|---|---|
| RTX 5060 | 1280x720 | 9.9 to 10.6 fps | 33 to 46 fps |
| RTX 5060 | 1920x1080 | 2.4 and 5.8 fps | 12 to 19 fps |
| GTX 1080 | 1280x720 | 2.0 to 2.1 fps | 15.7 fps |
| GTX 1080 | 1920x1080 | 1.1 fps | 7.7 fps |

The RTX 5060 was in a machine whose CPU was busy with others' work, which is
the spread. Its
picture took 21 ms in a run at 46 fps: 11 ms of the CPU copying the frame out
and launching some 165 kernels, 4 ms waiting for the card, 2 ms starting to
write; and beside that 14 ms a picture of writing, on up to three threads.
So there it is the CPU's launching that limits it first, and the card next.

On the GTX 1080 the kernels are the limit. By kernel, for a 720p picture, with a
wait after every launch (which adds to each; the sum was 85 ms, and a picture
takes 64 ms without the waits): the half and quarter samples
of the search 18 ms, the intra rounds 16 ms, intra modes 8 ms, the predictions
6 ms, the coarse search 6 ms, the search in whole samples 5 ms, quantising 5 ms,
CDEF's trials 4 ms.

What the changes since cost in bits, by the same tool, Bjøntegaard rate over
PSNR-Y at levels 22, 27, 32 and 37:

| clip | frames | against before |
|---|---|---|
| 1280x720 | 40 from 120 | -1.2 % |
| 1280x720 | 40 from 200 | -1.9 % |
| 1920x1080 | 24 from 0 | +1.8 % |
| 1920x1080 | 24 from 120 | +2.9 % |

(Negative is fewer bits.) The narrower search costs bits, and at 720p more
than that is won back by an estimate of intra blocks that knows they are
predicted from reconstructed samples, not from the source. Against rivet's software encoder
at its draft setting the first of those clips takes 24 % more bits. Above
the lowest layers this encoder codes about twice as much for modes,
references and vectors, and takes one reference where the software takes two.

The kernels are compiled when a card first meets them, and the driver keeps the
result: 10 to 15 s on the GTX 1080's machine, up to a minute on the other.

## How it is checked

`src/gpu/enc/tests.rs`, on `HostDevice`, which takes the items of a launch
in a scrambled order and fills new memory with a pattern:

- Every stream is decoded by the software decoder, strictly, and compared
  sample for sample with the reconstruction: flat, noisy, moving, cut and
  screen-like pictures; and settings at random, 40 of them each time and more
  with `AV1_ENC_SEEDS=first..last`.
- The same bytes for any number of threads, the writer's and the device's,
  and with the reconstruction brought back or not; and from samples as from
  frames, for clips of any length with key frames asked for in between.
- A device that fails at each of its calls in turn, and one that changes what
  it gives back: an error or a stream, never a panic.
- A picture of 4096x2320, which has to have two rows of tiles.
- Bytes and quality held to what they were, which is what catches a search
  that finds nothing.
- The bitrate asked for.
- The parameters' sizes (they are uploaded as bytes), and the kernels' own
  statement of the intra edge rules against the decoder's.

Fifteen faults were put in on purpose, one at a time, in every stage from the
source's padding to the vector syntax. Each made a test fail.
