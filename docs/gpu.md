# Reconstruction on a GPU

With the `gpu` feature, a `Decoder` can hand the samples to a device:

```rust,ignore
let mut dec = av1::Decoder::new();
dec.set_device(device);          // Box<dyn av1::gpu::device::Device>
let frames = dec.decode(unit)?;  // the same frames, sample for sample
dec.device_stats();              // launches, bytes, rounds
```

The CPU decodes the syntax. Everything done to samples runs as kernels on
the device: prediction, transforms, deblocking, CDEF, super-resolution and
loop restoration. This is for NVIDIA cards whose NVDEC does not decode AV1.
It uses the card's compute cores and no fixed-function decoder.

Without the feature, or without a call to `set_device`, nothing changes.

## The parts

| file | what it does |
|---|---|
| `src/gpu/device.rs` | the `Device` trait (memory, copies, launches) and `HostDevice`, which runs kernels on the CPU |
| `src/gpu/kernels.rs`, `kernels/tables.rs` | the kernels, `core` only; compiled here for the CPU and by rivet's `crates/cuda-kernels` for the card |
| `src/gpu/lower.rs` | writes a tile's prediction and residuals down as commands while the tile is parsed |
| `src/gpu/frame.rs` | adds the filters' commands, uploads everything once, launches, downloads |

A kernel is a function of the picture's parameters and an item number. The
items of a launch run in any order and none reads what another writes.

## What runs for a frame

1. `av1_tx_rows`, then `av1_tx_columns`: every transform block of the frame,
   into a buffer of residuals.
2. Prediction, in rounds (below). A round launches `av1_inter`, `av1_intra`
   and `av1_add` over the blocks of that round, and leaves out those it has
   no work for. `av1_inter` does compound, masks, warps, overlaps and intra
   block copy; `av1_intra` adds the block's residual itself.
3. `av1_deblock`, twice: vertical edges, then horizontal ones.
4. `av1_cdef`, `av1_upscale` and `av1_restore`, when the frame uses them.

### Rounds

An intra block reads its neighbours, so it cannot be predicted before them.
While a tile is parsed, `lower.rs` keeps for every 4x4 of a plane the round
that writes it. A block goes in the round after the latest one it reads, and
blocks of the same round are launched together. An inter block that reads
only other frames is in the first round. A frame with no intra block takes
one round whatever its size; an intra frame takes about as many as there are
steps along its diagonal of blocks.

Measured on 1080p streams of this crate's encoder:

| frame | launches | upload |
|---|---|---|
| key frame | 543 to 640 | 6.2 to 9.5 MB |
| inter frame | 5 to 15 | 0.5 to 4.9 MB |

Each frame shown is one download of 7 MB (16 bits a sample). Launch overhead
is therefore what a key frame costs, and all-intra streams gain least.

## Memory

Reference frames stay on the device and are not downloaded unless they are
shown. A frame holds its three planes at 16 bits a sample; the filters write
to further planes of the same size, which are pooled and used again. The
commands and coefficients of a frame are one buffer, uploaded once.

The largest stack frame of a kernel on the card is 904 bytes
(`av1_restore`, and 800 more in the box filter it calls), from the `.local`
sizes in the PTX.

## The CPU and the device at the same time

`Decoder::decode` waits for the frames it returns. `Decoder::queue` parses a
unit and launches it, and `Decoder::wait` downloads it: with a few units
queued, the CPU parses the next while the device works on the last.
`Decoder::set_threads` is the number of threads that parse the tiles of a
frame; a frame of one tile is parsed by one thread.

## What is not done on the device

- Film grain is synthesised on the CPU, on the frame downloaded.
- Large scale tile decoding (a tile list) is refused with
  `Error::Unsupported`. Everything else the decoder takes, it takes with a
  device: every profile, 8, 10 and 12 bits, every chroma layout, scaled
  references, super-resolution, lossless, screen content.

## When something fails

A damaged stream gives the errors, and with concealment the frames, that it
gives without a device. If the device itself fails, the decoder returns
`Error::Device` for that unit and every later one, until `set_device` is
called again.

An index out of bounds in a kernel is a panic in a debug build. In a release
build and on the card it reads the last element instead, because a panic
would bring its text formatting into the PTX.

## How it is checked

The tests run the kernels on `HostDevice`, which takes the items of a launch
in a scrambled order and fills new memory with a pattern, so that a kernel
depending on order or on memory it did not write gives a wrong picture.

- `src/gpu/tests.rs`: the committed vectors and streams of this crate's
  encoder (every layout and depth, odd sizes, every inter tool, scaled
  references, screen content, tiles, damaged data), each frame compared with
  the software decoder's. The tests fail if a prediction mode, transform size
  or type, or restoration filter is no longer reached by a stream.
- `src/gpu/tests/kernel_tests.rs`: the transforms and the filters on random
  input against the software ones. No stream in the repository uses
  super-resolution, so this is the only check of `av1_upscale`.
- With `AV1_GPU=1`, `tests/vectors.rs` and `tests/committed_vectors.rs`
  decode through `HostDevice`. CI does this for all the AOMedia vectors.

```bash
cargo test --release --features gpu --lib gpu::
AV1_GPU=1 cargo test --release --features gpu --test vectors
cargo test --release --features gpu --lib cost_at -- --ignored --nocapture
```

The last prints the numbers above. The kernels also compile to PTX with no
unresolved symbol. Through rivet they have run on a GeForce GTX 1080, an RTX
2060 SUPER and an RTX 5060, every frame as from the software decoder; rivet's
`docs/codec-decode.md` ("CUDA cores") has the tests and the speeds.
