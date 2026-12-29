//! Reconstruction on a GPU: the syntax is decoded on the CPU, and what it
//! says to do to the samples is recorded and run as kernels on a
//! [`device::Device`].
//!
//! `lower.rs` writes a tile's prediction and residuals down as commands,
//! `frame.rs` adds the post-filters', puts a picture's commands in the
//! device's memory in one upload and launches the kernels of `kernels.rs`
//! over them. `docs/gpu.md` has the whole design.

#[cfg(feature = "encoder")]
pub(crate) mod enc;
pub(crate) mod frame;
pub(crate) mod kernels;
pub(crate) mod lower;
#[cfg(test)]
mod tests;

/// The device: `rivet-gpu`'s, at the path it had when each codec had its own.
pub use ::gpu::device;
pub(crate) use frame::{DeviceFrame, Gpu};

/// What a decoder has had its device do, so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Frames reconstructed.
    pub frames: u64,
    /// Kernels launched.
    pub launches: u64,
    /// Work items they ran.
    pub items: u64,
    /// Rounds of launches the prediction of the frames took: 1 a frame when
    /// nothing in it is predicted from the frame itself.
    pub levels: u64,
    /// Bytes uploaded.
    pub uploaded: u64,
    /// Bytes downloaded.
    pub downloaded: u64,
}
