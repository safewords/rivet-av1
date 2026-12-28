//! Reconstruction on a GPU: the syntax is decoded on the CPU, and what it
//! says to do to the samples is recorded and run as kernels on a
//! [`device::Device`].

pub mod device;
