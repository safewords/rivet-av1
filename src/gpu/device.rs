//! The device a GPU reconstruction runs on, as the codec sees it: memory,
//! copies, and kernels launched over a range of work items.
//!
//! A kernel is a plain function of its parameters and one work item's index
//! ([`Kernel::host`]): no shared memory, no barriers, no order between the
//! items of one launch. The same source is compiled to PTX for an NVIDIA
//! card (rivet's `crates/cuda`) and natively here, where [`HostDevice`]
//! runs it on the CPU. The host device is what the conformance tests drive:
//! it takes the items of a launch in a scrambled order, so a kernel whose
//! items depend on each other gives a wrong picture in a test rather than
//! only on a card.
//!
//! This file is the same in rivet-h26x and rivet-av1.

/// What a device call failed with, in words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceError(pub String);

impl std::fmt::Display for DeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DeviceError {}

/// The result of a device call.
pub type DeviceResult<T> = Result<T, DeviceError>;

/// A block of device memory. Freed only by [`Device::free`] or with the
/// device; `ptr` is an address the kernels can use and the CPU may not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Buf {
    /// The device address.
    pub ptr: u64,
    /// The size in bytes.
    pub len: usize,
}

/// A kernel: its PTX entry point's name and its body on the host.
#[derive(Clone, Copy)]
pub struct Kernel {
    /// The entry point: `name(params: *const P, first: u32, count: u32)`.
    pub name: &'static str,
    /// The body for one item.
    ///
    /// # Safety
    /// `params` points at the kernel's parameter block, whose addresses are
    /// valid for what the kernel reads and writes.
    pub host: unsafe fn(params: *const u8, item: u32),
}

/// A copy out of device memory that [`Device::read`] began.
#[derive(Debug, PartialEq, Eq)]
pub struct Read {
    /// Which of the device's.
    pub id: u64,
    /// The size in bytes.
    pub len: usize,
}

/// Memory and launches. Calls take effect in the order they are made; only
/// [`Device::download`], [`Device::take`] and [`Device::finish`] have to wait
/// for them.
pub trait Device: Send {
    /// Allocates `len` bytes, aligned to 256, contents undefined.
    ///
    /// # Errors
    /// When the device cannot give the memory.
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf>;
    /// Frees a buffer once the calls before this one are done with it.
    fn free(&mut self, buf: Buf);
    /// Copies `data` to `offset` bytes into `dst`. `data` may be reused as
    /// soon as this returns.
    ///
    /// # Errors
    /// When the range is not inside a buffer that is allocated, or the device
    /// has failed.
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()>;
    /// Sets `len` bytes from `offset` to `value`.
    ///
    /// # Errors
    /// As [`Device::upload`].
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()>;
    /// Copies from `offset` bytes into `src`, after everything before it.
    ///
    /// # Errors
    /// As [`Device::upload`], a launch before it that failed included.
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()>;
    /// Begins copying `len` bytes from `offset` bytes into `src`, as they are
    /// after everything before this call, and does not wait for them. Calls
    /// after it (another picture's launches) run on while the copy is
    /// waited for.
    ///
    /// # Errors
    /// As [`Device::upload`].
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read>;
    /// Whether [`Device::take`] would give `read` without waiting. A device
    /// that cannot tell says that it would.
    ///
    /// # Errors
    /// When the device has failed; as it is here, never.
    fn arrived(&mut self, _read: &Read) -> DeviceResult<bool> {
        Ok(true)
    }
    /// Waits for a copy, and for no call made after its [`Device::read`], and
    /// gives its bytes to `out`, which is as long as it is. Copies may be
    /// taken in any order; one never taken is dropped with the device.
    ///
    /// # Errors
    /// When `read` was taken before or `out` is not of its length, or the
    /// device has failed.
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()>;
    /// Runs `kernel` for the items `first..first + count`, in no order. The
    /// parameter block is `params`, in device memory; a launch sees it as it
    /// was when the launch was made.
    ///
    /// # Errors
    /// When `params` is not a buffer that is allocated, or the device does not
    /// take the launch. (What goes wrong in it later, a call that waits says.)
    fn run(&mut self, kernel: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()>;
    /// Waits for everything, and reports what failed.
    ///
    /// # Errors
    /// When something before it failed.
    fn finish(&mut self) -> DeviceResult<()>;
}

/// The bytes of plain `#[repr(C)]` values, for [`Device::upload`].
///
/// # Safety
/// `T` has no padding (a padding byte is uninitialised memory).
pub unsafe fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// The CPU as a device: buffers are ordinary memory, and a launch is a loop
/// over the items in a scrambled order, on `threads` threads.
pub struct HostDevice {
    threads: usize,
    bufs: std::collections::HashMap<u64, Box<[Block]>>,
    reads: std::collections::HashMap<u64, Vec<u8>>,
    next_read: u64,
    launches: u64,
    items: u64,
}

/// The unit buffers are made of, for their alignment.
#[derive(Clone, Copy)]
#[repr(C, align(256))]
struct Block([u8; 256]);

impl HostDevice {
    /// A device that runs its launches on `threads` threads.
    #[must_use]
    pub fn new(threads: usize) -> Self {
        HostDevice {
            threads: threads.max(1),
            bufs: std::collections::HashMap::new(),
            reads: std::collections::HashMap::new(),
            next_read: 0,
            launches: 0,
            items: 0,
        }
    }

    /// Launches made, and items run by them, so far.
    #[must_use]
    pub fn counts(&self) -> (u64, u64) {
        (self.launches, self.items)
    }

    fn at(&self, b: Buf, offset: usize, len: usize) -> DeviceResult<*mut u8> {
        let ok = self.bufs.contains_key(&b.ptr)
            && offset.checked_add(len).is_some_and(|end| end <= b.len);
        if !ok {
            return Err(DeviceError(format!(
                "{len} bytes at {offset} of a buffer of {} at {:#x}",
                b.len, b.ptr
            )));
        }
        Ok((b.ptr as usize + offset) as *mut u8)
    }
}

/// A stride prime to `n`, near its golden section: `i * stride % n` visits
/// every item once, neighbours far apart.
fn scramble(n: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let mut s = (n * 618 / 1000).max(1);
    while gcd(s, n) != 1 {
        s += 1;
    }
    s
}

impl Device for HostDevice {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        // Not zero: a kernel that reads what nothing wrote should show.
        let mut mem = vec![Block([0xA5; 256]); len.div_ceil(256).max(1)].into_boxed_slice();
        let ptr = mem.as_mut_ptr() as u64;
        self.bufs.insert(ptr, mem);
        Ok(Buf { ptr, len })
    }

    fn free(&mut self, buf: Buf) {
        self.bufs.remove(&buf.ptr);
    }

    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        let p = self.at(dst, offset, data.len())?;
        // SAFETY: `at` checked the range; `data` is not device memory.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        Ok(())
    }

    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        let p = self.at(dst, offset, len)?;
        // SAFETY: `at` checked the range.
        unsafe { std::ptr::write_bytes(p, value, len) };
        Ok(())
    }

    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        let p = self.at(src, offset, out.len())?;
        // SAFETY: `at` checked the range; `out` is not device memory.
        unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        let mut bytes = vec![0; len];
        self.download(src, offset, &mut bytes)?;
        let id = self.next_read;
        self.next_read += 1;
        self.reads.insert(id, bytes);
        Ok(Read { id, len })
    }

    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        match self.reads.remove(&read.id) {
            Some(bytes) if bytes.len() == out.len() => {
                out.copy_from_slice(&bytes);
                Ok(())
            }
            _ => Err(DeviceError(format!(
                "{} bytes for a copy of {} bytes",
                out.len(),
                read.len
            ))),
        }
    }

    fn run(&mut self, kernel: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        let params = self.at(params, 0, params.len)? as usize;
        self.launches += 1;
        self.items += u64::from(count);
        if count == 0 {
            return Ok(());
        }
        let (n, stride) = (u64::from(count), scramble(u64::from(count)));
        let body = kernel.host;
        let part = |range: std::ops::Range<u64>| {
            for i in range {
                let item = first + (i * stride % n) as u32;
                // SAFETY: the caller of `run` vouches for the parameter
                // block, as `Kernel::host` asks.
                unsafe { body(params as *const u8, item) };
            }
        };
        let threads = self.threads.min(count.div_ceil(64) as usize);
        if threads <= 1 {
            part(0..n);
            return Ok(());
        }
        std::thread::scope(|s| {
            for t in 0..threads as u64 {
                let part = &part;
                let t0 = n * t / threads as u64;
                let t1 = n * (t + 1) / threads as u64;
                s.spawn(move || part(t0..t1));
            }
        });
        Ok(())
    }

    fn finish(&mut self) -> DeviceResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_runs_every_item_once() {
        #[repr(C)]
        struct P {
            out: u64,
        }
        #[allow(
            clippy::cast_ptr_alignment,
            reason = "a buffer's start, which `alloc` aligns to 256"
        )]
        unsafe fn body(p: *const u8, item: u32) {
            unsafe {
                let p = &*p.cast::<P>();
                *(p.out as *mut u32).add(item as usize) += item + 1;
            }
        }
        const K: Kernel = Kernel {
            name: "test",
            host: body,
        };
        for n in [1u32, 2, 3, 64, 65, 1000, 4096] {
            let mut d = HostDevice::new(4);
            let out = d.alloc(4 * (n as usize + 5)).unwrap();
            d.fill(out, 0, out.len, 0).unwrap();
            let p = d.alloc(8).unwrap();
            d.upload(p, 0, &out.ptr.to_ne_bytes()).unwrap();
            d.run(&K, p, 5, n).unwrap();
            let mut got = vec![0u8; out.len];
            d.download(out, 0, &mut got).unwrap();
            for (i, b) in got.as_chunks::<4>().0.iter().enumerate() {
                let want = if i < 5 { 0 } else { i as u32 + 1 };
                assert_eq!(u32::from_ne_bytes(*b), want, "item {i} of {n}");
            }
        }
    }

    #[test]
    fn a_read_is_of_the_time_it_began() {
        let mut d = HostDevice::new(1);
        let b = d.alloc(16).unwrap();
        d.fill(b, 0, 16, 1).unwrap();
        let one = d.read(b, 4, 8).unwrap();
        d.fill(b, 0, 16, 2).unwrap();
        let two = d.read(b, 0, 16).unwrap();
        d.free(b);
        let mut got = [0; 16];
        d.take(two, &mut got).unwrap();
        assert_eq!(got, [2; 16]);
        d.take(one, &mut got[..8]).unwrap();
        assert_eq!(got[..8], [1; 8]);
        assert!(d.read(b, 0, 1).is_err());
    }

    #[test]
    fn a_copy_out_of_bounds_is_refused() {
        let mut d = HostDevice::new(1);
        let b = d.alloc(16).unwrap();
        assert!(d.upload(b, 8, &[0; 9]).is_err());
        assert!(d.download(b, usize::MAX, &mut [0; 1]).is_err());
        d.free(b);
        assert!(d.upload(b, 0, &[0; 1]).is_err());
    }
}
