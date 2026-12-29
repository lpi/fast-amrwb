//! Which kernels a codec instance runs: chosen once, when it is made.

/// Portable code.
#[derive(Clone, Copy)]
pub struct Scalar;

/// Proof that this CPU has NEON: only [`Simd::detect`] and [`Simd::plain_neon`]
/// make one.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub struct Neon {
    /// The CPU has the 8-bit matrix products too (FEAT_I8MM: Neoverse V1 and
    /// later). Kernels that use them have a plain version for the other CPUs.
    i8mm: bool,
    /// ... and SVE (Neoverse V1 and later).
    sve: bool,
}
/// Proof that this CPU has SVE.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct Sve(());
#[cfg(target_arch = "aarch64")]
impl Neon {
    #[inline(always)]
    pub(crate) fn i8mm(self) -> bool {
        self.i8mm
    }
    #[inline(always)]
    pub(crate) fn sve(self) -> Option<Sve> {
        self.sve.then_some(Sve(()))
    }
}

/// Proof that this CPU has AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE and POPCNT, what
/// every x86_64 server since Haswell and Zen has: only [`Simd::detect`] makes one.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Avx2(());

#[derive(Clone, Copy)]
pub enum Simd {
    Scalar(Scalar),
    #[cfg(target_arch = "aarch64")]
    Neon(Neon),
    #[cfg(target_arch = "x86_64")]
    Avx2(Avx2),
}

impl Simd {
    pub fn scalar() -> Self {
        Self::Scalar(Scalar)
    }
    /// NEON or AVX2 when the CPU has it, scalar otherwise.
    pub fn detect() -> Self {
        #[cfg(all(target_arch = "aarch64", feature = "std"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self::Neon(Neon { i8mm: std::arch::is_aarch64_feature_detected!("i8mm"), sve: std::arch::is_aarch64_feature_detected!("sve") });
        }
        #[cfg(all(target_arch = "aarch64", not(feature = "std"), target_feature = "neon"))]
        return Self::Neon(Neon { i8mm: cfg!(target_feature = "i8mm"), sve: cfg!(target_feature = "sve") });
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("lzcnt")
            && std::arch::is_x86_feature_detected!("movbe")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            return Self::Avx2(Avx2(()));
        }
        #[allow(unreachable_code)]
        Self::scalar()
    }
    /// What `detect` returns on a CPU with NEON and nothing on top: for tests.
    #[doc(hidden)]
    pub fn plain_neon() -> Self {
        match Self::detect() {
            #[cfg(target_arch = "aarch64")]
            Self::Neon(_) => Self::Neon(Neon { i8mm: false, sve: false }),
            s => s,
        }
    }
    /// What `detect` returns on a CPU with NEON and I8MM but no SVE, such as Apple's:
    /// for tests on one that has both.
    #[doc(hidden)]
    pub fn no_sve() -> Self {
        match Self::detect() {
            #[cfg(target_arch = "aarch64")]
            Self::Neon(k) => Self::Neon(Neon { sve: false, ..k }),
            s => s,
        }
    }
    /// The kernels called `name` (see [`Simd::name`]) if this CPU can run them.
    pub(crate) fn supported(name: &str) -> Option<Self> {
        let best = Self::detect();
        #[cfg(target_arch = "aarch64")]
        if let Self::Neon(Neon { i8mm, sve }) = best {
            // every part of what the CPU has, and nothing else
            for (i, s) in [(false, false), (true, false), (false, true), (true, true)] {
                let k = Self::Neon(Neon { i8mm: i, sve: s });
                if (i8mm || !i) && (sve || !s) && k.name() == name {
                    return Some(k);
                }
            }
        }
        [Self::scalar(), best].into_iter().find(|k| k.name() == name)
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar(_) => "scalar",
            #[cfg(target_arch = "aarch64")]
            Self::Neon(k) => match (k.i8mm, k.sve) {
                (false, false) => "neon",
                (true, false) => "neon+i8mm",
                (false, true) => "neon+sve",
                (true, true) => "neon+i8mm+sve",
            },
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(_) => "avx2",
        }
    }
}

/// A buffer whose blocks of 16 octets lie in one cache line each: a load or store
/// across two takes the time of two.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(crate) struct Aligned<T>(pub(crate) T);
impl<T> core::ops::Deref for Aligned<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}
impl<T> core::ops::DerefMut for Aligned<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Run `$body` with `$k` bound to the kernels of `$simd`. `$avx2` is what to run
/// instead with those for AVX2: a function compiled for such a CPU, which has all
/// of a frame inlined in it.
macro_rules! with_simd {
    ($simd:expr, $k:ident => $body:expr, $avx2:expr) => {
        match $simd {
            $crate::simd::Simd::Scalar($k) => $body,
            #[cfg(target_arch = "aarch64")]
            $crate::simd::Simd::Neon($k) => $body,
            #[cfg(target_arch = "x86_64")]
            $crate::simd::Simd::Avx2($k) => $avx2,
        }
    };
}
pub(crate) use with_simd;

/// `x`, as something the compiler knows nothing about.
#[inline(always)]
#[cfg(target_arch = "x86_64")]
fn unseen(mut x: usize) -> usize {
    // SAFETY: an empty instruction sequence; hands `x` back as it is.
    unsafe { core::arch::asm!("/* {0} */", inlateout(reg) x, options(pure, nomem, nostack, preserves_flags)) }
    x
}
/// Zero for a buffer. On x86_64 LLVM does not see that it is one, as it would call `memset`:
/// that of musl takes some 50 cycles to start, longer than the stores do.
#[inline(always)]
pub(crate) fn zero() -> i16 {
    #[cfg(target_arch = "x86_64")]
    return unseen(0) as i16;
    #[cfg(not(target_arch = "x86_64"))]
    0
}
/// Moves the last `N` of `x` to its start. On x86_64 in blocks and without `memmove`, as above.
#[inline(always)]
pub(crate) fn last_to_start<const N: usize>(x: &mut [i16]) {
    let from = x.len() - N;
    #[cfg(target_arch = "x86_64")]
    {
        // each block is read before it is written, and they go upwards
        for i in 0..N / 64 {
            let v: [i16; 64] = *x[from + 64 * unseen(i)..].first_chunk().unwrap();
            x[64 * i..64 * i + 64].copy_from_slice(&v);
        }
        x.copy_within(from + N / 64 * 64.., N / 64 * 64);
    }
    #[cfg(not(target_arch = "x86_64"))]
    x.copy_within(from.., 0);
}
/// `to` = `from`, likewise.
#[inline(always)]
pub(crate) fn copy<const N: usize>(to: &mut [i16; N], from: &[i16; N]) {
    #[cfg(target_arch = "x86_64")]
    {
        let (to, to_end) = to.as_chunks_mut::<64>();
        let (from, from_end) = from.as_chunks::<64>();
        for (i, to) in to.iter_mut().enumerate() {
            *to = from[unseen(i)];
        }
        to_end.copy_from_slice(from_end);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        *to = *from;
    }
}

/// Keeps a rarely taken path a predicted branch: as a conditional select it
/// would add its latency to every step of a recursive filter.
#[inline(always)]
pub(crate) fn keep_branch() {
    // SAFETY: an empty instruction sequence; touches no register or memory.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    unsafe {
        core::arch::asm!("", options(nomem, nostack, preserves_flags))
    }
}

/// `x`, as a value the compiler cannot look into. In a recursion it keeps the
/// sum in the order written: what is known early first, the newest output last.
/// Reassociated, the newest would wait for the others.
#[inline(always)]
#[cfg(target_arch = "aarch64")]
pub(crate) fn seal64(mut x: i64) -> i64 {
    // SAFETY: an empty instruction sequence; `x` stays as it is.
    unsafe { core::arch::asm!("/* {0:x} */", inlateout(reg) x, options(pure, nomem, nostack, preserves_flags)) }
    x
}
