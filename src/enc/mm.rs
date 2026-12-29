//! The 8-bit matrix products of FEAT_I8MM, which stable Rust has no intrinsics for.
//! The assembler is told of the extension here: so they can go into functions that
//! are compiled for NEON alone.

use core::arch::aarch64::*;
use core::arch::asm;

// Not `pure`, or it may run in front of the look at whether the CPU has it: see sve.rs.
macro_rules! product {
    ($name:literal, $s:ident, $a:ident, $b:ident) => {
        asm!(
            ".arch_extension i8mm",
            concat!($name, " {:v}.4s, {:v}.16b, {:v}.16b"),
            inout(vreg) $s, in(vreg) $a, in(vreg) $b, options(nomem, nostack, preserves_flags)
        )
    };
}
/// s + the products of the rows of a and those of b, eight octets each:
/// a0 b0, a0 b1, a1 b0, a1 b1.
///
/// # Safety
/// For a CPU with FEAT_I8MM.
#[inline(always)]
pub(super) unsafe fn smmla(mut s: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: as above; registers only.
    unsafe { product!("smmla", s, a, b) }
    s
}
/// The same for unsigned octets in a.
///
/// # Safety
/// For a CPU with FEAT_I8MM.
#[inline(always)]
pub(super) unsafe fn usmmla(mut s: int32x4_t, a: uint8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: as above; registers only.
    unsafe { product!("usmmla", s, a, b) }
    s
}
