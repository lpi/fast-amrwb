//! The filters in front and those of the high band's gain for signals that saturate:
//! what avx2_front.rs and avx2.rs hand on. One exact sum a sample, stopped where the
//! shift behind it saturates (why that is enough: `low_band_quiet`).

use super::avx2_front::{decim8, padded, taps, L_BLOCKS};
use super::filter::HighPass;
use super::front::{Front, L_NEW};
use super::high::{HighBand, Low};
use super::kernels::{Block, L_SUBFR, M};
use super::ops::{hi, sat16};
use crate::avx2::*;
use crate::dec::avx2_synth::syn_28;
use crate::simd::Scalar;
use crate::tables::{HP400_A, HP400_B, HP50_A, HP50_B};
use core::arch::x86_64::*;

/// Can the filter have left this memory? With y = 2^30 or more the exact sum is not
/// that of the C, whose upper half of y wraps.
#[inline(always)]
fn own(m: &HighPass) -> bool {
    let within = |y: i32| (y.wrapping_add(1 << 30) as u32) < 1 << 31;
    within(m.y1) & within(m.y2)
}
/// A step of `HighPass::run`: the output's 32 bits before the rounding.
#[inline(always)]
fn step<const SHIFT: u32>(m: &mut HighPass, x: i16, a: &[i16; 3], b: &[i16; 3]) -> i32 {
    // b = b0 * (1, -2, 1)
    let d = x as i64 - 2 * m.x0 as i64 + m.x1 as i64;
    let l = 8192 + m.y1 as i64 * a[1] as i64 + m.y2 as i64 * a[2] as i64 + d * ((b[0] as i64) << 15);
    let l = (l >> 14) << SHIFT;
    let mut y = l as i32;
    if y as i64 != l {
        keep_branch();
        y = if l < 0 { i32::MIN } else { i32::MAX };
    }
    *m = HighPass { y1: y >> 1, y2: m.y1, x0: x, x1: m.x0 };
    y
}
#[inline(always)]
fn hp50(m: &mut HighPass, x: i16) -> i16 {
    sat16(((step::<2>(m, x, &HP50_A, &HP50_B) >> 14) + 1) >> 1)
}
#[inline(always)]
fn hp400(m: &mut HighPass, x: i16) -> i16 {
    hi(step::<1>(m, x, &HP400_A, &HP400_B).wrapping_add(0x8000))
}

/// `HighBand::low_band_enc`
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub fn low_band(a: &[i16; M + 1], e: &[i32; L_SUBFR], m: &mut Low) -> Block {
    if !own(&m.hp50) || !own(&m.hp400) {
        return Scalar.low_band_enc(a, e, m);
    }
    let mut syn = core::array::from_fn(|i| ((m.syn_hi[i] as i32) << 12) + m.syn_lo[i] as i32);
    let (mut y, mut h, mut g) = (m.deemph as i64, m.hp50, m.hp400);
    let mut out = [0; L_SUBFR];
    syn_28(a, e, &mut syn, |n, v| {
        // the C saturates v << 7 first: such a sum is past 16 bits with or without that
        let l = (((v as i64) << 7) + 0x4000 + y * 22282) >> 15;
        y = l;
        if l != l as i16 as i64 {
            keep_branch();
            y = if l < 0 { -32768 } else { 32767 };
        }
        out[n] = hp400(&mut g, hp50(&mut h, y as i16));
    });
    m.syn_hi = syn.map(|y| (y >> 12) as i16);
    m.syn_lo = syn.map(|y| (y & 0xfff) as i16);
    (m.deemph, m.hp50, m.hp400) = (y as i16, h, g);
    out
}

/// `Front::input`
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub fn input(pcm: &[i16; 320], mem: &mut [i16; 30], hp: &mut HighPass) -> [i16; L_NEW] {
    if !own(hp) {
        return Scalar.input(pcm, mem, hp);
    }
    let (x, c) = (padded(pcm, mem), taps());
    let mut y = [0i16; L_BLOCKS];
    for (m, y) in y.chunks_exact_mut(8).enumerate() {
        let (l, h) = halves(decim8(at(x.as_flattened(), 0), &c, m));
        st8(at_mut(y, 0), _mm_packs_epi32(l, h));
    }
    let y: &mut [i16; L_NEW] = y.first_chunk_mut().unwrap();
    let (frame, ahead) = y.split_at_mut(256);
    for y in frame {
        *y = hp50(hp, *y);
    }
    let mut h = *hp;
    for y in ahead {
        *y = hp50(&mut h, *y);
    }
    mem.copy_from_slice(&pcm[290..]);
    *y
}
