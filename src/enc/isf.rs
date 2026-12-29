//! ISF quantisers: two-stage split VQ for speech, split VQ for comfort noise.

use super::front::Book;
use super::kernels::{Kernels, M};
use super::ops::*;
use super::vq::{Padded, Second, Sub};
use super::vq_first::{FIRST_1, FIRST_2};
use crate::dec::lpc::row;
use crate::tables::*;

pub const ISF_GAP: i16 = 128;
pub const MU: i16 = 10923;

macro_rules! books {
    ($($name:ident: $n:literal, $len:literal, $rows:ident;)*) => { $( static $name: Book<$n, $len> = Book::new(&$rows); )* };
}
books! {
    N1: 2, 128, DICO1_ISF_NOISE;
    N2: 3, 192, DICO2_ISF_NOISE;
    N3: 3, 192, DICO3_ISF_NOISE;
    N4: 4, 128, DICO4_ISF_NOISE;
    N5: 4, 128, DICO5_ISF_NOISE;
}

/// The second stage behind B1 and B2, at 46 and at 36 bits.
pub type Low46 = Second<9, Sub<3, 8, 0>, Sub<3, 16, 3>, Sub<3, 16, 6>>;
pub type High46 = Second<7, Sub<3, 4, 0>, Sub<4, 4, 3>, ()>;
pub type Low36 = Second<9, Sub<5, 16, 0>, Sub<4, 16, 5>, ()>;
pub type High36 = Second<7, Sub<7, 8, 0>, (), ()>;
pub static LOW_46: Low46 = Second { first: &DICO1_ISF, parts: (Sub::new(&DICO21_ISF), Sub::new(&DICO22_ISF), Sub::new(&DICO23_ISF)) };
pub static HIGH_46: High46 = Second { first: &DICO2_ISF, parts: (Sub::new(&DICO24_ISF), Sub::new(&DICO25_ISF), ()) };
pub static LOW_36: Low36 = Second { first: &DICO1_ISF, parts: (Sub::new(&DICO21_ISF_36B), Sub::new(&DICO22_ISF_36B), ()) };
pub static HIGH_36: High36 = Second { first: &DICO2_ISF, parts: (Sub::new(&DICO23_ISF_36B), (), ()) };

#[inline(always)]
fn part<const N: usize>(x: &[i16], o: usize) -> &[i16; N] {
    x[o..o + N].first_chunk().unwrap()
}
#[inline(always)]
fn vq<const N: usize, const LEN: usize, K: Kernels>(k: K, x: &[i16], o: usize, book: &'static Book<N, LEN>) -> (i16, i32) {
    let (i, d) = k.nearest(part(x, o), book);
    (i as i16, d)
}

/// Prediction residual of the ISFs: the first nine values and the other seven, zeros
/// behind them.
fn predict(isf: &[i16; M], past: &[i16; M]) -> [Padded; 2] {
    let r = |i: usize| sub(sub(isf[i], MEAN_ISF[i]), mult(MU, past[i]));
    let (l, h): ([i16; 8], [i16; 8]) = (core::array::from_fn(r), core::array::from_fn(|i| r(8 + i)));
    [
        core::array::from_fn(|i| {
            if i < 8 {
                l[i]
            } else if i == 8 {
                h[0]
            } else {
                0
            }
        }),
        core::array::from_fn(|i| if i < 7 { h[i + 1] } else { 0 }),
    ]
}

/// `Qpisf_2s_46b`: quantises `isf` in place; indices of 8, 8, 6, 7, 7, 5, 5 bits.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn quant_46b<K: Kernels>(k: K, isf: &mut [i16; M], past: &mut [i16; M]) -> [i16; 7] {
    let x = predict(isf, past);
    let kept = k.survivors2(&x, &FIRST_1, &FIRST_2);
    let [s0, a, b, c] = k.second(&LOW_46, &x[0], &kept[0]);
    let [s1, d, e, _] = k.second(&HIGH_46, &x[1], &kept[1]);
    let ind = [s0, s1, a, b, c, d, e];
    k.dequant_46b(&ind, isf, past);
    ind
}
pub fn dequant_46b(ind: &[i16; 7], isf: &mut [i16; M], past: &mut [i16; M]) {
    dequant(
        ind,
        &[
            (0, row::<3>(&DICO21_ISF, ind[2])),
            (3, row::<3>(&DICO22_ISF, ind[3])),
            (6, row::<3>(&DICO23_ISF, ind[4])),
            (9, row::<3>(&DICO24_ISF, ind[5])),
            (12, row::<4>(&DICO25_ISF, ind[6])),
        ],
        isf,
        past,
    );
}

/// `Qpisf_2s_36b`: indices of 8, 8, 7, 7, 6 bits.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn quant_36b<K: Kernels>(k: K, isf: &mut [i16; M], past: &mut [i16; M]) -> [i16; 5] {
    let x = predict(isf, past);
    let kept = k.survivors2(&x, &FIRST_1, &FIRST_2);
    let [s0, a, b, _] = k.second(&LOW_36, &x[0], &kept[0]);
    let [s1, c, ..] = k.second(&HIGH_36, &x[1], &kept[1]);
    let ind = [s0, s1, a, b, c];
    k.dequant_36b(&ind, isf, past);
    ind
}
pub fn dequant_36b(ind: &[i16; 5], isf: &mut [i16; M], past: &mut [i16; M]) {
    dequant(
        ind,
        &[(0, row::<5>(&DICO21_ISF_36B, ind[2])), (5, row::<4>(&DICO22_ISF_36B, ind[3])), (9, row::<7>(&DICO23_ISF_36B, ind[4]))],
        isf,
        past,
    );
}

/// `Dpisf_2s_46b` / `_36b` on the encoder's side: every sum saturates.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn dequant(ind: &[i16], split: &[(usize, &[i16])], isf: &mut [i16; M], past: &mut [i16; M]) {
    let mut r = [0i16; M];
    r[..9].copy_from_slice(row::<9>(&DICO1_ISF, ind[0]));
    r[9..].copy_from_slice(row::<7>(&DICO2_ISF, ind[1]));
    for &(o, d) in split {
        for (r, d) in r[o..].iter_mut().zip(d) {
            *r = add(*r, *d);
        }
    }
    for i in 0..M {
        isf[i] = add(add(r[i], MEAN_ISF[i]), mult(MU, past[i]));
    }
    *past = r;
    reorder(isf);
}

/// `Reorder_isf`
pub fn reorder(isf: &mut [i16; M]) {
    let mut min = ISF_GAP;
    for v in &mut isf[..M - 1] {
        *v = (*v).max(min);
        min = v.wrapping_add(ISF_GAP);
    }
}

/// `Qisf_ns`: comfort-noise ISFs in place; indices of 6, 6, 6, 5, 5 bits.
pub fn quant_noise<K: Kernels>(k: K, isf: &mut [i16; M]) -> [i16; 5] {
    let r: [i16; M] = core::array::from_fn(|i| sub(isf[i], MEAN_ISF_NOISE[i]));
    let ind = [vq(k, &r, 0, &N1).0, vq(k, &r, 2, &N2).0, vq(k, &r, 5, &N3).0, vq(k, &r, 8, &N4).0, vq(k, &r, 12, &N5).0];
    *isf = crate::dec::lpc::disf_ns(&ind);
    ind
}
