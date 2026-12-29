//! From the weighted speech to its half rate in one pass over transposed samples.

use super::kernels::L_SUBFR;
use super::neon::transpose8;
use crate::neon::*;
use crate::tables::H_FIR;
use core::arch::aarch64::*;

/// Sample r of the stretches 0..8, 8..16, 16..24 and 24..32, of eight samples each.
type Row = [int16x8_t; 4];

/// No output above this: y + (y * REST >> 15) fits in 16 bits.
const MOST: u16 = 24094;
/// 2^16 * 0.68 - 2^15
const REST: i16 = 11796;
const _: () = {
    // of both signs; the sum grows with y
    let (y, rest) = (MOST as i32, REST as i32);
    assert!(y + ((y * rest) >> 15) <= 32767 && -y + ((-y * rest) >> 15) >= -32768);
};
/// 2^15 * 0.68^8
const FAR: i16 = 1498;
/// 2^15 * 0.68^(8 - r) / 2: what sample r of a stretch adds to its last output.
static TAIL: [i16; 8] = {
    let mut t = [0; 8];
    let (mut r, mut c) = (8, 16384i64 << 16);
    while r > 0 {
        r -= 1;
        t[r] = ((c + 0x8000) >> 16) as i16;
        c = (c * 22282) >> 15;
    }
    t
};

/// (2^15 x + 2 * 22282 y + 2^15) >> 16 = (x + ((2^15 + REST) y >> 15) + 1) >> 1: the
/// floor of a floor. `vrhaddq` has the 17th bit.
#[inline]
#[target_feature(enable = "neon")]
fn step(x: &Row, y: &Row) -> Row {
    let f = |i: usize| vrhaddq_s16(x[i], vqaddq_s16(y[i], vqdmulhq_n_s16(y[i], REST)));
    [f(0), f(1), f(2), f(3)]
}
/// A row moved on by one stretch, `first` in front.
#[inline]
#[target_feature(enable = "neon")]
fn shift(y: &Row, first: i16) -> Row {
    [vextq_s16::<7>(vdupq_n_s16(first), y[0]), vextq_s16::<7>(y[0], y[1]), vextq_s16::<7>(y[1], y[2]), vextq_s16::<7>(y[2], y[3])]
}

/// `Kernels::weighted_half`. `None`, with nothing changed, if an output may be above `MOST`.
///
/// The recursion y[i] = round(x[i] / 2 + 0.68 * y[i - 1]) in 32 stretches of 8 at once. Each
/// needs the last output of the one before. It starts from an estimate, usually right or off
/// by one; then all start again from the outputs found, until every stretch meets what it
/// had. From there on it is the same, as an output depends on its input and the output before
/// only. So the last round has started every stretch from the final output of the one before.
///
/// No step has saturated if no output and not `mem` is above `MOST`, as each step takes one.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn weighted_half(x: &mut [i16; 4 * L_SUBFR], mem: &mut i16, past: &mut [i16; 3]) -> Option<i16> {
    let z = [vdupq_n_s16(0); 4];
    let mut rows: [Row; 8] = [z; 8];
    for k in 0..4 {
        let v = |j: usize| ld8(at(x, 64 * k + 8 * j));
        let v = transpose8(&[v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7)]);
        for (row, v) in rows.iter_mut().zip(v) {
            row[k] = v;
        }
    }

    // the estimate: the samples of a stretch, and 0.68^8 of its own start, twice
    let mut e = z;
    for (k, e) in e.iter_mut().enumerate() {
        let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for (row, &c) in rows.iter().zip(&TAIL) {
            a = vmlal_n_s16(a, vget_low_s16(row[k]), c);
            b = vmlal_high_n_s16(b, row[k], c);
        }
        *e = vqrshrn_high_n_s32::<15>(vqrshrn_n_s32::<15>(a), b);
    }
    let mut y = e;
    for _ in 0..2 {
        let p = shift(&y, *mem);
        for i in 0..4 {
            y[i] = vqaddq_s16(e[i], vqrdmulhq_n_s16(p[i], FAR));
        }
    }

    y = shift(&y, *mem);
    let mut out = [z; 8];
    for (o, x) in out.iter_mut().zip(&rows) {
        y = step(x, &y);
        *o = y;
    }
    'all: loop {
        y = shift(&y, *mem);
        for (r, (o, x)) in out.iter_mut().zip(&rows).enumerate() {
            y = step(x, &y);
            let old = core::mem::replace(o, y);
            if r % 4 == 3 {
                let d = |i: usize| veorq_s16(old[i], y[i]);
                let d = vorrq_s16(vorrq_s16(d(0), d(1)), vorrq_s16(d(2), d(3)));
                if vmaxvq_u16(vreinterpretq_u16_s16(d)) == 0 {
                    break 'all;
                }
            }
        }
    }

    let mut most = vdupq_n_s16(0);
    for v in out.as_flattened() {
        most = vmaxq_s16(most, vqabsq_s16(*v));
    }
    let most = vmaxvq_s16(most);
    if most as u16 > MOST || mem.unsigned_abs() > MOST {
        return None;
    }

    // low pass, every other sample: from the rows r - 3 to r + 1
    let [p5, p6, p7] = [5, 6, 7].map(|r| shift(&out[r], past[r - 5]));
    let o = &out;
    let low = |a: &Row, b: &Row, c: &Row, d: &Row, e: &Row| -> Row {
        let f = |i: usize| {
            let (a, b, c, d, e) = (a[i], b[i], c[i], d[i], e[i]);
            let own = |c, ae, bd| vmlaq_n_s32(vmlaq_n_s32(c, ae, H_FIR[0] as i32), bd, H_FIR[1] as i32);
            let lo =
                own(vmull_n_s16(vget_low_s16(c), H_FIR[2]), vaddl_s16(vget_low_s16(a), vget_low_s16(e)), vaddl_s16(vget_low_s16(b), vget_low_s16(d)));
            let hi = own(vmull_high_n_s16(c, H_FIR[2]), vaddl_high_s16(a, e), vaddl_high_s16(b, d));
            vrshrn_high_n_s32::<15>(vrshrn_n_s32::<15>(lo), hi)
        };
        [f(0), f(1), f(2), f(3)]
    };
    let r = [
        low(&p5, &p6, &p7, &o[0], &o[1]),
        low(&p7, &o[0], &o[1], &o[2], &o[3]),
        low(&o[1], &o[2], &o[3], &o[4], &o[5]),
        low(&o[3], &o[4], &o[5], &o[6], &o[7]),
    ];
    for k in 0..4 {
        let (a, b, c, d) = (r[0][k], r[1][k], r[2][k], r[3][k]);
        let (ac, bd) = (vzip1q_s16(a, c), vzip1q_s16(b, d));
        st8(at_mut(x, 32 * k), vzip1q_s16(ac, bd));
        st8(at_mut(x, 32 * k + 8), vzip2q_s16(ac, bd));
        let (ac, bd) = (vzip2q_s16(a, c), vzip2q_s16(b, d));
        st8(at_mut(x, 32 * k + 16), vzip1q_s16(ac, bd));
        st8(at_mut(x, 32 * k + 24), vzip2q_s16(ac, bd));
    }
    *past = [5, 6, 7].map(|r| vgetq_lane_s16::<7>(out[r][3]));
    *mem = past[2];
    Some(most)
}
