//! LPC analysis and the ways between A(z), ISP and ISF.

use super::kernels::{Kernels, M};
use super::ops::*;
use crate::dec::lpc::cos_index;
use crate::tables::*;

pub const L_WINDOW: usize = 384;
pub const NC: usize = M / 2;
/// A(z) of the four subframes.
pub type Az4 = [[i16; M + 1]; 4];

/// `Autocorr` with the window, `Lag_window`: r[0..=16] as hi:lo pairs.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn autocorr<K: Kernels>(k: K, x: &[i16; L_WINDOW]) -> [(i16, i16); M + 1] {
    let sums = k.lag_sums(x);
    let sum = sums[0].wrapping_mul(2).wrapping_add(1);
    let norm = norm32(sum) as u32;
    let mut r = [(0, 0); M + 1];
    r[0] = split(sum << norm);
    k.lag_window(&sums[1..].try_into().unwrap(), norm, (&mut r[1..]).try_into().unwrap());
    r
}
/// `Lag_window` of the normalised sums.
pub fn lag_window(sums: &[i32; M], norm: u32, r: &mut [(i16, i16); M]) {
    for (i, (r, sum)) in r.iter_mut().zip(sums).enumerate() {
        let l = sum.wrapping_shl(norm);
        let (h, l) = ((l >> 15) as i16, (l & 0x7fff) as i16);
        *r = split(mul_32(h, l, VOLAG_H[i], VOLAG_L[i]));
    }
}
/// The windowed signal, scaled for a sum of squares below 2^30, times itself
/// 0 to 16 samples later. The sums of the C wrap: these are the low 32 bits.
pub fn lag_sums(x: &[i16; L_WINDOW]) -> [i32; M + 1] {
    let mut y = [0i16; L_WINDOW];
    let mut sum = 16i32 << 16;
    for ((y, &x), &w) in y.iter_mut().zip(x).zip(&VO_WINDOW) {
        *y = mult_r(x, w);
        sum = sum.wrapping_add(l_mult(*y, *y) >> 8);
    }
    let shift = 4 - (norm32(sum) >> 1);
    if shift > 0 {
        for v in &mut y {
            *v = shr_round(*v as i32, shift as i32) as i16;
        }
    }
    core::array::from_fn(|i| y.iter().zip(&y[i..]).fold(0, |l: i32, (&a, &b)| l.wrapping_add(a as i32 * b as i32)))
}

/// What the recursion of `levinson` knows of the prediction error: normalised,
/// and by how much.
pub struct Residual {
    alp: (i16, i16),
    exp: i16,
}
impl Residual {
    #[inline(always)]
    pub fn new(r0: (i16, i16)) -> Self {
        Self { alp: r0, exp: 0 }
    }
    /// The reflection coefficient -t / alpha.
    #[inline(always)]
    pub fn reflection(&self, t: i32) -> i32 {
        let k = div_32(t.saturating_abs(), self.alp.0, self.alp.1);
        let k = if t > 0 { k.wrapping_neg() } else { k };
        k.wrapping_shl(self.exp as u32)
    }
    /// alpha * (1 - k^2)
    #[inline(always)]
    pub fn shrink(&mut self, k: (i16, i16)) {
        let u = split(l_sub(MAX_32, mul_32(k.0, k.1, k.0, k.1).saturating_abs()));
        let t = mul_32(self.alp.0, self.alp.1, u.0, u.1);
        let j = norm32(t);
        self.alp = split(t << j);
        self.exp = self.exp.wrapping_add(j);
    }
}
/// With a reflection coefficient past this the filter counts as unstable.
pub const K_MAX: i16 = 32750;

/// `Levinson`: A(z), or `None` if it is unstable.
pub fn levinson(r: &[(i16, i16); M + 1]) -> Option<[i16; M + 1]> {
    let mut a = [(0i16, 0i16); M + 1];
    let mut rest = Residual::new(r[0]);
    let t = rest.reflection(join(r[1].0, r[1].1));
    a[1] = split(t >> 4);
    rest.shrink(split(t));
    for i in 2..=M {
        let mut t0 = 0;
        for j in 1..i {
            let (r, a) = (r[j], a[i - j]);
            t0 = l_add(t0, mul_32(r.0, r.1, a.0, a.1));
        }
        let t2 = rest.reflection(l_add(t0.wrapping_shl(4), join(r[i].0, r[i].1)));
        let k = split(t2);
        if k.0.saturating_abs() > K_MAX {
            return None;
        }
        let mut an = [(0, 0); M + 1];
        for j in 1..i {
            let b = a[i - j];
            an[j] = split(l_add(mul_32(k.0, k.1, b.0, b.1), join(a[j].0, a[j].1)));
        }
        an[i] = split(t2 >> 4);
        a = an;
        rest.shrink(k);
    }
    let mut out = [4096; M + 1];
    for (o, a) in out[1..].iter_mut().zip(&a[1..]) {
        *o = round(join(a.0, a.1).wrapping_shl(1));
    }
    Some(out)
}

/// `Chebps2`: the Chebyshev series f[0..=n] at x.
#[inline(always)]
pub fn chebyshev(x: i16, f: &[i16], n: usize) -> i16 {
    let mul = |b: i32| (((b as i64 * x as i64) >> 15) as i32).wrapping_mul(2);
    let mut b2 = f[0] as i32 * 4096;
    let mut b1 = mul(b2).wrapping_add(f[1] as i32 * 4096);
    for &c in &f[2..n] {
        let t = mul(b1).wrapping_sub(b2).wrapping_add(c as i32 * 4096);
        b2 = b1;
        b1 = t.wrapping_shl(1) >> 1;
    }
    let t = (((b1 as i64 * x as i64) >> 15) as i32).wrapping_sub(b2).wrapping_mul(2).wrapping_add(f[n] as i32 * 4096);
    hi(shl32(t, 6)).max(-32767)
}

/// The sum and the difference polynomial of A(z), the latter divided by
/// 1 - z^-2: orders 8 and 7.
#[inline(always)]
pub fn sum_diff(a: &[i16; M + 1]) -> [[i16; NC + 1]; 2] {
    let mut f = [[0i16; NC + 1]; 2];
    for i in 0..NC {
        let (x, y) = ((a[i] as i32) << 15, (a[M - i] as i32) << 15);
        f[0][i] = round(x.wrapping_add(y));
        f[1][i] = round(x.wrapping_sub(y));
    }
    f[0][NC] = a[NC];
    for i in 2..NC {
        f[1][i] = add(f[1][i], f[1][i - 2]);
    }
    f
}
/// Is there a root between two points with these values?
#[inline(always)]
pub fn opposite(a: i16, b: i16) -> bool {
    a as i32 * b as i32 <= 0
}
/// The root of the series f of order n between two (x, f(x)): two bisections,
/// then [`interpolate`].
#[inline(always)]
pub fn root(f: &[i16; NC + 1], n: usize, (mut xlow, mut ylow): (i16, i16), (mut xhigh, mut yhigh): (i16, i16)) -> i16 {
    for _ in 0..2 {
        let xmid = (xlow >> 1).wrapping_add(xhigh >> 1);
        let ymid = chebyshev(xmid, f, n);
        if opposite(ylow, ymid) {
            (xhigh, yhigh) = (xmid, ymid);
        } else {
            (xlow, ylow) = (xmid, ymid);
        }
    }
    interpolate((xlow, ylow), (xhigh, yhigh))
}
/// Where the line through two (x, y) is zero.
#[inline(always)]
pub fn interpolate((xlow, ylow): (i16, i16), (xhigh, yhigh): (i16, i16)) -> i16 {
    let x = xhigh.wrapping_sub(xlow);
    let y = yhigh.wrapping_sub(ylow);
    if y == 0 {
        return xlow;
    }
    let m = y.saturating_abs();
    let exp = norm16(m);
    let q = div(16383, m << exp);
    let q = ((x as i32 * q as i32) >> (19 - exp)) as i16;
    let q = if y < 0 { q.wrapping_neg() } else { q };
    sub(xlow, ((ylow as i32 * q as i32) >> 10) as i16)
}

/// `Az_isp`: the roots of the sum and difference polynomials in the cosine
/// domain, in turns. Fewer than 15 found: the ISPs of the last frame.
pub fn az_isp(a: &[i16; M + 1], old: &[i16; M]) -> [i16; M] {
    let f = sum_diff(a);
    let mut isp = [0i16; M];
    let (mut nf, mut ip) = (0, 0);
    let mut low = (VOGRID[0], chebyshev(VOGRID[0], &f[0], NC));
    for &x in &VOGRID[1..] {
        let high = low;
        low = (x, chebyshev(x, &f[ip], NC - ip));
        if !opposite(low.1, high.1) {
            continue;
        }
        let x = root(&f[ip], NC - ip, low, high);
        isp[nf] = x;
        nf += 1;
        if nf == M - 1 {
            isp[M - 1] = a[M] << 3;
            return isp;
        }
        ip ^= 1;
        low = (x, chebyshev(x, &f[ip], NC - ip));
    }
    *old
}

/// `Get_isp_pol`
#[inline(always)]
fn isp_pol(isp: &[i16], f: &mut [i32; NC + 1], n: usize) {
    f[0] = 4096 * 1024 * 2;
    f[1] = isp[0] as i32 * -512;
    for i in 2..=n {
        let c = isp[2 * i - 2];
        f[i] = f[i - 2];
        for k in (2..=i).rev() {
            let (h, l) = split(f[k - 1]);
            f[k] = l_add(l_sub(f[k], mul_32by16(h, l, c).wrapping_shl(1)), f[k - 2]);
        }
        f[1] = f[1].wrapping_sub((c as i32) << 9);
    }
}

/// `Isp_Az`, order 16, without adaptive scaling: a[0] = 4096.
pub fn isp_az(isp: &[i16; M]) -> [i16; M + 1] {
    let (mut f1, mut f2) = ([0i32; NC + 1], [0i32; NC + 1]);
    isp_pol(isp, &mut f1, NC);
    isp_pol(&isp[1..], &mut f2, NC - 1);
    for i in (2..NC).rev() {
        f2[i] = l_sub(f2[i], f2[i - 2]);
    }
    let last = isp[M - 1];
    let part = |l: i32| {
        let (h, lo) = split(l);
        mul_32by16(h, lo, last)
    };
    let mut a = [0i16; M + 1];
    a[0] = 4096;
    for i in 0..NC {
        f1[i] = l_add(f1[i], part(f1[i]));
        f2[i] = l_sub(f2[i], part(f2[i]));
    }
    for i in 1..NC {
        a[i] = shr_round(l_add(f1[i], f2[i]), 12) as i16;
        a[M - i] = shr_round(l_sub(f1[i], f2[i]), 12) as i16;
    }
    let t = l_add(f1[NC], part(f1[NC]));
    // the rounding of L_shr_r: on the last bit shifted out
    a[NC] = (t >> 12).wrapping_add((t >> 11) & 1) as i16;
    a[M] = shr_round(last as i32, 3) as i16;
    a
}

/// `Int_isp`: A(z) per subframe from the ISPs of two frames.
pub fn int_isp(old: &[i16; M], new: &[i16; M]) -> Az4 {
    let mut az = [[0i16; M + 1]; 4];
    for (az, &fac) in az.iter_mut().zip(&INTERPOL_FRAC).take(3) {
        let fac_old = 32767 - fac + 1;
        *az = isp_az(&core::array::from_fn(|i| {
            let l = ((old[i] as i32 * fac_old as i32) << 1).wrapping_add((new[i] as i32 * fac as i32) << 1);
            (l.wrapping_add(0x8000) >> 16) as i16
        }));
    }
    az[3] = isp_az(new);
    az
}

/// `ISF_COS` without its last value, and with nothing any ISP reaches behind it.
pub static COS_FROM: [i16; 258] = {
    let mut t = [i16::MIN; 258];
    let mut i = 0;
    while i < 128 {
        t[i] = ISF_COS[i];
        i += 1;
    }
    t
};
/// Per 64 values of an ISP the index of the last cosine that is not below the
/// largest of them. For the others it is at most two further on.
pub static COS_INDEX: [u8; 1024] = {
    let mut t = [0; 1024];
    let (mut b, mut i) = (1024, 0);
    while b > 0 {
        b -= 1;
        let low = b as i32 * 64 - 32768;
        while i < 127 && ISF_COS[i + 1] as i32 >= low + 63 {
            i += 1;
        }
        t[b] = i as u8;
        assert!(i + 3 > 127 || (ISF_COS[i + 3] as i32) < low);
    }
    t
};

/// `Isp_isf`
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn isp_isf(isp: &[i16; M]) -> [i16; M] {
    // the scan of the reference, down from the last index to the first cosine
    // that is not below the ISP, ends at the smaller of that index and the one
    // a search of the whole table finds: it falls all the way
    const {
        let mut i = 1;
        while i < 128 {
            assert!(ISF_COS[i] < ISF_COS[i - 1]);
            i += 1;
        }
    }
    let (mut index, mut cos, mut slope) = ([0i16; M], [0i16; M], [0i16; M]);
    let mut last = 127;
    for n in (0..M).rev() {
        let mut i = COS_INDEX[(isp[n] as u16 ^ 0x8000) as usize >> 6] as usize;
        i += (COS_FROM[i + 1] >= isp[n]) as usize;
        i += (COS_FROM[i + 1] >= isp[n]) as usize;
        i = i.min(last);
        last = if n < M - 1 { i } else { 127 };
        (index[n], cos[n], slope[n]) = ((i << 7) as i16, ISF_COS[i], ISF_SLOPE[i]);
    }
    let mut isf: [i16; M] = core::array::from_fn(|n| {
        let l = l_mult(sub(isp[n], cos[n]), slope[n]);
        add(round(l.wrapping_shl(4)), index[n])
    });
    isf[M - 1] >>= 1;
    isf
}

/// `Isf_isp`
pub fn isf_isp(isf: &[i16; M]) -> [i16; M] {
    let mut isp = *isf;
    isp[M - 1] = isf[M - 1].wrapping_shl(1);
    for v in &mut isp {
        let i = cos_index(*v);
        let next = ISF_COS[(i + 1).min(128)];
        let l = l_mult(sub(next, ISF_COS[i]), *v & 0x7f);
        *v = add(ISF_COS[i], (l >> 8) as i16);
    }
    isp
}

/// `Weight_a`: A(z / gamma).
pub fn weight_a(a: &[i16; M + 1], gamma: i16) -> [i16; M + 1] {
    let mut ap = *a;
    let mut fac = gamma;
    for v in &mut ap[1..] {
        *v = round(l_mult(*v, fac));
        fac = round(l_mult(fac, gamma));
    }
    ap
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// For the vector versions of `interpolate`: two points each, the lower one first, for every
    /// divisor and size of y, with an x for which a quotient one too large changes the result.
    /// The last eight have the y that has no opposite.
    pub(in super::super) fn every_divisor(mut check: impl FnMut([[(i16, i16); 2]; 8])) {
        let points = |x: i32, y: i32, ylow: i16| [(0, ylow), (x as i16, ylow.wrapping_add(y as i16))];
        for m in 1i32 << 14..1 << 15 {
            let q = (16383 << 15) / m;
            for exp in 0..=m.trailing_zeros() {
                let far = |x: &i32| (x * q) >> (19 - exp) != (x * (q + 1)) >> (19 - exp);
                let x = [(1..32768).rev().find(far).unwrap(), (-32767..0).find(far).unwrap()];
                check(core::array::from_fn(|i| points(x[i & 1], [m, -m][i >> 1 & 1] >> exp, [32767, -32767][i >> 2])));
            }
        }
        check(core::array::from_fn(|i| points(32767 - 9000 * i as i32, -32768, 32767)));
    }

    /// `Isp_isf` as 3GPP TS 26.173 has it, with its scan down the table.
    fn scan(isp: &[i16; M]) -> [i16; M] {
        let mut isf = [0i16; M];
        let mut ind = 127;
        for i in (0..M).rev() {
            if i >= M - 2 {
                ind = 127;
            }
            while ISF_COS[ind] < isp[i] {
                ind -= 1;
            }
            let l = l_mult(sub(isp[i], ISF_COS[ind]), ISF_SLOPE[ind]);
            isf[i] = add(round(l.wrapping_shl(4)), (ind << 7) as i16);
        }
        isf[M - 1] >>= 1;
        isf
    }

    #[test]
    fn isp_isf_for_every_isp_and_in_any_order() {
        for v in i16::MIN..=i16::MAX {
            assert_eq!(isp_isf(&[v; M]), scan(&[v; M]), "{v}");
        }
        let mut x = 1u32;
        for round in 0..200_000 {
            let isp: [i16; M] = core::array::from_fn(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 16) as i16
            });
            let mut down = isp;
            down.sort_unstable_by(|a, b| b.cmp(a));
            for isp in [isp, down] {
                assert_eq!(isp_isf(&isp), scan(&isp), "round {round}");
            }
        }
    }
}
