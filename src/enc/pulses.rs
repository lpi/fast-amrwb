//! The pulse-pair searches of all iterations of `search_4t` for a quiet
//! subframe, where the exact table of correlations stands for the filtered
//! pulses. Only the NEON version is here: its twin is the loop in code.rs.

use super::code::{Signed, Sums};
use super::codebook::*;
use super::kernels::L_SUBFR;

pub const PULSES_MAX: usize = 24;

/// The largest energy so far for the sums to stay in range (`Sums::in_range`):
/// four units of it are 2^20 of the exact one, and per pair the rounded parts
/// are less than 4 units off.
#[cfg(target_arch = "aarch64")]
pub const ALP_MAX: i32 = 4000;
/// The same if no sample of the signal was out of range, which has to be seen to
/// then. By Cauchy-Schwarz, with an h below `QUIET_H`, that is e = 256: four times a
/// correlation, and 0x8000, still fits 32 bits, and what `round_cor` makes of it is at
/// most 8 (2 sqrt(alp e) + e), so that with a `cross` of up to 2048 it fits 16.
#[cfg(target_arch = "aarch64")]
pub const ALP_LOUD: i32 = 12000;

/// An iteration after its first n pulses.
pub struct Begun {
    pub ind: [usize; PULSES_MAX],
    pub n: usize,
    pub ps: i16,
    pub alp: i16,
}

/// Rows of correlations by track and rank: the first half of a `Cross`.
pub type Ranked = [[[i16; NB_POS]; 8]; 4];
/// Scores of a step by rank of the first pulse and position of the second.
#[cfg(target_arch = "x86_64")]
pub type Scores = [[i16; NB_POS]; 8];
/// `Sums::cor` of an iteration, each track as far as it was needed; and what
/// `round_cor` makes of it on the two tracks of a step, for two steps.
pub struct Sums2 {
    pub exact: Tracks<i32>,
    pub cor: [[[i16; NB_POS]; 2]; 2],
    /// The pulses so far.
    pub ind: [u8; 2 * PAIRS],
}
impl Sums2 {
    pub const EMPTY: Self = Self { exact: [[0; NB_POS]; 4], cor: [[[0; NB_POS]; 2]; 2], ind: [0; 2 * PAIRS] };
}
/// Room for the pulses: PULSES_MAX / 2 up to a power of two.
pub const PAIRS: usize = 16;
/// Work space of `pulses`; what it holds before has no effect.
pub struct Room {
    #[cfg(target_arch = "x86_64")]
    pub sums: [Sums2; 4],
    #[cfg(target_arch = "x86_64")]
    pub scores: [Scores; 4],
    #[cfg(target_arch = "aarch64")]
    pub(super) own: super::pulses_neon::Own,
}
impl Room {
    pub const EMPTY: Self = Self {
        #[cfg(target_arch = "x86_64")]
        sums: [const { Sums2::EMPTY }; 4],
        #[cfg(target_arch = "x86_64")]
        scores: [[[0; NB_POS]; 8]; 4],
        #[cfg(target_arch = "aarch64")]
        own: super::pulses_neon::Own::EMPTY,
    };
}

/// What the searches of a subframe read.
pub struct Quiet<'a> {
    pub bits: u8,
    pub iter: usize,
    pub pulses: usize,
    /// First positions tried per pulse pair.
    pub tries: &'a [i16],
    /// What a pair makes of alp / ps^2, usually, from the fourth pair on.
    pub growth: &'a [f32],
    /// The scores' range at the last step, usually, in energies of h.
    pub range: f32,
    /// Energy of h.
    pub energy: i64,
    pub table: &'a Table,
    pub sign: &'a [i16; L_SUBFR],
    pub signs: &'a Tracks<i16>,
    pub order: &'a Order,
    pub dns: &'a Tracks<i16>,
    pub diag: &'a Diag,
    /// The filtered pulse at every position.
    pub resp: &'a Signed,
    /// The position of the first of each track.
    pub first: &'a [usize; 4],
    /// The sums over those four pulses, if every iteration starts with them.
    pub start: &'a Sums,
}
