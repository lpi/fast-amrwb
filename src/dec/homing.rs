//! Decoder homing frames (TS 26.173): the parameters a homed encoder sends.

use super::{Bits, Packed, MODE_BITS};
use crate::tables::*;

static DHF: [&[i16]; 9] = [&DFH_M7K, &DFH_M9K, &DFH_M12K, &DFH_M14K, &DFH_M16K, &DFH_M18K, &DFH_M20K, &DFH_M23K, &DFH_M24K];

/// The whole frame is a homing frame.
pub fn is_homing(bits: &Packed, mode: u8) -> bool {
    matches(bits, mode, MODE_BITS[(mode as usize).min(9)])
}
/// The first subframe is one: enough when the decoder is in its home state.
pub fn is_first(bits: &Packed, mode: u8) -> bool {
    matches(bits, mode, PRMNOFSF.get(mode as usize).map_or(0, |&n| n as usize))
}

fn matches(bits: &Packed, mode: u8, nbits: usize) -> bool {
    let Some(dhf) = DHF.get(mode as usize) else {
        return false; // SID
    };
    let mut p = Bits { b: bits, pos: 0 };
    if mode == 8 {
        // always all of it, without the high-band gain bits
        return dhf.iter().enumerate().all(|(i, &d)| {
            let v = match i {
                10 => p.get(15) & 0x61ff,
                17 => p.get(15) & 0xe0ffu16 as i16,
                24 => p.get(15) & 0x7f0f,
                31 => p.get(8) << 7,
                _ => p.get(15),
            };
            v == d
        });
    }
    // 15 bits per word, the last one short and left-aligned (never empty)
    let words = nbits.div_ceil(15);
    dhf.iter().take(words).enumerate().all(|(i, &d)| {
        let n = (nbits - 15 * i).min(15);
        let shift = 15 - n;
        p.get(n) << shift == d & (0x7fff >> shift << shift)
    })
}
