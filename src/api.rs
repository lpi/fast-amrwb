//! The public interface: storage-format frames (RFC 4867, octet-aligned) in and out.

use crate::simd::Simd;
use crate::{dec, enc};

/// Samples per second of the PCM on both sides.
pub const SAMPLE_RATE: u32 = 16_000;
/// Samples of a frame: 20 ms.
pub const FRAME_SAMPLES: usize = dec::FRAME;
/// Octets of the longest encoded frame, that of 23.85 kbit/s, with its header octet.
pub const MAX_FRAME_BYTES: usize = dec::STORAGE_MAX;

/// Octets of a frame after its header octet, by frame type.
const DATA_BYTES: [usize; 16] = [17, 23, 32, 36, 40, 46, 50, 58, 60, 5, 0, 0, 0, 0, 0, 0];

/// The nine speech modes, by bit rate in kbit/s.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum Mode {
    Kbps6_60 = 0,
    Kbps8_85 = 1,
    Kbps12_65 = 2,
    Kbps14_25 = 3,
    Kbps15_85 = 4,
    Kbps18_25 = 5,
    Kbps19_85 = 6,
    Kbps23_05 = 7,
    Kbps23_85 = 8,
}
impl Mode {
    /// All modes, the lowest rate first.
    pub const ALL: [Self; 9] = [
        Self::Kbps6_60,
        Self::Kbps8_85,
        Self::Kbps12_65,
        Self::Kbps14_25,
        Self::Kbps15_85,
        Self::Kbps18_25,
        Self::Kbps19_85,
        Self::Kbps23_05,
        Self::Kbps23_85,
    ];
    /// The mode with this number, 0 to 8, as in RTP and storage frames.
    pub fn from_index(index: u8) -> Option<Self> {
        Self::ALL.get(index as usize).copied()
    }
    /// The number of the mode, 0 to 8.
    pub fn index(self) -> u8 {
        self as u8
    }
    /// Speech bits per second.
    pub fn bit_rate(self) -> u32 {
        50 * dec::MODE_BITS[self as usize] as u32
    }
    /// Octets of a speech frame of this mode with its header octet.
    pub fn frame_bytes(self) -> usize {
        1 + DATA_BYTES[self as usize]
    }
}

/// Which kernels a codec instance runs. All give the same output.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum KernelSet {
    /// Portable code, on every CPU.
    Scalar,
    /// AArch64 with nothing on top of NEON: Neoverse N1, Cortex-A72, Apple M1.
    Neon,
    /// NEON and the 8-bit matrix products (FEAT_I8MM), without SVE: Apple M2 and later.
    NeonI8mm,
    /// NEON and SVE without I8MM.
    NeonSve,
    /// NEON, I8MM and SVE: Neoverse V1, V2, V3 and N2.
    NeonI8mmSve,
    /// x86-64 with AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE and POPCNT: Intel since Haswell, AMD since Zen.
    Avx2,
}
impl KernelSet {
    /// All sets, whether this CPU can run them or not.
    pub const ALL: [Self; 6] = [Self::Scalar, Self::Neon, Self::NeonI8mm, Self::NeonSve, Self::NeonI8mmSve, Self::Avx2];
    /// The best set for this CPU: what [`Encoder::new`] and [`Decoder::new`] take.
    ///
    /// Without the feature `std` there is no detection at run time: NEON, I8MM and SVE
    /// are used if the target has them at compile time, AVX2 is not used.
    pub fn detect() -> Self {
        Self::ALL.into_iter().find(|s| s.name() == Simd::detect().name()).unwrap_or(Self::Scalar)
    }
    /// Whether this CPU can run the set.
    pub fn is_supported(self) -> bool {
        self.simd().is_some()
    }
    /// The name, such as `"neon+i8mm"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::NeonI8mm => "neon+i8mm",
            Self::NeonSve => "neon+sve",
            Self::NeonI8mmSve => "neon+i8mm+sve",
            Self::Avx2 => "avx2",
        }
    }
    /// The set with this name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }
    fn simd(self) -> Option<Simd> {
        Simd::supported(self.name())
    }
}

/// A frame that cannot be decoded: the decoder has not looked at it, and its state
/// is as before. Treat it as lost ([`Decoder::decode_lost`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum FrameError {
    /// Not even a header octet.
    Empty,
    /// Fewer octets than the frame type in the header octet needs.
    Truncated,
}
impl core::fmt::Display for FrameError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Empty => "empty AMR-WB frame",
            Self::Truncated => "AMR-WB frame shorter than its type",
        })
    }
}
impl core::error::Error for FrameError {}

/// What a decoded frame was (the receive frame types of 3GPP TS 26.173).
pub use crate::dec::RxType as FrameKind;

/// One encoder, about 4 kB. Nothing in it is allocated.
pub struct Encoder {
    inner: enc::Encoder,
    kernels: KernelSet,
}
impl Encoder {
    /// An encoder with the best kernels for this CPU.
    pub fn new() -> Self {
        Self { inner: enc::Encoder::new(enc::Format::Storage), kernels: KernelSet::detect() }
    }
    /// An encoder with these kernels; `None` if the CPU cannot run them.
    pub fn with_kernels(kernels: KernelSet) -> Option<Self> {
        Some(Self { inner: enc::Encoder::with_simd(enc::Format::Storage, kernels.simd()?), kernels })
    }
    /// The kernels it runs.
    pub fn kernels(&self) -> KernelSet {
        self.kernels
    }
    /// Encodes 20 ms and returns the octets written to `out`: a header octet (RFC 4867,
    /// section 5.3: frame type and quality bit), then the speech bits.
    ///
    /// With `dtx` the encoder may send comfort noise in pauses: a frame of 6 octets (SID) now
    /// and then, and in between frames of one octet (NO_DATA, type 15), which need not be sent.
    /// `mode` and `dtx` may change with every frame.
    pub fn encode(&mut self, mode: Mode, dtx: bool, pcm: &[i16; FRAME_SAMPLES], out: &mut [u8; MAX_FRAME_BYTES]) -> usize {
        self.inner.encode_storage(mode as u8, dtx, pcm, out)
    }
    /// Back to the initial state. As in the C this keeps the count of frames up to the
    /// next SID; for that too, make a new encoder.
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}
impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

/// One decoder, about 5 kB. Nothing in it is allocated.
pub struct Decoder {
    inner: dec::Decoder,
    kernels: KernelSet,
}
impl Decoder {
    /// A decoder with the best kernels for this CPU.
    pub fn new() -> Self {
        Self { inner: dec::Decoder::new(), kernels: KernelSet::detect() }
    }
    /// A decoder with these kernels; `None` if the CPU cannot run them.
    pub fn with_kernels(kernels: KernelSet) -> Option<Self> {
        Some(Self { inner: dec::Decoder::with_simd(kernels.simd()?), kernels })
    }
    /// The kernels it runs.
    pub fn kernels(&self) -> KernelSet {
        self.kernels
    }
    /// Decodes one frame: header octet, then the data. Octets past the end of the frame type
    /// are ignored.
    ///
    /// The frame may be of any type: speech, SID, or one that carries nothing (14 lost speech,
    /// 15 NO_DATA; 10 to 13 are reserved and count as NO_DATA). A frame whose quality bit
    /// (0x04 of the header octet) is not set is known to be damaged: its bits are used for what
    /// they are worth and the rest is concealed. Always writes a whole frame to `out`, but
    /// not in the case of an error.
    pub fn decode(&mut self, frame: &[u8], out: &mut [i16; FRAME_SAMPLES]) -> Result<FrameKind, FrameError> {
        let &head = frame.first().ok_or(FrameError::Empty)?;
        let frame = frame.get(..1 + DATA_BYTES[(head >> 3 & 15) as usize]).ok_or(FrameError::Truncated)?;
        let mut whole = [0; MAX_FRAME_BYTES];
        whole[..frame.len()].copy_from_slice(frame);
        Ok(self.inner.decode(&whole, out))
    }
    /// Plays 20 ms for which no frame arrived.
    ///
    /// `in_dtx`: the last frame that did arrive was SID or NO_DATA, so a missing one is
    /// nothing unusual and comfort noise goes on. Otherwise speech was lost: it is
    /// extrapolated and fades within some frames.
    pub fn decode_lost(&mut self, in_dtx: bool, out: &mut [i16; FRAME_SAMPLES]) -> FrameKind {
        self.inner.lost(in_dtx, out)
    }
    /// How to go on after lost speech: from the state that the concealment left (off, the
    /// default, as the 3GPP reference does) or from the state before the first
    /// [`decode_lost`](Self::decode_lost) (on; not in the reference).
    pub fn set_resume(&mut self, on: bool) {
        self.inner.set_resume(on);
    }
    /// Back to the initial state. The setting of [`set_resume`](Self::set_resume) stays.
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}
impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}
