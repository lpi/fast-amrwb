/*
 * fast-amrwb: AMR-WB (ITU-T G.722.2) speech codec, C interface.
 *
 * Build the library with the feature `ffi`:
 *   cargo rustc --release --lib --features ffi --crate-type staticlib,cdylib
 *
 * PCM is 16 kHz mono in frames of 20 ms (320 samples). Encoded frames are in the
 * octet-aligned storage format of RFC 4867: a header octet (frame type and quality
 * bit), then the speech bits.
 *
 * An encoder or decoder may be used by one thread at a time. Memory is allocated by
 * the *_new functions only. A NULL pointer is an error that is reported, not a crash.
 */
#ifndef FAST_AMRWB_H
#define FAST_AMRWB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FAST_AMRWB_SAMPLE_RATE 16000
#define FAST_AMRWB_FRAME_SAMPLES 320
#define FAST_AMRWB_MAX_FRAME_BYTES 61

/* Modes: 0 = 6.60, 1 = 8.85, 2 = 12.65, 3 = 14.25, 4 = 15.85, 5 = 18.25,
 * 6 = 19.85, 7 = 23.05, 8 = 23.85 kbit/s. */

/* Which kernels to run; all give the same output. */
enum {
    FAST_AMRWB_KERNELS_BEST = 0, /* the best this CPU has */
    FAST_AMRWB_KERNELS_SCALAR = 1,
    FAST_AMRWB_KERNELS_NEON = 2,
    FAST_AMRWB_KERNELS_NEON_I8MM = 3,
    FAST_AMRWB_KERNELS_NEON_SVE = 4,
    FAST_AMRWB_KERNELS_NEON_I8MM_SVE = 5,
    FAST_AMRWB_KERNELS_AVX2 = 6
};

/* Errors; results that are not errors are 0 or more. */
enum {
    FAST_AMRWB_EINVAL = -1,    /* a NULL pointer or an unknown mode */
    FAST_AMRWB_ETRUNCATED = -2 /* fewer octets than the frame type needs */
};

/* What fast_amrwb_decode and fast_amrwb_decode_lost played (3GPP TS 26.173). */
enum {
    FAST_AMRWB_SPEECH_GOOD = 0,
    FAST_AMRWB_SPEECH_LOST = 2, /* concealed */
    FAST_AMRWB_SPEECH_BAD = 3,  /* quality bit off: partly concealed */
    FAST_AMRWB_SID_FIRST = 4,
    FAST_AMRWB_SID_UPDATE = 5,
    FAST_AMRWB_SID_BAD = 6,
    FAST_AMRWB_NO_DATA = 7
};

typedef struct fast_amrwb_encoder fast_amrwb_encoder;
typedef struct fast_amrwb_decoder fast_amrwb_decoder;

/* The version, such as "0.1.0". */
const char *fast_amrwb_version(void);
/* 1 if this CPU can run the kernels, else 0. */
int fast_amrwb_kernels_supported(int kernels);

/* NULL if this CPU cannot run the kernels. */
fast_amrwb_encoder *fast_amrwb_encoder_new(int kernels);
void fast_amrwb_encoder_free(fast_amrwb_encoder *enc);
/* Back to the initial state, but for the count of frames up to the next SID. */
void fast_amrwb_encoder_reset(fast_amrwb_encoder *enc);
/* The kernels it runs, FAST_AMRWB_KERNELS_SCALAR or above. */
int fast_amrwb_encoder_kernels(const fast_amrwb_encoder *enc);
/* Encodes 320 samples. `out` has room for 61 octets. `dtx`: comfort noise in pauses is
 * allowed. Returns the octets written, 1 to 61, or an error. */
int fast_amrwb_encode(fast_amrwb_encoder *enc, int mode, int dtx, const int16_t *pcm, uint8_t *out);

/* NULL if this CPU cannot run the kernels. */
fast_amrwb_decoder *fast_amrwb_decoder_new(int kernels);
void fast_amrwb_decoder_free(fast_amrwb_decoder *dec);
/* Back to the initial state. The setting of set_resume stays. */
void fast_amrwb_decoder_reset(fast_amrwb_decoder *dec);
/* After lost speech go on from the state before the loss (1) or from the one that the
 * concealment left (0, the default, as the 3GPP reference does). */
void fast_amrwb_decoder_set_resume(fast_amrwb_decoder *dec, int on);
int fast_amrwb_decoder_kernels(const fast_amrwb_decoder *dec);
/* Decodes one frame of any type; octets behind it are ignored. Writes 320 samples. Returns
 * what it was, FAST_AMRWB_SPEECH_GOOD and so on, or an error: then nothing is written and
 * the decoder is as before. */
int fast_amrwb_decode(fast_amrwb_decoder *dec, const uint8_t *frame, size_t len, int16_t *pcm);
/* Plays 20 ms for which no frame arrived. `in_dtx`: the last one that did was SID or
 * NO_DATA. Writes 320 samples. */
int fast_amrwb_decode_lost(fast_amrwb_decoder *dec, int in_dtx, int16_t *pcm);

#ifdef __cplusplus
}
#endif

#endif
