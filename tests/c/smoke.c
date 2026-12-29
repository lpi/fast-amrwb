/* The C interface from C (scripts/c_smoke.sh): every mode, DTX, lost and short frames, every kernel set.
 * All kernel sets have to give the same octets and samples. */
#include "fast_amrwb.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) \
    do { \
        if (!(x)) { \
            fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
            return 1; \
        } \
    } while (0)

static uint32_t hash;
static void add(const void *p, size_t n)
{
    const uint8_t *b = p;
    while (n--) hash = (hash ^ *b++) * 16777619u;
}

int main(void)
{
    static const int octets[9] = {18, 24, 33, 37, 41, 47, 51, 59, 61};
    uint32_t first = 0;
    int k, sets = 0;

    CHECK(fast_amrwb_encoder_new(99) == NULL && fast_amrwb_decoder_new(-1) == NULL);
    CHECK(fast_amrwb_kernels_supported(FAST_AMRWB_KERNELS_SCALAR) == 1);
    for (k = FAST_AMRWB_KERNELS_BEST; k <= FAST_AMRWB_KERNELS_AVX2; k++) {
        fast_amrwb_encoder *e = fast_amrwb_encoder_new(k);
        fast_amrwb_decoder *d = fast_amrwb_decoder_new(k);
        int16_t pcm[FAST_AMRWB_FRAME_SAMPLES], out[FAST_AMRWB_FRAME_SAMPLES];
        uint8_t f[FAST_AMRWB_MAX_FRAME_BYTES];
        uint32_t noise = 1;
        int i, j, n, sid = 0;

        CHECK((e != NULL) == fast_amrwb_kernels_supported(k) && (d != NULL) == (e != NULL));
        if (!e) continue;
        CHECK(fast_amrwb_encoder_kernels(e) >= FAST_AMRWB_KERNELS_SCALAR);
        CHECK(fast_amrwb_decoder_kernels(d) == fast_amrwb_encoder_kernels(e));
        hash = 2166136261u;
        for (i = 0; i < 450; i++) {
            int mode = i / 25 % 9, dtx = i >= 225;
            for (j = 0; j < FAST_AMRWB_FRAME_SAMPLES; j++) {
                noise = noise * 1664525u + 1013904223u;
                pcm[j] = (int16_t)((int)(noise >> 16 & 0xffff) - 32768) / (dtx ? 512 : 4);
            }
            n = fast_amrwb_encode(e, mode, dtx, pcm, f);
            CHECK(dtx ? n >= 1 && n <= octets[mode] : n == octets[mode]);
            sid += n == 6;
            add(f, (size_t)n);
            if (i % 10 == 9)
                CHECK(fast_amrwb_decode_lost(d, n < 7, out) == (n < 7 ? FAST_AMRWB_NO_DATA : FAST_AMRWB_SPEECH_LOST));
            else
                CHECK(fast_amrwb_decode(d, f, (size_t)n, out) >= 0);
            add(out, sizeof out);
        }
        CHECK(sid > 0);
        CHECK(fast_amrwb_encode(e, 9, 0, pcm, f) == FAST_AMRWB_EINVAL);
        CHECK(fast_amrwb_encode(NULL, 0, 0, pcm, f) == FAST_AMRWB_EINVAL);
        CHECK(fast_amrwb_encode(e, 8, 0, pcm, f) == 61);
        CHECK(fast_amrwb_decode(d, f, 60, out) == FAST_AMRWB_ETRUNCATED);
        CHECK(fast_amrwb_decode(d, NULL, 61, out) == FAST_AMRWB_EINVAL);
        fast_amrwb_decoder_set_resume(d, 1);
        fast_amrwb_encoder_reset(e);
        fast_amrwb_decoder_reset(d);
        if (k == FAST_AMRWB_KERNELS_BEST) first = hash;
        else sets++;
        CHECK(hash == first);
        fast_amrwb_encoder_free(e);
        fast_amrwb_decoder_free(d);
    }
    fast_amrwb_encoder_free(NULL);
    fast_amrwb_decoder_free(NULL);
    printf("fast-amrwb %s: %d kernel sets, output %08x\n", fast_amrwb_version(), sets, (unsigned)first);
    return 0;
}
