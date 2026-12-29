/*
 * The 3GPP TS 26.173 reference decoder and coder as a library, one frame at a
 * time: the loops of its decoder.c and coder.c, nothing else. Compiled in a
 * copy of the reference's c-code directory with every reference global renamed
 * g3_* (build.sh). The reference calls abort() where its div_s() has no result
 * to give: returned as -1; the caller must then drop that instance.
 */
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "typedef.h"
#include "basic_op.h"
#include "acelp.h"
#include "cnst.h"
#include "main.h"
#include "cod_main.h"
#include "bits.h"
#include "dtx.h"

extern Flag Overflow, Carry;
static jmp_buf jb;
void g3s_abort_hook(void) { longjmp(jb, 1); }

typedef struct {
    void *st;
    RX_State *rx;
    Word16 prms[NB_BITS_MAX];
    Word16 reset_flag, reset_flag_old, mode_old;
} dec_t;

void *g3s_dec_new(void)
{
    dec_t *s = calloc(1, sizeof *s);
    Init_decoder(&s->st);
    Init_read_serial(&s->rx);
    s->reset_flag_old = 1;
    Overflow = Carry = 0;
    return s;
}
void g3s_dec_free(void *p)
{
    dec_t *s = p;
    Close_decoder(s->st);
    Close_read_serial(s->rx);
    free(s);
}
/* frame: ToC octet and the octets of its type; out: 320 samples. Returns the RX frame type. */
int g3s_dec_frame(void *p, const uint8_t *frame, size_t len, int16_t *out)
{
    dec_t *s = p;
    Word16 mode, type, length, i;
    FILE *fp;
    if (setjmp(jb)) return -1;
    fp = fmemopen((void *)frame, len, "rb");
    i = Read_serial(fp, s->prms, &type, &mode, s->rx, 2);
    fclose(fp);
    if (i == 0) return -2;
    if (type == RX_NO_DATA || type == RX_SPEECH_LOST) {
        mode = s->mode_old;
        s->reset_flag = 0;
    } else {
        s->mode_old = mode;
        if (s->reset_flag_old == 1) s->reset_flag = decoder_homing_frame_test_first(s->prms, mode);
    }
    if (s->reset_flag != 0 && s->reset_flag_old != 0)
        for (i = 0; i < L_FRAME16k; i++) out[i] = EHF_MASK;
    else
        decoder(mode, s->prms, out, &length, s->st, type);
    for (i = 0; i < L_FRAME16k; i++) out[i] &= (Word16)0xfffC;
    if (s->reset_flag_old == 0) s->reset_flag = decoder_homing_frame_test(s->prms, mode);
    if (s->reset_flag != 0) Reset_decoder(s->st, 1);
    s->reset_flag_old = s->reset_flag;
    return type;
}

typedef struct {
    void *st;
    TX_State *tx;
} enc_t;

void *g3s_enc_new(void)
{
    enc_t *s = calloc(1, sizeof *s);
    Init_coder(&s->st);
    Init_write_serial(&s->tx);
    Overflow = Carry = 0;
    return s;
}
void g3s_enc_free(void *p)
{
    enc_t *s = p;
    Close_coder(s->st);
    Close_write_serial(s->tx);
    free(s);
}
/* pcm: 320 samples; out: at least 64 octets. Returns the octets of the storage frame. */
int g3s_enc_frame(void *p, int mode, int dtx, const int16_t *pcm, uint8_t *out)
{
    enc_t *s = p;
    Word16 x[L_FRAME16k], prms[NB_BITS_MAX], coding = (Word16)mode, bits, home, i;
    FILE *fp;
    long n;
    if (setjmp(jb)) return -1;
    memcpy(x, pcm, sizeof x);
    home = encoder_homing_frame_test(x);
    for (i = 0; i < L_FRAME16k; i++) x[i] &= (Word16)0xfffC;
    coder(&coding, x, prms, &bits, s->st, (Word16)dtx);
    fp = fmemopen(out, 64, "wb");
    Write_serial(fp, prms, coding, (Word16)mode, s->tx, 2);
    fflush(fp);
    n = ftell(fp);
    fclose(fp);
    if (home) Reset_encoder(s->st, 1);
    return (int)n;
}
