/* The operators of the 3GPP TS 26.173 reference, for the proofs (src/proofs.rs);
 * its c-code directory is on the include path (prove.sh). */
#define __MSDOS__
#define WMOPS 0
#define round g3_round /* not the one of math.h */
#include "count.c"
#include "basicop2.c"
#include "oper_32b.c"
#include "math_op.c"
#include "log2.c"
static Word32 both(Word16 h, Word16 l) { return (Word32)((UWord32)(UWord16)h << 16 | (UWord16)l); }
Word32 g3_split(Word32 l) { Word16 h, o; L_Extract(l, &h, &o); return both(h, o); }
Word32 g3_log2(Word32 l) { Word16 e, f; Log2(l, &e, &f); return both(e, f); }
