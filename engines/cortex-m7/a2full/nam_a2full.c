/* NAM A2-Full engine for Cortex-M7. See ../README.md. */
#include "nam_a2full.h"
#include <math.h>
#include <string.h>

#if defined(__GNUC__)
  #define NAM_NOINLINE __attribute__((noinline))
#else
  #define NAM_NOINLINE
#endif
#if defined(__GNUC__) && (defined(__ARM_FEATURE_FMA) || defined(__FMA__) || defined(__aarch64__))
  #define NAM_FMA(a, b, c) __builtin_fmaf((a), (b), (c))
#else
  #define NAM_FMA(a, b, c) ((a) * (b) + (c))
#endif

/* NAM_OPAQUE(p): hide a pointer's value from the optimizer, so GCC keeps it
   in a register instead of folding a large constant offset (an array deep
   inside nam_a2full_t) into every access, which Thumb-2 VLDR cannot encode. */
#if defined(__GNUC__)
  #define NAM_OPAQUE(p) __asm__("" : "+r"(p))
#else
  #define NAM_OPAQUE(p) ((void)0)
#endif

/* NAM_PIN_FP: an empty asm that takes every value of a load run as an FP
   register operand. GCC otherwise sinks each load down to its first use,
   interleaving loads with FMAs, and on Cortex-M7 each such load waits ~3
   cycles for the preceding MAC. Pinning keeps each run's loads together. */
#if defined(__GNUC__) && defined(__ARM_ARCH_7EM__) && defined(__ARM_FP)
  #define NAM_PIN_FP 1
#else
  #define NAM_PIN_FP 0
#endif

/* NAM_M7_ASM: Thumb-2/FPv5 tile kernels in assembly for
   Cortex-M7. They use VMAXNM, which Cortex-M4F (FPv4) lacks: build with
   -DNAM_M7_ASM=0 there. Other targets always use the C tiles. */
#ifndef NAM_M7_ASM
  #if defined(__GNUC__) && defined(__ARM_ARCH_7EM__) && defined(__ARM_FEATURE_FMA) && defined(__thumb2__)
    #define NAM_M7_ASM 1
  #else
    #define NAM_M7_ASM 0
  #endif
#endif
#if NAM_M7_ASM
/* Arguments of the Cortex-M7 tile kernels. Offsets are hard-coded
   in the asm below; do not reorder. */
typedef struct {
    const float* const* tap;  /*  0: column pointer of frame 0 for each tap */
    int foff;                 /*  4: byte offset of the tile, f * C * 4 */
    const float* w;           /*  8: conv weights [K][C][B] */
    const float* cb;          /* 12: conv bias [B] */
    const float* cond;        /* 16: condition at frame f */
    const float* mx;          /* 20: mixin weights [IC][B] */
    float* act;               /* 24: activation scratch [T][B] */
    float* head;              /* 28: head accumulator at frame f */
    const float* lw;          /* 32: layer1x1 weights [B][C] */
    const float* lb;          /* 36: layer1x1 bias [C] */
    const float* xin;         /* 40: layer input at frame f (residual) */
    float* o;                 /* 44: output columns */
    float* om;                /* 48: mirror columns (== o when none) */
    float slope;              /* 52: LeakyReLU slope (0 for ReLU) */
} nam_tile_args_t;

#endif

/* The kernels below are written with every load run ahead of its FMAs.
   GCC's post-register-allocation scheduler would interleave them again,
   which on Cortex-M7 stalls each load behind the preceding MAC. */
#if defined(__GNUC__) && !defined(__clang__) && defined(__ARM_ARCH_7EM__)
  #pragma GCC optimize("no-schedule-insns2")
#endif

/* Per-block context shared by every layer call of a layer array. */
typedef struct {
    const float* cond;
    float* head;
    int nf;
} nam_blk_t;

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-loop-distribute-patterns")))
#endif
static void nam_la0_hshift(float* h, int nf) {
    const float* s = h + nf * 8;
    for (int i = 0; i < 120; i += 4) {
        const float a = s[i], b = s[i + 1], c = s[i + 2], e = s[i + 3];
        h[i] = a; h[i + 1] = b; h[i + 2] = c; h[i + 3] = e;
    }
}

/* Layer array 0, kernel size 6: C=8 B=8.
 * Conv tile T=4 frames x O=4 outputs, J=1 input channels per load run;
 * residual 1x1 tile T=4 x O=4, J=1. */
#if !NAM_M7_ASM
static NAM_NOINLINE void nam_la0_layer_k6_c(
    const float* restrict w, const float* restrict rb, int wp, int cols, int dil,
    const float* restrict cond, float* restrict head,
    float* restrict out, int out_lin, int out_cols, int nf)
{
    const float* tap[6];
    for (int k = 0; k < 6; k++) {
        int c = wp - (5 - k) * dil;
        if (c < 0) c += cols;
        tap[k] = rb + c * 8;
    }
    const float* restrict cb = w + 384;
    const float* restrict mx = w + 392;
    const float* restrict lw = w + 400;
    const float* restrict lb = w + 464;
    NAM_OPAQUE(cb); NAM_OPAQUE(mx); NAM_OPAQUE(lw); NAM_OPAQUE(lb);
    int f = 0;
    for (; f + 4 <= nf; f += 4) {
        float act[32];
        const float cv0_0 = cond[(f + 0) * 1 + 0];
        const float cv1_0 = cond[(f + 1) * 1 + 0];
        const float cv2_0 = cond[(f + 2) * 1 + 0];
        const float cv3_0 = cond[(f + 3) * 1 + 0];
        float* restrict h = head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            float a1_0 = cb[0];
            float a1_1 = cb[1];
            float a1_2 = cb[2];
            float a1_3 = cb[3];
            float a2_0 = cb[0];
            float a2_1 = cb[1];
            float a2_2 = cb[2];
            float a2_3 = cb[3];
            float a3_0 = cb[0];
            float a3_1 = cb[1];
            float a3_2 = cb[2];
            float a3_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a1_0 = NAM_FMA(m0_0, cv1_0, a1_0);
            a2_0 = NAM_FMA(m0_0, cv2_0, a2_0);
            a3_0 = NAM_FMA(m0_0, cv3_0, a3_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a1_1 = NAM_FMA(m0_1, cv1_0, a1_1);
            a2_1 = NAM_FMA(m0_1, cv2_0, a2_1);
            a3_1 = NAM_FMA(m0_1, cv3_0, a3_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a1_2 = NAM_FMA(m0_2, cv1_0, a1_2);
            a2_2 = NAM_FMA(m0_2, cv2_0, a2_2);
            a3_2 = NAM_FMA(m0_2, cv3_0, a3_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            a1_3 = NAM_FMA(m0_3, cv1_0, a1_3);
            a2_3 = NAM_FMA(m0_3, cv2_0, a2_3);
            a3_3 = NAM_FMA(m0_3, cv3_0, a3_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            const float s_a1_0 = a1_0 * 0.01f;
            const float s_a1_1 = a1_1 * 0.01f;
            const float s_a1_2 = a1_2 * 0.01f;
            const float s_a1_3 = a1_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            a1_0 = fmaxf(a1_0, s_a1_0);
            a1_1 = fmaxf(a1_1, s_a1_1);
            a1_2 = fmaxf(a1_2, s_a1_2);
            a1_3 = fmaxf(a1_3, s_a1_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            act[8] = a1_0;
            act[9] = a1_1;
            act[10] = a1_2;
            act[11] = a1_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
            float h1_0 = h[8];
            float h1_1 = h[9];
            float h1_2 = h[10];
            float h1_3 = h[11];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3), "+w"(h1_0), "+w"(h1_1), "+w"(h1_2), "+w"(h1_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h1_0 += a1_0;
            h1_1 += a1_1;
            h1_2 += a1_2;
            h1_3 += a1_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
            h[8] = h1_0;
            h[9] = h1_1;
            h[10] = h1_2;
            h[11] = h1_3;
            const float s_a2_0 = a2_0 * 0.01f;
            const float s_a2_1 = a2_1 * 0.01f;
            const float s_a2_2 = a2_2 * 0.01f;
            const float s_a2_3 = a2_3 * 0.01f;
            const float s_a3_0 = a3_0 * 0.01f;
            const float s_a3_1 = a3_1 * 0.01f;
            const float s_a3_2 = a3_2 * 0.01f;
            const float s_a3_3 = a3_3 * 0.01f;
            a2_0 = fmaxf(a2_0, s_a2_0);
            a2_1 = fmaxf(a2_1, s_a2_1);
            a2_2 = fmaxf(a2_2, s_a2_2);
            a2_3 = fmaxf(a2_3, s_a2_3);
            a3_0 = fmaxf(a3_0, s_a3_0);
            a3_1 = fmaxf(a3_1, s_a3_1);
            a3_2 = fmaxf(a3_2, s_a3_2);
            a3_3 = fmaxf(a3_3, s_a3_3);
            act[16] = a2_0;
            act[17] = a2_1;
            act[18] = a2_2;
            act[19] = a2_3;
            act[24] = a3_0;
            act[25] = a3_1;
            act[26] = a3_2;
            act[27] = a3_3;
            float h2_0 = h[16];
            float h2_1 = h[17];
            float h2_2 = h[18];
            float h2_3 = h[19];
            float h3_0 = h[24];
            float h3_1 = h[25];
            float h3_2 = h[26];
            float h3_3 = h[27];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_0), "+w"(h2_1), "+w"(h2_2), "+w"(h2_3), "+w"(h3_0), "+w"(h3_1), "+w"(h3_2), "+w"(h3_3));
#endif
            h2_0 += a2_0;
            h2_1 += a2_1;
            h2_2 += a2_2;
            h2_3 += a2_3;
            h3_0 += a3_0;
            h3_1 += a3_1;
            h3_2 += a3_2;
            h3_3 += a3_3;
            h[16] = h2_0;
            h[17] = h2_1;
            h[18] = h2_2;
            h[19] = h2_3;
            h[24] = h3_0;
            h[25] = h3_1;
            h[26] = h3_2;
            h[27] = h3_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            float a1_4 = cb[4];
            float a1_5 = cb[5];
            float a1_6 = cb[6];
            float a1_7 = cb[7];
            float a2_4 = cb[4];
            float a2_5 = cb[5];
            float a2_6 = cb[6];
            float a2_7 = cb[7];
            float a3_4 = cb[4];
            float a3_5 = cb[5];
            float a3_6 = cb[6];
            float a3_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a1_4 = NAM_FMA(m0_4, cv1_0, a1_4);
            a2_4 = NAM_FMA(m0_4, cv2_0, a2_4);
            a3_4 = NAM_FMA(m0_4, cv3_0, a3_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a1_5 = NAM_FMA(m0_5, cv1_0, a1_5);
            a2_5 = NAM_FMA(m0_5, cv2_0, a2_5);
            a3_5 = NAM_FMA(m0_5, cv3_0, a3_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a1_6 = NAM_FMA(m0_6, cv1_0, a1_6);
            a2_6 = NAM_FMA(m0_6, cv2_0, a2_6);
            a3_6 = NAM_FMA(m0_6, cv3_0, a3_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            a1_7 = NAM_FMA(m0_7, cv1_0, a1_7);
            a2_7 = NAM_FMA(m0_7, cv2_0, a2_7);
            a3_7 = NAM_FMA(m0_7, cv3_0, a3_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            const float s_a1_4 = a1_4 * 0.01f;
            const float s_a1_5 = a1_5 * 0.01f;
            const float s_a1_6 = a1_6 * 0.01f;
            const float s_a1_7 = a1_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            a1_4 = fmaxf(a1_4, s_a1_4);
            a1_5 = fmaxf(a1_5, s_a1_5);
            a1_6 = fmaxf(a1_6, s_a1_6);
            a1_7 = fmaxf(a1_7, s_a1_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            act[12] = a1_4;
            act[13] = a1_5;
            act[14] = a1_6;
            act[15] = a1_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
            float h1_4 = h[12];
            float h1_5 = h[13];
            float h1_6 = h[14];
            float h1_7 = h[15];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7), "+w"(h1_4), "+w"(h1_5), "+w"(h1_6), "+w"(h1_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h1_4 += a1_4;
            h1_5 += a1_5;
            h1_6 += a1_6;
            h1_7 += a1_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
            h[12] = h1_4;
            h[13] = h1_5;
            h[14] = h1_6;
            h[15] = h1_7;
            const float s_a2_4 = a2_4 * 0.01f;
            const float s_a2_5 = a2_5 * 0.01f;
            const float s_a2_6 = a2_6 * 0.01f;
            const float s_a2_7 = a2_7 * 0.01f;
            const float s_a3_4 = a3_4 * 0.01f;
            const float s_a3_5 = a3_5 * 0.01f;
            const float s_a3_6 = a3_6 * 0.01f;
            const float s_a3_7 = a3_7 * 0.01f;
            a2_4 = fmaxf(a2_4, s_a2_4);
            a2_5 = fmaxf(a2_5, s_a2_5);
            a2_6 = fmaxf(a2_6, s_a2_6);
            a2_7 = fmaxf(a2_7, s_a2_7);
            a3_4 = fmaxf(a3_4, s_a3_4);
            a3_5 = fmaxf(a3_5, s_a3_5);
            a3_6 = fmaxf(a3_6, s_a3_6);
            a3_7 = fmaxf(a3_7, s_a3_7);
            act[20] = a2_4;
            act[21] = a2_5;
            act[22] = a2_6;
            act[23] = a2_7;
            act[28] = a3_4;
            act[29] = a3_5;
            act[30] = a3_6;
            act[31] = a3_7;
            float h2_4 = h[20];
            float h2_5 = h[21];
            float h2_6 = h[22];
            float h2_7 = h[23];
            float h3_4 = h[28];
            float h3_5 = h[29];
            float h3_6 = h[30];
            float h3_7 = h[31];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_4), "+w"(h2_5), "+w"(h2_6), "+w"(h2_7), "+w"(h3_4), "+w"(h3_5), "+w"(h3_6), "+w"(h3_7));
#endif
            h2_4 += a2_4;
            h2_5 += a2_5;
            h2_6 += a2_6;
            h2_7 += a2_7;
            h3_4 += a3_4;
            h3_5 += a3_5;
            h3_6 += a3_6;
            h3_7 += a3_7;
            h[20] = h2_4;
            h[21] = h2_5;
            h[22] = h2_6;
            h[23] = h2_7;
            h[28] = h3_4;
            h[29] = h3_5;
            h[30] = h3_6;
            h[31] = h3_7;
        }
        if (out) {
            const float* restrict xin = tap[5] + f * 8;
            float* restrict o = out + (out_lin + f) * 8;
            int l0 = out_lin + f, p0 = 0, p1 = 0;
            if (out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l0 >= out_cols ? -out_cols : 0);
                int l1 = l0 + 3;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l1 >= out_cols ? -out_cols : 0);
            }
            float r[32];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                float a1_0 = lb[0];
                float a1_1 = lb[1];
                float a1_2 = lb[2];
                float a1_3 = lb[3];
                float a2_0 = lb[0];
                float a2_1 = lb[1];
                float a2_2 = lb[2];
                float a2_3 = lb[3];
                float a3_0 = lb[0];
                float a3_1 = lb[1];
                float a3_2 = lb[2];
                float a3_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
                float xi1_0 = xin[8];
                float xi1_1 = xin[9];
                float xi1_2 = xin[10];
                float xi1_3 = xin[11];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3), "+w"(xi1_0), "+w"(xi1_1), "+w"(xi1_2), "+w"(xi1_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                a1_0 += xi1_0;
                a1_1 += xi1_1;
                a1_2 += xi1_2;
                a1_3 += xi1_3;
                float xi2_0 = xin[16];
                float xi2_1 = xin[17];
                float xi2_2 = xin[18];
                float xi2_3 = xin[19];
                float xi3_0 = xin[24];
                float xi3_1 = xin[25];
                float xi3_2 = xin[26];
                float xi3_3 = xin[27];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_0), "+w"(xi2_1), "+w"(xi2_2), "+w"(xi2_3), "+w"(xi3_0), "+w"(xi3_1), "+w"(xi3_2), "+w"(xi3_3));
#endif
                a2_0 += xi2_0;
                a2_1 += xi2_1;
                a2_2 += xi2_2;
                a2_3 += xi2_3;
                a3_0 += xi3_0;
                a3_1 += xi3_1;
                a3_2 += xi3_2;
                a3_3 += xi3_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    o[8] = a1_0;
                    o[9] = a1_1;
                    o[10] = a1_2;
                    o[11] = a1_3;
                    o[16] = a2_0;
                    o[17] = a2_1;
                    o[18] = a2_2;
                    o[19] = a2_3;
                    o[24] = a3_0;
                    o[25] = a3_1;
                    o[26] = a3_2;
                    o[27] = a3_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                        om[8] = a1_0;
                        om[9] = a1_1;
                        om[10] = a1_2;
                        om[11] = a1_3;
                        om[16] = a2_0;
                        om[17] = a2_1;
                        om[18] = a2_2;
                        om[19] = a2_3;
                        om[24] = a3_0;
                        om[25] = a3_1;
                        om[26] = a3_2;
                        om[27] = a3_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                    r[8] = a1_0;
                    r[9] = a1_1;
                    r[10] = a1_2;
                    r[11] = a1_3;
                    r[16] = a2_0;
                    r[17] = a2_1;
                    r[18] = a2_2;
                    r[19] = a2_3;
                    r[24] = a3_0;
                    r[25] = a3_1;
                    r[26] = a3_2;
                    r[27] = a3_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                float a1_4 = lb[4];
                float a1_5 = lb[5];
                float a1_6 = lb[6];
                float a1_7 = lb[7];
                float a2_4 = lb[4];
                float a2_5 = lb[5];
                float a2_6 = lb[6];
                float a2_7 = lb[7];
                float a3_4 = lb[4];
                float a3_5 = lb[5];
                float a3_6 = lb[6];
                float a3_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
                float xi1_4 = xin[12];
                float xi1_5 = xin[13];
                float xi1_6 = xin[14];
                float xi1_7 = xin[15];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7), "+w"(xi1_4), "+w"(xi1_5), "+w"(xi1_6), "+w"(xi1_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                a1_4 += xi1_4;
                a1_5 += xi1_5;
                a1_6 += xi1_6;
                a1_7 += xi1_7;
                float xi2_4 = xin[20];
                float xi2_5 = xin[21];
                float xi2_6 = xin[22];
                float xi2_7 = xin[23];
                float xi3_4 = xin[28];
                float xi3_5 = xin[29];
                float xi3_6 = xin[30];
                float xi3_7 = xin[31];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_4), "+w"(xi2_5), "+w"(xi2_6), "+w"(xi2_7), "+w"(xi3_4), "+w"(xi3_5), "+w"(xi3_6), "+w"(xi3_7));
#endif
                a2_4 += xi2_4;
                a2_5 += xi2_5;
                a2_6 += xi2_6;
                a2_7 += xi2_7;
                a3_4 += xi3_4;
                a3_5 += xi3_5;
                a3_6 += xi3_6;
                a3_7 += xi3_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    o[12] = a1_4;
                    o[13] = a1_5;
                    o[14] = a1_6;
                    o[15] = a1_7;
                    o[20] = a2_4;
                    o[21] = a2_5;
                    o[22] = a2_6;
                    o[23] = a2_7;
                    o[28] = a3_4;
                    o[29] = a3_5;
                    o[30] = a3_6;
                    o[31] = a3_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                        om[12] = a1_4;
                        om[13] = a1_5;
                        om[14] = a1_6;
                        om[15] = a1_7;
                        om[20] = a2_4;
                        om[21] = a2_5;
                        om[22] = a2_6;
                        om[23] = a2_7;
                        om[28] = a3_4;
                        om[29] = a3_5;
                        om[30] = a3_6;
                        om[31] = a3_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                    r[12] = a1_4;
                    r[13] = a1_5;
                    r[14] = a1_6;
                    r[15] = a1_7;
                    r[20] = a2_4;
                    r[21] = a2_5;
                    r[22] = a2_6;
                    r[23] = a2_7;
                    r[28] = a3_4;
                    r[29] = a3_5;
                    r[30] = a3_6;
                    r[31] = a3_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 4; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l >= out_cols ? -out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
    for (; f < nf; f++) {
        float act[8];
        const float cv0_0 = cond[(f + 0) * 1 + 0];
        float* restrict h = head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = xk[1];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = xk[2];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = xk[3];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = xk[4];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = xk[5];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = xk[6];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = xk[7];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = xk[1];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = xk[2];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = xk[3];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = xk[4];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = xk[5];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = xk[6];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = xk[7];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
        }
        if (out) {
            const float* restrict xin = tap[5] + f * 8;
            float* restrict o = out + (out_lin + f) * 8;
            int l0 = out_lin + f, p0 = 0, p1 = 0;
            if (out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l0 >= out_cols ? -out_cols : 0);
                int l1 = l0 + 0;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l1 >= out_cols ? -out_cols : 0);
            }
            float r[8];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = act[1];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = act[2];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = act[3];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = act[4];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = act[5];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = act[6];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = act[7];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = act[1];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = act[2];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = act[3];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = act[4];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = act[5];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = act[6];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = act[7];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 1; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l >= out_cols ? -out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
}
#endif

static NAM_NOINLINE void nam_la0_layer_k6(nam_a2full_layer_t* restrict d, const nam_blk_t* restrict blk)
{
#if NAM_M7_ASM
    const float* restrict w = d->w;
    const float* restrict rb = d->rb;
    const int wp = d->wp, cols = d->cols, dil = d->dil;
    const float* tap[6];
    for (int k = 0; k < 6; k++) {
        int c = wp - (5 - k) * dil;
        if (c < 0) c += cols;
        tap[k] = rb + c * 8;
    }
    const float* restrict cb = w + 384;
    const float* restrict mx = w + 392;
    const float* restrict lw = w + 400;
    const float* restrict lb = w + 464;
    int f = 0;
#if NAM_M7_ASM
    /* Cortex-M7 asm tile: T=4; conv O=4 J=2; residual O=4 J=2 */
    {
        nam_tile_args_t ta;
        float act[32], r[32];
        int _rt, _rx, _rw, _rk, _rtmp;
        ta.tap = tap; ta.w = w; ta.cb = cb; ta.mx = mx; ta.act = act;
        ta.lw = lw; ta.lb = lb; ta.slope = 0.01f;
        for (; f + 4 <= blk->nf; f += 4) {
            ta.foff = f * 32;
            ta.cond = blk->cond + f * 1;
            ta.head = blk->head + f * 8;
            __asm__ volatile(
                "ldr %[rt], [%[a], #0]\n\t"
                "ldr %[rw], [%[a], #8]\n\t"
                "ldr %[rk], [%[a], #12]\n\t"
                "vldr d0, [%[rk], #0]\n\t"
                "vldr d1, [%[rk], #8]\n\t"
                "vldr d2, [%[rk], #0]\n\t"
                "vldr d3, [%[rk], #8]\n\t"
                "vldr d4, [%[rk], #0]\n\t"
                "vldr d5, [%[rk], #8]\n\t"
                "vldr d6, [%[rk], #0]\n\t"
                "vldr d7, [%[rk], #8]\n\t"
                "mov %[rk], #6\n\t"
                "1:\n\t"
                "ldr %[rx], [%[rt]], #4\n\t"
                "ldr %[rtmp], [%[a], #4]\n\t"
                "add %[rx], %[rx], %[rtmp]\n\t"
                "pld [%[rx], #128]\n\t"
                "vldr d8, [%[rx], #0]\n\t"
                "vldr d9, [%[rx], #32]\n\t"
                "vldr d10, [%[rx], #64]\n\t"
                "vldr d11, [%[rx], #96]\n\t"
                "vldr d12, [%[rw], #0]\n\t"
                "vldr d13, [%[rw], #8]\n\t"
                "vldr d14, [%[rw], #32]\n\t"
                "vldr d15, [%[rw], #40]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #8]\n\t"
                "vldr d9, [%[rx], #40]\n\t"
                "vldr d10, [%[rx], #72]\n\t"
                "vldr d11, [%[rx], #104]\n\t"
                "vldr d12, [%[rw], #64]\n\t"
                "vldr d13, [%[rw], #72]\n\t"
                "vldr d14, [%[rw], #96]\n\t"
                "vldr d15, [%[rw], #104]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #16]\n\t"
                "vldr d9, [%[rx], #48]\n\t"
                "vldr d10, [%[rx], #80]\n\t"
                "vldr d11, [%[rx], #112]\n\t"
                "vldr d12, [%[rw], #128]\n\t"
                "vldr d13, [%[rw], #136]\n\t"
                "vldr d14, [%[rw], #160]\n\t"
                "vldr d15, [%[rw], #168]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #24]\n\t"
                "vldr d9, [%[rx], #56]\n\t"
                "vldr d10, [%[rx], #88]\n\t"
                "vldr d11, [%[rx], #120]\n\t"
                "vldr d12, [%[rw], #192]\n\t"
                "vldr d13, [%[rw], #200]\n\t"
                "vldr d14, [%[rw], #224]\n\t"
                "vldr d15, [%[rw], #232]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "add %[rw], %[rw], #256\n\t"
                "subs %[rk], %[rk], #1\n\t"
                "bne 1b\n\t"
                "ldr %[rx], [%[a], #16]\n\t"
                "ldr %[rw], [%[a], #20]\n\t"
                "vldr d10, [%[rx], #0]\n\t"
                "vldr d11, [%[rx], #8]\n\t"
                "vldr d8, [%[rw], #0]\n\t"
                "vldr d9, [%[rw], #8]\n\t"
                "vfma.f32 s0, s16, s20\n\t"
                "vfma.f32 s4, s16, s21\n\t"
                "vfma.f32 s8, s16, s22\n\t"
                "vfma.f32 s12, s16, s23\n\t"
                "vfma.f32 s1, s17, s20\n\t"
                "vfma.f32 s5, s17, s21\n\t"
                "vfma.f32 s9, s17, s22\n\t"
                "vfma.f32 s13, s17, s23\n\t"
                "vfma.f32 s2, s18, s20\n\t"
                "vfma.f32 s6, s18, s21\n\t"
                "vfma.f32 s10, s18, s22\n\t"
                "vfma.f32 s14, s18, s23\n\t"
                "vfma.f32 s3, s19, s20\n\t"
                "vfma.f32 s7, s19, s21\n\t"
                "vfma.f32 s11, s19, s22\n\t"
                "vfma.f32 s15, s19, s23\n\t"
                "vldr s16, [%[a], #52]\n\t"
                "vmul.f32 s17, s0, s16\n\t"
                "vmul.f32 s18, s1, s16\n\t"
                "vmul.f32 s19, s2, s16\n\t"
                "vmul.f32 s20, s3, s16\n\t"
                "vmul.f32 s21, s4, s16\n\t"
                "vmul.f32 s22, s5, s16\n\t"
                "vmul.f32 s23, s6, s16\n\t"
                "vmul.f32 s24, s7, s16\n\t"
                "vmul.f32 s25, s8, s16\n\t"
                "vmul.f32 s26, s9, s16\n\t"
                "vmul.f32 s27, s10, s16\n\t"
                "vmul.f32 s28, s11, s16\n\t"
                "vmul.f32 s29, s12, s16\n\t"
                "vmul.f32 s30, s13, s16\n\t"
                "vmul.f32 s31, s14, s16\n\t"
                "vmaxnm.f32 s0, s0, s17\n\t"
                "vmaxnm.f32 s1, s1, s18\n\t"
                "vmaxnm.f32 s2, s2, s19\n\t"
                "vmaxnm.f32 s3, s3, s20\n\t"
                "vmaxnm.f32 s4, s4, s21\n\t"
                "vmaxnm.f32 s5, s5, s22\n\t"
                "vmaxnm.f32 s6, s6, s23\n\t"
                "vmaxnm.f32 s7, s7, s24\n\t"
                "vmaxnm.f32 s8, s8, s25\n\t"
                "vmaxnm.f32 s9, s9, s26\n\t"
                "vmaxnm.f32 s10, s10, s27\n\t"
                "vmaxnm.f32 s11, s11, s28\n\t"
                "vmaxnm.f32 s12, s12, s29\n\t"
                "vmaxnm.f32 s13, s13, s30\n\t"
                "vmaxnm.f32 s14, s14, s31\n\t"
                "vmul.f32 s17, s15, s16\n\t"
                "vmaxnm.f32 s15, s15, s17\n\t"
                "ldr %[rx], [%[a], #24]\n\t"
                "vstr d0, [%[rx], #0]\n\t"
                "vstr d1, [%[rx], #8]\n\t"
                "vstr d2, [%[rx], #32]\n\t"
                "vstr d3, [%[rx], #40]\n\t"
                "vstr d4, [%[rx], #64]\n\t"
                "vstr d5, [%[rx], #72]\n\t"
                "vstr d6, [%[rx], #96]\n\t"
                "vstr d7, [%[rx], #104]\n\t"
                "ldr %[rw], [%[a], #28]\n\t"
                "vldr d8, [%[rw], #0]\n\t"
                "vldr d9, [%[rw], #8]\n\t"
                "vldr d10, [%[rw], #32]\n\t"
                "vldr d11, [%[rw], #40]\n\t"
                "vldr d12, [%[rw], #64]\n\t"
                "vldr d13, [%[rw], #72]\n\t"
                "vldr d14, [%[rw], #96]\n\t"
                "vldr d15, [%[rw], #104]\n\t"
                "vadd.f32 s16, s16, s0\n\t"
                "vadd.f32 s17, s17, s1\n\t"
                "vadd.f32 s18, s18, s2\n\t"
                "vadd.f32 s19, s19, s3\n\t"
                "vadd.f32 s20, s20, s4\n\t"
                "vadd.f32 s21, s21, s5\n\t"
                "vadd.f32 s22, s22, s6\n\t"
                "vadd.f32 s23, s23, s7\n\t"
                "vadd.f32 s24, s24, s8\n\t"
                "vadd.f32 s25, s25, s9\n\t"
                "vadd.f32 s26, s26, s10\n\t"
                "vadd.f32 s27, s27, s11\n\t"
                "vadd.f32 s28, s28, s12\n\t"
                "vadd.f32 s29, s29, s13\n\t"
                "vadd.f32 s30, s30, s14\n\t"
                "vadd.f32 s31, s31, s15\n\t"
                "vstr d8, [%[rw], #0]\n\t"
                "vstr d9, [%[rw], #8]\n\t"
                "vstr d10, [%[rw], #32]\n\t"
                "vstr d11, [%[rw], #40]\n\t"
                "vstr d12, [%[rw], #64]\n\t"
                "vstr d13, [%[rw], #72]\n\t"
                "vstr d14, [%[rw], #96]\n\t"
                "vstr d15, [%[rw], #104]\n\t"
                "ldr %[rt], [%[a], #0]\n\t"
                "ldr %[rw], [%[a], #8]\n\t"
                "ldr %[rk], [%[a], #12]\n\t"
                "vldr d0, [%[rk], #16]\n\t"
                "vldr d1, [%[rk], #24]\n\t"
                "vldr d2, [%[rk], #16]\n\t"
                "vldr d3, [%[rk], #24]\n\t"
                "vldr d4, [%[rk], #16]\n\t"
                "vldr d5, [%[rk], #24]\n\t"
                "vldr d6, [%[rk], #16]\n\t"
                "vldr d7, [%[rk], #24]\n\t"
                "mov %[rk], #6\n\t"
                "1:\n\t"
                "ldr %[rx], [%[rt]], #4\n\t"
                "ldr %[rtmp], [%[a], #4]\n\t"
                "add %[rx], %[rx], %[rtmp]\n\t"
                "pld [%[rx], #128]\n\t"
                "vldr d8, [%[rx], #0]\n\t"
                "vldr d9, [%[rx], #32]\n\t"
                "vldr d10, [%[rx], #64]\n\t"
                "vldr d11, [%[rx], #96]\n\t"
                "vldr d12, [%[rw], #16]\n\t"
                "vldr d13, [%[rw], #24]\n\t"
                "vldr d14, [%[rw], #48]\n\t"
                "vldr d15, [%[rw], #56]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #8]\n\t"
                "vldr d9, [%[rx], #40]\n\t"
                "vldr d10, [%[rx], #72]\n\t"
                "vldr d11, [%[rx], #104]\n\t"
                "vldr d12, [%[rw], #80]\n\t"
                "vldr d13, [%[rw], #88]\n\t"
                "vldr d14, [%[rw], #112]\n\t"
                "vldr d15, [%[rw], #120]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #16]\n\t"
                "vldr d9, [%[rx], #48]\n\t"
                "vldr d10, [%[rx], #80]\n\t"
                "vldr d11, [%[rx], #112]\n\t"
                "vldr d12, [%[rw], #144]\n\t"
                "vldr d13, [%[rw], #152]\n\t"
                "vldr d14, [%[rw], #176]\n\t"
                "vldr d15, [%[rw], #184]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #24]\n\t"
                "vldr d9, [%[rx], #56]\n\t"
                "vldr d10, [%[rx], #88]\n\t"
                "vldr d11, [%[rx], #120]\n\t"
                "vldr d12, [%[rw], #208]\n\t"
                "vldr d13, [%[rw], #216]\n\t"
                "vldr d14, [%[rw], #240]\n\t"
                "vldr d15, [%[rw], #248]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "add %[rw], %[rw], #256\n\t"
                "subs %[rk], %[rk], #1\n\t"
                "bne 1b\n\t"
                "ldr %[rx], [%[a], #16]\n\t"
                "ldr %[rw], [%[a], #20]\n\t"
                "vldr d10, [%[rx], #0]\n\t"
                "vldr d11, [%[rx], #8]\n\t"
                "vldr d8, [%[rw], #16]\n\t"
                "vldr d9, [%[rw], #24]\n\t"
                "vfma.f32 s0, s16, s20\n\t"
                "vfma.f32 s4, s16, s21\n\t"
                "vfma.f32 s8, s16, s22\n\t"
                "vfma.f32 s12, s16, s23\n\t"
                "vfma.f32 s1, s17, s20\n\t"
                "vfma.f32 s5, s17, s21\n\t"
                "vfma.f32 s9, s17, s22\n\t"
                "vfma.f32 s13, s17, s23\n\t"
                "vfma.f32 s2, s18, s20\n\t"
                "vfma.f32 s6, s18, s21\n\t"
                "vfma.f32 s10, s18, s22\n\t"
                "vfma.f32 s14, s18, s23\n\t"
                "vfma.f32 s3, s19, s20\n\t"
                "vfma.f32 s7, s19, s21\n\t"
                "vfma.f32 s11, s19, s22\n\t"
                "vfma.f32 s15, s19, s23\n\t"
                "vldr s16, [%[a], #52]\n\t"
                "vmul.f32 s17, s0, s16\n\t"
                "vmul.f32 s18, s1, s16\n\t"
                "vmul.f32 s19, s2, s16\n\t"
                "vmul.f32 s20, s3, s16\n\t"
                "vmul.f32 s21, s4, s16\n\t"
                "vmul.f32 s22, s5, s16\n\t"
                "vmul.f32 s23, s6, s16\n\t"
                "vmul.f32 s24, s7, s16\n\t"
                "vmul.f32 s25, s8, s16\n\t"
                "vmul.f32 s26, s9, s16\n\t"
                "vmul.f32 s27, s10, s16\n\t"
                "vmul.f32 s28, s11, s16\n\t"
                "vmul.f32 s29, s12, s16\n\t"
                "vmul.f32 s30, s13, s16\n\t"
                "vmul.f32 s31, s14, s16\n\t"
                "vmaxnm.f32 s0, s0, s17\n\t"
                "vmaxnm.f32 s1, s1, s18\n\t"
                "vmaxnm.f32 s2, s2, s19\n\t"
                "vmaxnm.f32 s3, s3, s20\n\t"
                "vmaxnm.f32 s4, s4, s21\n\t"
                "vmaxnm.f32 s5, s5, s22\n\t"
                "vmaxnm.f32 s6, s6, s23\n\t"
                "vmaxnm.f32 s7, s7, s24\n\t"
                "vmaxnm.f32 s8, s8, s25\n\t"
                "vmaxnm.f32 s9, s9, s26\n\t"
                "vmaxnm.f32 s10, s10, s27\n\t"
                "vmaxnm.f32 s11, s11, s28\n\t"
                "vmaxnm.f32 s12, s12, s29\n\t"
                "vmaxnm.f32 s13, s13, s30\n\t"
                "vmaxnm.f32 s14, s14, s31\n\t"
                "vmul.f32 s17, s15, s16\n\t"
                "vmaxnm.f32 s15, s15, s17\n\t"
                "ldr %[rx], [%[a], #24]\n\t"
                "vstr d0, [%[rx], #16]\n\t"
                "vstr d1, [%[rx], #24]\n\t"
                "vstr d2, [%[rx], #48]\n\t"
                "vstr d3, [%[rx], #56]\n\t"
                "vstr d4, [%[rx], #80]\n\t"
                "vstr d5, [%[rx], #88]\n\t"
                "vstr d6, [%[rx], #112]\n\t"
                "vstr d7, [%[rx], #120]\n\t"
                "ldr %[rw], [%[a], #28]\n\t"
                "vldr d8, [%[rw], #16]\n\t"
                "vldr d9, [%[rw], #24]\n\t"
                "vldr d10, [%[rw], #48]\n\t"
                "vldr d11, [%[rw], #56]\n\t"
                "vldr d12, [%[rw], #80]\n\t"
                "vldr d13, [%[rw], #88]\n\t"
                "vldr d14, [%[rw], #112]\n\t"
                "vldr d15, [%[rw], #120]\n\t"
                "vadd.f32 s16, s16, s0\n\t"
                "vadd.f32 s17, s17, s1\n\t"
                "vadd.f32 s18, s18, s2\n\t"
                "vadd.f32 s19, s19, s3\n\t"
                "vadd.f32 s20, s20, s4\n\t"
                "vadd.f32 s21, s21, s5\n\t"
                "vadd.f32 s22, s22, s6\n\t"
                "vadd.f32 s23, s23, s7\n\t"
                "vadd.f32 s24, s24, s8\n\t"
                "vadd.f32 s25, s25, s9\n\t"
                "vadd.f32 s26, s26, s10\n\t"
                "vadd.f32 s27, s27, s11\n\t"
                "vadd.f32 s28, s28, s12\n\t"
                "vadd.f32 s29, s29, s13\n\t"
                "vadd.f32 s30, s30, s14\n\t"
                "vadd.f32 s31, s31, s15\n\t"
                "vstr d8, [%[rw], #16]\n\t"
                "vstr d9, [%[rw], #24]\n\t"
                "vstr d10, [%[rw], #48]\n\t"
                "vstr d11, [%[rw], #56]\n\t"
                "vstr d12, [%[rw], #80]\n\t"
                "vstr d13, [%[rw], #88]\n\t"
                "vstr d14, [%[rw], #112]\n\t"
                "vstr d15, [%[rw], #120]\n\t"
                : [rt] "=&r"(_rt), [rx] "=&r"(_rx), [rw] "=&r"(_rw), [rk] "=&r"(_rk), [rtmp] "=&r"(_rtmp)
                : [a] "r"(&ta)
                : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "cc", "memory");
            if (d->out) {
                int l0 = d[1].wp + f, p0 = 0, p1 = 0;
                if (d->out_cols) {
                    p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l0 >= d->out_cols ? -d->out_cols : 0);
                    int l1 = l0 + 3;
                    p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l1 >= d->out_cols ? -d->out_cols : 0);
                }
                ta.xin = tap[5] + f * 8;
                if (p0 == p1) {
                    ta.o = d->out + l0 * 8;
                    ta.om = ta.o + p0 * 8;
                } else {
                    ta.o = ta.om = r;
                }
                __asm__ volatile(
                    "ldr %[rx], [%[a], #24]\n\t"
                    "ldr %[rw], [%[a], #32]\n\t"
                    "ldr %[rt], [%[a], #36]\n\t"
                    "ldr %[rk], [%[a], #40]\n\t"
                    "vldr d0, [%[rt], #0]\n\t"
                    "vldr d1, [%[rt], #8]\n\t"
                    "vldr d2, [%[rt], #0]\n\t"
                    "vldr d3, [%[rt], #8]\n\t"
                    "vldr d4, [%[rt], #0]\n\t"
                    "vldr d5, [%[rt], #8]\n\t"
                    "vldr d6, [%[rt], #0]\n\t"
                    "vldr d7, [%[rt], #8]\n\t"
                    "vldr d8, [%[rx], #0]\n\t"
                    "vldr d9, [%[rx], #32]\n\t"
                    "vldr d10, [%[rx], #64]\n\t"
                    "vldr d11, [%[rx], #96]\n\t"
                    "vldr d12, [%[rw], #0]\n\t"
                    "vldr d13, [%[rw], #8]\n\t"
                    "vldr d14, [%[rw], #32]\n\t"
                    "vldr d15, [%[rw], #40]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #8]\n\t"
                    "vldr d9, [%[rx], #40]\n\t"
                    "vldr d10, [%[rx], #72]\n\t"
                    "vldr d11, [%[rx], #104]\n\t"
                    "vldr d12, [%[rw], #64]\n\t"
                    "vldr d13, [%[rw], #72]\n\t"
                    "vldr d14, [%[rw], #96]\n\t"
                    "vldr d15, [%[rw], #104]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #16]\n\t"
                    "vldr d9, [%[rx], #48]\n\t"
                    "vldr d10, [%[rx], #80]\n\t"
                    "vldr d11, [%[rx], #112]\n\t"
                    "vldr d12, [%[rw], #128]\n\t"
                    "vldr d13, [%[rw], #136]\n\t"
                    "vldr d14, [%[rw], #160]\n\t"
                    "vldr d15, [%[rw], #168]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #24]\n\t"
                    "vldr d9, [%[rx], #56]\n\t"
                    "vldr d10, [%[rx], #88]\n\t"
                    "vldr d11, [%[rx], #120]\n\t"
                    "vldr d12, [%[rw], #192]\n\t"
                    "vldr d13, [%[rw], #200]\n\t"
                    "vldr d14, [%[rw], #224]\n\t"
                    "vldr d15, [%[rw], #232]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rk], #0]\n\t"
                    "vldr d9, [%[rk], #8]\n\t"
                    "vldr d10, [%[rk], #32]\n\t"
                    "vldr d11, [%[rk], #40]\n\t"
                    "vldr d12, [%[rk], #64]\n\t"
                    "vldr d13, [%[rk], #72]\n\t"
                    "vldr d14, [%[rk], #96]\n\t"
                    "vldr d15, [%[rk], #104]\n\t"
                    "vadd.f32 s0, s0, s16\n\t"
                    "vadd.f32 s1, s1, s17\n\t"
                    "vadd.f32 s2, s2, s18\n\t"
                    "vadd.f32 s3, s3, s19\n\t"
                    "vadd.f32 s4, s4, s20\n\t"
                    "vadd.f32 s5, s5, s21\n\t"
                    "vadd.f32 s6, s6, s22\n\t"
                    "vadd.f32 s7, s7, s23\n\t"
                    "vadd.f32 s8, s8, s24\n\t"
                    "vadd.f32 s9, s9, s25\n\t"
                    "vadd.f32 s10, s10, s26\n\t"
                    "vadd.f32 s11, s11, s27\n\t"
                    "vadd.f32 s12, s12, s28\n\t"
                    "vadd.f32 s13, s13, s29\n\t"
                    "vadd.f32 s14, s14, s30\n\t"
                    "vadd.f32 s15, s15, s31\n\t"
                    "ldr %[rtmp], [%[a], #44]\n\t"
                    "vstr d0, [%[rtmp], #0]\n\t"
                    "vstr d1, [%[rtmp], #8]\n\t"
                    "vstr d2, [%[rtmp], #32]\n\t"
                    "vstr d3, [%[rtmp], #40]\n\t"
                    "vstr d4, [%[rtmp], #64]\n\t"
                    "vstr d5, [%[rtmp], #72]\n\t"
                    "vstr d6, [%[rtmp], #96]\n\t"
                    "vstr d7, [%[rtmp], #104]\n\t"
                    "ldr %[rt], [%[a], #48]\n\t"
                    "cmp %[rt], %[rtmp]\n\t"
                    "beq 2f\n\t"
                    "vstr d0, [%[rt], #0]\n\t"
                    "vstr d1, [%[rt], #8]\n\t"
                    "vstr d2, [%[rt], #32]\n\t"
                    "vstr d3, [%[rt], #40]\n\t"
                    "vstr d4, [%[rt], #64]\n\t"
                    "vstr d5, [%[rt], #72]\n\t"
                    "vstr d6, [%[rt], #96]\n\t"
                    "vstr d7, [%[rt], #104]\n\t"
                    "2:\n\t"
                    "ldr %[rt], [%[a], #36]\n\t"
                    "vldr d0, [%[rt], #16]\n\t"
                    "vldr d1, [%[rt], #24]\n\t"
                    "vldr d2, [%[rt], #16]\n\t"
                    "vldr d3, [%[rt], #24]\n\t"
                    "vldr d4, [%[rt], #16]\n\t"
                    "vldr d5, [%[rt], #24]\n\t"
                    "vldr d6, [%[rt], #16]\n\t"
                    "vldr d7, [%[rt], #24]\n\t"
                    "vldr d8, [%[rx], #0]\n\t"
                    "vldr d9, [%[rx], #32]\n\t"
                    "vldr d10, [%[rx], #64]\n\t"
                    "vldr d11, [%[rx], #96]\n\t"
                    "vldr d12, [%[rw], #16]\n\t"
                    "vldr d13, [%[rw], #24]\n\t"
                    "vldr d14, [%[rw], #48]\n\t"
                    "vldr d15, [%[rw], #56]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #8]\n\t"
                    "vldr d9, [%[rx], #40]\n\t"
                    "vldr d10, [%[rx], #72]\n\t"
                    "vldr d11, [%[rx], #104]\n\t"
                    "vldr d12, [%[rw], #80]\n\t"
                    "vldr d13, [%[rw], #88]\n\t"
                    "vldr d14, [%[rw], #112]\n\t"
                    "vldr d15, [%[rw], #120]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #16]\n\t"
                    "vldr d9, [%[rx], #48]\n\t"
                    "vldr d10, [%[rx], #80]\n\t"
                    "vldr d11, [%[rx], #112]\n\t"
                    "vldr d12, [%[rw], #144]\n\t"
                    "vldr d13, [%[rw], #152]\n\t"
                    "vldr d14, [%[rw], #176]\n\t"
                    "vldr d15, [%[rw], #184]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #24]\n\t"
                    "vldr d9, [%[rx], #56]\n\t"
                    "vldr d10, [%[rx], #88]\n\t"
                    "vldr d11, [%[rx], #120]\n\t"
                    "vldr d12, [%[rw], #208]\n\t"
                    "vldr d13, [%[rw], #216]\n\t"
                    "vldr d14, [%[rw], #240]\n\t"
                    "vldr d15, [%[rw], #248]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rk], #16]\n\t"
                    "vldr d9, [%[rk], #24]\n\t"
                    "vldr d10, [%[rk], #48]\n\t"
                    "vldr d11, [%[rk], #56]\n\t"
                    "vldr d12, [%[rk], #80]\n\t"
                    "vldr d13, [%[rk], #88]\n\t"
                    "vldr d14, [%[rk], #112]\n\t"
                    "vldr d15, [%[rk], #120]\n\t"
                    "vadd.f32 s0, s0, s16\n\t"
                    "vadd.f32 s1, s1, s17\n\t"
                    "vadd.f32 s2, s2, s18\n\t"
                    "vadd.f32 s3, s3, s19\n\t"
                    "vadd.f32 s4, s4, s20\n\t"
                    "vadd.f32 s5, s5, s21\n\t"
                    "vadd.f32 s6, s6, s22\n\t"
                    "vadd.f32 s7, s7, s23\n\t"
                    "vadd.f32 s8, s8, s24\n\t"
                    "vadd.f32 s9, s9, s25\n\t"
                    "vadd.f32 s10, s10, s26\n\t"
                    "vadd.f32 s11, s11, s27\n\t"
                    "vadd.f32 s12, s12, s28\n\t"
                    "vadd.f32 s13, s13, s29\n\t"
                    "vadd.f32 s14, s14, s30\n\t"
                    "vadd.f32 s15, s15, s31\n\t"
                    "ldr %[rtmp], [%[a], #44]\n\t"
                    "vstr d0, [%[rtmp], #16]\n\t"
                    "vstr d1, [%[rtmp], #24]\n\t"
                    "vstr d2, [%[rtmp], #48]\n\t"
                    "vstr d3, [%[rtmp], #56]\n\t"
                    "vstr d4, [%[rtmp], #80]\n\t"
                    "vstr d5, [%[rtmp], #88]\n\t"
                    "vstr d6, [%[rtmp], #112]\n\t"
                    "vstr d7, [%[rtmp], #120]\n\t"
                    "ldr %[rt], [%[a], #48]\n\t"
                    "cmp %[rt], %[rtmp]\n\t"
                    "beq 2f\n\t"
                    "vstr d0, [%[rt], #16]\n\t"
                    "vstr d1, [%[rt], #24]\n\t"
                    "vstr d2, [%[rt], #48]\n\t"
                    "vstr d3, [%[rt], #56]\n\t"
                    "vstr d4, [%[rt], #80]\n\t"
                    "vstr d5, [%[rt], #88]\n\t"
                    "vstr d6, [%[rt], #112]\n\t"
                    "vstr d7, [%[rt], #120]\n\t"
                    "2:\n\t"
                    "ldr %[rt], [%[a], #36]\n\t"
                    : [rt] "=&r"(_rt), [rx] "=&r"(_rx), [rw] "=&r"(_rw), [rk] "=&r"(_rk), [rtmp] "=&r"(_rtmp)
                    : [a] "r"(&ta)
                    : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "cc", "memory");
                if (p0 != p1) {
                    for (int t = 0; t < 4; t++) {
                        int l = l0 + t;
                        int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l >= d->out_cols ? -d->out_cols : 0);
                        for (int i = 0; i < 8; i++) {
                            d->out[l * 8 + i] = r[t * 8 + i];
                            if (p) d->out[(l + p) * 8 + i] = r[t * 8 + i];
                        }
                    }
                }
            }
        }
        (void)_rt; (void)_rx; (void)_rw; (void)_rk; (void)_rtmp;
    }
#endif
    for (; f + 4 <= blk->nf; f += 4) {
        float act[32];
        const float cv0_0 = blk->cond[(f + 0) * 1 + 0];
        const float cv1_0 = blk->cond[(f + 1) * 1 + 0];
        const float cv2_0 = blk->cond[(f + 2) * 1 + 0];
        const float cv3_0 = blk->cond[(f + 3) * 1 + 0];
        float* restrict h = blk->head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            float a1_0 = cb[0];
            float a1_1 = cb[1];
            float a1_2 = cb[2];
            float a1_3 = cb[3];
            float a2_0 = cb[0];
            float a2_1 = cb[1];
            float a2_2 = cb[2];
            float a2_3 = cb[3];
            float a3_0 = cb[0];
            float a3_1 = cb[1];
            float a3_2 = cb[2];
            float a3_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a1_0 = NAM_FMA(m0_0, cv1_0, a1_0);
            a2_0 = NAM_FMA(m0_0, cv2_0, a2_0);
            a3_0 = NAM_FMA(m0_0, cv3_0, a3_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a1_1 = NAM_FMA(m0_1, cv1_0, a1_1);
            a2_1 = NAM_FMA(m0_1, cv2_0, a2_1);
            a3_1 = NAM_FMA(m0_1, cv3_0, a3_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a1_2 = NAM_FMA(m0_2, cv1_0, a1_2);
            a2_2 = NAM_FMA(m0_2, cv2_0, a2_2);
            a3_2 = NAM_FMA(m0_2, cv3_0, a3_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            a1_3 = NAM_FMA(m0_3, cv1_0, a1_3);
            a2_3 = NAM_FMA(m0_3, cv2_0, a2_3);
            a3_3 = NAM_FMA(m0_3, cv3_0, a3_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            const float s_a1_0 = a1_0 * 0.01f;
            const float s_a1_1 = a1_1 * 0.01f;
            const float s_a1_2 = a1_2 * 0.01f;
            const float s_a1_3 = a1_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            a1_0 = fmaxf(a1_0, s_a1_0);
            a1_1 = fmaxf(a1_1, s_a1_1);
            a1_2 = fmaxf(a1_2, s_a1_2);
            a1_3 = fmaxf(a1_3, s_a1_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            act[8] = a1_0;
            act[9] = a1_1;
            act[10] = a1_2;
            act[11] = a1_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
            float h1_0 = h[8];
            float h1_1 = h[9];
            float h1_2 = h[10];
            float h1_3 = h[11];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3), "+w"(h1_0), "+w"(h1_1), "+w"(h1_2), "+w"(h1_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h1_0 += a1_0;
            h1_1 += a1_1;
            h1_2 += a1_2;
            h1_3 += a1_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
            h[8] = h1_0;
            h[9] = h1_1;
            h[10] = h1_2;
            h[11] = h1_3;
            const float s_a2_0 = a2_0 * 0.01f;
            const float s_a2_1 = a2_1 * 0.01f;
            const float s_a2_2 = a2_2 * 0.01f;
            const float s_a2_3 = a2_3 * 0.01f;
            const float s_a3_0 = a3_0 * 0.01f;
            const float s_a3_1 = a3_1 * 0.01f;
            const float s_a3_2 = a3_2 * 0.01f;
            const float s_a3_3 = a3_3 * 0.01f;
            a2_0 = fmaxf(a2_0, s_a2_0);
            a2_1 = fmaxf(a2_1, s_a2_1);
            a2_2 = fmaxf(a2_2, s_a2_2);
            a2_3 = fmaxf(a2_3, s_a2_3);
            a3_0 = fmaxf(a3_0, s_a3_0);
            a3_1 = fmaxf(a3_1, s_a3_1);
            a3_2 = fmaxf(a3_2, s_a3_2);
            a3_3 = fmaxf(a3_3, s_a3_3);
            act[16] = a2_0;
            act[17] = a2_1;
            act[18] = a2_2;
            act[19] = a2_3;
            act[24] = a3_0;
            act[25] = a3_1;
            act[26] = a3_2;
            act[27] = a3_3;
            float h2_0 = h[16];
            float h2_1 = h[17];
            float h2_2 = h[18];
            float h2_3 = h[19];
            float h3_0 = h[24];
            float h3_1 = h[25];
            float h3_2 = h[26];
            float h3_3 = h[27];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_0), "+w"(h2_1), "+w"(h2_2), "+w"(h2_3), "+w"(h3_0), "+w"(h3_1), "+w"(h3_2), "+w"(h3_3));
#endif
            h2_0 += a2_0;
            h2_1 += a2_1;
            h2_2 += a2_2;
            h2_3 += a2_3;
            h3_0 += a3_0;
            h3_1 += a3_1;
            h3_2 += a3_2;
            h3_3 += a3_3;
            h[16] = h2_0;
            h[17] = h2_1;
            h[18] = h2_2;
            h[19] = h2_3;
            h[24] = h3_0;
            h[25] = h3_1;
            h[26] = h3_2;
            h[27] = h3_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            float a1_4 = cb[4];
            float a1_5 = cb[5];
            float a1_6 = cb[6];
            float a1_7 = cb[7];
            float a2_4 = cb[4];
            float a2_5 = cb[5];
            float a2_6 = cb[6];
            float a2_7 = cb[7];
            float a3_4 = cb[4];
            float a3_5 = cb[5];
            float a3_6 = cb[6];
            float a3_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a1_4 = NAM_FMA(m0_4, cv1_0, a1_4);
            a2_4 = NAM_FMA(m0_4, cv2_0, a2_4);
            a3_4 = NAM_FMA(m0_4, cv3_0, a3_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a1_5 = NAM_FMA(m0_5, cv1_0, a1_5);
            a2_5 = NAM_FMA(m0_5, cv2_0, a2_5);
            a3_5 = NAM_FMA(m0_5, cv3_0, a3_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a1_6 = NAM_FMA(m0_6, cv1_0, a1_6);
            a2_6 = NAM_FMA(m0_6, cv2_0, a2_6);
            a3_6 = NAM_FMA(m0_6, cv3_0, a3_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            a1_7 = NAM_FMA(m0_7, cv1_0, a1_7);
            a2_7 = NAM_FMA(m0_7, cv2_0, a2_7);
            a3_7 = NAM_FMA(m0_7, cv3_0, a3_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            const float s_a1_4 = a1_4 * 0.01f;
            const float s_a1_5 = a1_5 * 0.01f;
            const float s_a1_6 = a1_6 * 0.01f;
            const float s_a1_7 = a1_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            a1_4 = fmaxf(a1_4, s_a1_4);
            a1_5 = fmaxf(a1_5, s_a1_5);
            a1_6 = fmaxf(a1_6, s_a1_6);
            a1_7 = fmaxf(a1_7, s_a1_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            act[12] = a1_4;
            act[13] = a1_5;
            act[14] = a1_6;
            act[15] = a1_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
            float h1_4 = h[12];
            float h1_5 = h[13];
            float h1_6 = h[14];
            float h1_7 = h[15];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7), "+w"(h1_4), "+w"(h1_5), "+w"(h1_6), "+w"(h1_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h1_4 += a1_4;
            h1_5 += a1_5;
            h1_6 += a1_6;
            h1_7 += a1_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
            h[12] = h1_4;
            h[13] = h1_5;
            h[14] = h1_6;
            h[15] = h1_7;
            const float s_a2_4 = a2_4 * 0.01f;
            const float s_a2_5 = a2_5 * 0.01f;
            const float s_a2_6 = a2_6 * 0.01f;
            const float s_a2_7 = a2_7 * 0.01f;
            const float s_a3_4 = a3_4 * 0.01f;
            const float s_a3_5 = a3_5 * 0.01f;
            const float s_a3_6 = a3_6 * 0.01f;
            const float s_a3_7 = a3_7 * 0.01f;
            a2_4 = fmaxf(a2_4, s_a2_4);
            a2_5 = fmaxf(a2_5, s_a2_5);
            a2_6 = fmaxf(a2_6, s_a2_6);
            a2_7 = fmaxf(a2_7, s_a2_7);
            a3_4 = fmaxf(a3_4, s_a3_4);
            a3_5 = fmaxf(a3_5, s_a3_5);
            a3_6 = fmaxf(a3_6, s_a3_6);
            a3_7 = fmaxf(a3_7, s_a3_7);
            act[20] = a2_4;
            act[21] = a2_5;
            act[22] = a2_6;
            act[23] = a2_7;
            act[28] = a3_4;
            act[29] = a3_5;
            act[30] = a3_6;
            act[31] = a3_7;
            float h2_4 = h[20];
            float h2_5 = h[21];
            float h2_6 = h[22];
            float h2_7 = h[23];
            float h3_4 = h[28];
            float h3_5 = h[29];
            float h3_6 = h[30];
            float h3_7 = h[31];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_4), "+w"(h2_5), "+w"(h2_6), "+w"(h2_7), "+w"(h3_4), "+w"(h3_5), "+w"(h3_6), "+w"(h3_7));
#endif
            h2_4 += a2_4;
            h2_5 += a2_5;
            h2_6 += a2_6;
            h2_7 += a2_7;
            h3_4 += a3_4;
            h3_5 += a3_5;
            h3_6 += a3_6;
            h3_7 += a3_7;
            h[20] = h2_4;
            h[21] = h2_5;
            h[22] = h2_6;
            h[23] = h2_7;
            h[28] = h3_4;
            h[29] = h3_5;
            h[30] = h3_6;
            h[31] = h3_7;
        }
        if (d->out) {
            const float* restrict xin = tap[5] + f * 8;
            float* restrict o = d->out + (d[1].wp + f) * 8;
            int l0 = d[1].wp + f, p0 = 0, p1 = 0;
            if (d->out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l0 >= d->out_cols ? -d->out_cols : 0);
                int l1 = l0 + 3;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l1 >= d->out_cols ? -d->out_cols : 0);
            }
            float r[32];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                float a1_0 = lb[0];
                float a1_1 = lb[1];
                float a1_2 = lb[2];
                float a1_3 = lb[3];
                float a2_0 = lb[0];
                float a2_1 = lb[1];
                float a2_2 = lb[2];
                float a2_3 = lb[3];
                float a3_0 = lb[0];
                float a3_1 = lb[1];
                float a3_2 = lb[2];
                float a3_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
                float xi1_0 = xin[8];
                float xi1_1 = xin[9];
                float xi1_2 = xin[10];
                float xi1_3 = xin[11];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3), "+w"(xi1_0), "+w"(xi1_1), "+w"(xi1_2), "+w"(xi1_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                a1_0 += xi1_0;
                a1_1 += xi1_1;
                a1_2 += xi1_2;
                a1_3 += xi1_3;
                float xi2_0 = xin[16];
                float xi2_1 = xin[17];
                float xi2_2 = xin[18];
                float xi2_3 = xin[19];
                float xi3_0 = xin[24];
                float xi3_1 = xin[25];
                float xi3_2 = xin[26];
                float xi3_3 = xin[27];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_0), "+w"(xi2_1), "+w"(xi2_2), "+w"(xi2_3), "+w"(xi3_0), "+w"(xi3_1), "+w"(xi3_2), "+w"(xi3_3));
#endif
                a2_0 += xi2_0;
                a2_1 += xi2_1;
                a2_2 += xi2_2;
                a2_3 += xi2_3;
                a3_0 += xi3_0;
                a3_1 += xi3_1;
                a3_2 += xi3_2;
                a3_3 += xi3_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    o[8] = a1_0;
                    o[9] = a1_1;
                    o[10] = a1_2;
                    o[11] = a1_3;
                    o[16] = a2_0;
                    o[17] = a2_1;
                    o[18] = a2_2;
                    o[19] = a2_3;
                    o[24] = a3_0;
                    o[25] = a3_1;
                    o[26] = a3_2;
                    o[27] = a3_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                        om[8] = a1_0;
                        om[9] = a1_1;
                        om[10] = a1_2;
                        om[11] = a1_3;
                        om[16] = a2_0;
                        om[17] = a2_1;
                        om[18] = a2_2;
                        om[19] = a2_3;
                        om[24] = a3_0;
                        om[25] = a3_1;
                        om[26] = a3_2;
                        om[27] = a3_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                    r[8] = a1_0;
                    r[9] = a1_1;
                    r[10] = a1_2;
                    r[11] = a1_3;
                    r[16] = a2_0;
                    r[17] = a2_1;
                    r[18] = a2_2;
                    r[19] = a2_3;
                    r[24] = a3_0;
                    r[25] = a3_1;
                    r[26] = a3_2;
                    r[27] = a3_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                float a1_4 = lb[4];
                float a1_5 = lb[5];
                float a1_6 = lb[6];
                float a1_7 = lb[7];
                float a2_4 = lb[4];
                float a2_5 = lb[5];
                float a2_6 = lb[6];
                float a2_7 = lb[7];
                float a3_4 = lb[4];
                float a3_5 = lb[5];
                float a3_6 = lb[6];
                float a3_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
                float xi1_4 = xin[12];
                float xi1_5 = xin[13];
                float xi1_6 = xin[14];
                float xi1_7 = xin[15];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7), "+w"(xi1_4), "+w"(xi1_5), "+w"(xi1_6), "+w"(xi1_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                a1_4 += xi1_4;
                a1_5 += xi1_5;
                a1_6 += xi1_6;
                a1_7 += xi1_7;
                float xi2_4 = xin[20];
                float xi2_5 = xin[21];
                float xi2_6 = xin[22];
                float xi2_7 = xin[23];
                float xi3_4 = xin[28];
                float xi3_5 = xin[29];
                float xi3_6 = xin[30];
                float xi3_7 = xin[31];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_4), "+w"(xi2_5), "+w"(xi2_6), "+w"(xi2_7), "+w"(xi3_4), "+w"(xi3_5), "+w"(xi3_6), "+w"(xi3_7));
#endif
                a2_4 += xi2_4;
                a2_5 += xi2_5;
                a2_6 += xi2_6;
                a2_7 += xi2_7;
                a3_4 += xi3_4;
                a3_5 += xi3_5;
                a3_6 += xi3_6;
                a3_7 += xi3_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    o[12] = a1_4;
                    o[13] = a1_5;
                    o[14] = a1_6;
                    o[15] = a1_7;
                    o[20] = a2_4;
                    o[21] = a2_5;
                    o[22] = a2_6;
                    o[23] = a2_7;
                    o[28] = a3_4;
                    o[29] = a3_5;
                    o[30] = a3_6;
                    o[31] = a3_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                        om[12] = a1_4;
                        om[13] = a1_5;
                        om[14] = a1_6;
                        om[15] = a1_7;
                        om[20] = a2_4;
                        om[21] = a2_5;
                        om[22] = a2_6;
                        om[23] = a2_7;
                        om[28] = a3_4;
                        om[29] = a3_5;
                        om[30] = a3_6;
                        om[31] = a3_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                    r[12] = a1_4;
                    r[13] = a1_5;
                    r[14] = a1_6;
                    r[15] = a1_7;
                    r[20] = a2_4;
                    r[21] = a2_5;
                    r[22] = a2_6;
                    r[23] = a2_7;
                    r[28] = a3_4;
                    r[29] = a3_5;
                    r[30] = a3_6;
                    r[31] = a3_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 4; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l >= d->out_cols ? -d->out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
    for (; f < blk->nf; f++) {
        float act[8];
        const float cv0_0 = blk->cond[(f + 0) * 1 + 0];
        float* restrict h = blk->head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = xk[1];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = xk[2];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = xk[3];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = xk[4];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = xk[5];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = xk[6];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = xk[7];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 6; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = xk[1];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = xk[2];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = xk[3];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = xk[4];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = xk[5];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = xk[6];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = xk[7];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
        }
        if (d->out) {
            const float* restrict xin = tap[5] + f * 8;
            float* restrict o = d->out + (d[1].wp + f) * 8;
            int l0 = d[1].wp + f, p0 = 0, p1 = 0;
            if (d->out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l0 >= d->out_cols ? -d->out_cols : 0);
                int l1 = l0 + 0;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l1 >= d->out_cols ? -d->out_cols : 0);
            }
            float r[8];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = act[1];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = act[2];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = act[3];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = act[4];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = act[5];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = act[6];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = act[7];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = act[1];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = act[2];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = act[3];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = act[4];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = act[5];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = act[6];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = act[7];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 1; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l >= d->out_cols ? -d->out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
#else
    nam_la0_layer_k6_c(d->w, d->rb, d->wp, d->cols, d->dil, blk->cond, blk->head,
        d->out, d[1].wp, d->out_cols, blk->nf);
#endif
    { const int n = d->wp + blk->nf; d->wp = n >= d->cols ? n - d->cols : n; }
}

/* Layer array 0, kernel size 15: C=8 B=8.
 * Conv tile T=4 frames x O=4 outputs, J=1 input channels per load run;
 * residual 1x1 tile T=4 x O=4, J=1. */
#if !NAM_M7_ASM
static NAM_NOINLINE void nam_la0_layer_k15_c(
    const float* restrict w, const float* restrict rb, int wp, int cols, int dil,
    const float* restrict cond, float* restrict head,
    float* restrict out, int out_lin, int out_cols, int nf)
{
    const float* tap[15];
    for (int k = 0; k < 15; k++) {
        int c = wp - (14 - k) * dil;
        if (c < 0) c += cols;
        tap[k] = rb + c * 8;
    }
    const float* restrict cb = w + 960;
    const float* restrict mx = w + 968;
    const float* restrict lw = w + 976;
    const float* restrict lb = w + 1040;
    NAM_OPAQUE(cb); NAM_OPAQUE(mx); NAM_OPAQUE(lw); NAM_OPAQUE(lb);
    int f = 0;
    for (; f + 4 <= nf; f += 4) {
        float act[32];
        const float cv0_0 = cond[(f + 0) * 1 + 0];
        const float cv1_0 = cond[(f + 1) * 1 + 0];
        const float cv2_0 = cond[(f + 2) * 1 + 0];
        const float cv3_0 = cond[(f + 3) * 1 + 0];
        float* restrict h = head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            float a1_0 = cb[0];
            float a1_1 = cb[1];
            float a1_2 = cb[2];
            float a1_3 = cb[3];
            float a2_0 = cb[0];
            float a2_1 = cb[1];
            float a2_2 = cb[2];
            float a2_3 = cb[3];
            float a3_0 = cb[0];
            float a3_1 = cb[1];
            float a3_2 = cb[2];
            float a3_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a1_0 = NAM_FMA(m0_0, cv1_0, a1_0);
            a2_0 = NAM_FMA(m0_0, cv2_0, a2_0);
            a3_0 = NAM_FMA(m0_0, cv3_0, a3_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a1_1 = NAM_FMA(m0_1, cv1_0, a1_1);
            a2_1 = NAM_FMA(m0_1, cv2_0, a2_1);
            a3_1 = NAM_FMA(m0_1, cv3_0, a3_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a1_2 = NAM_FMA(m0_2, cv1_0, a1_2);
            a2_2 = NAM_FMA(m0_2, cv2_0, a2_2);
            a3_2 = NAM_FMA(m0_2, cv3_0, a3_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            a1_3 = NAM_FMA(m0_3, cv1_0, a1_3);
            a2_3 = NAM_FMA(m0_3, cv2_0, a2_3);
            a3_3 = NAM_FMA(m0_3, cv3_0, a3_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            const float s_a1_0 = a1_0 * 0.01f;
            const float s_a1_1 = a1_1 * 0.01f;
            const float s_a1_2 = a1_2 * 0.01f;
            const float s_a1_3 = a1_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            a1_0 = fmaxf(a1_0, s_a1_0);
            a1_1 = fmaxf(a1_1, s_a1_1);
            a1_2 = fmaxf(a1_2, s_a1_2);
            a1_3 = fmaxf(a1_3, s_a1_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            act[8] = a1_0;
            act[9] = a1_1;
            act[10] = a1_2;
            act[11] = a1_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
            float h1_0 = h[8];
            float h1_1 = h[9];
            float h1_2 = h[10];
            float h1_3 = h[11];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3), "+w"(h1_0), "+w"(h1_1), "+w"(h1_2), "+w"(h1_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h1_0 += a1_0;
            h1_1 += a1_1;
            h1_2 += a1_2;
            h1_3 += a1_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
            h[8] = h1_0;
            h[9] = h1_1;
            h[10] = h1_2;
            h[11] = h1_3;
            const float s_a2_0 = a2_0 * 0.01f;
            const float s_a2_1 = a2_1 * 0.01f;
            const float s_a2_2 = a2_2 * 0.01f;
            const float s_a2_3 = a2_3 * 0.01f;
            const float s_a3_0 = a3_0 * 0.01f;
            const float s_a3_1 = a3_1 * 0.01f;
            const float s_a3_2 = a3_2 * 0.01f;
            const float s_a3_3 = a3_3 * 0.01f;
            a2_0 = fmaxf(a2_0, s_a2_0);
            a2_1 = fmaxf(a2_1, s_a2_1);
            a2_2 = fmaxf(a2_2, s_a2_2);
            a2_3 = fmaxf(a2_3, s_a2_3);
            a3_0 = fmaxf(a3_0, s_a3_0);
            a3_1 = fmaxf(a3_1, s_a3_1);
            a3_2 = fmaxf(a3_2, s_a3_2);
            a3_3 = fmaxf(a3_3, s_a3_3);
            act[16] = a2_0;
            act[17] = a2_1;
            act[18] = a2_2;
            act[19] = a2_3;
            act[24] = a3_0;
            act[25] = a3_1;
            act[26] = a3_2;
            act[27] = a3_3;
            float h2_0 = h[16];
            float h2_1 = h[17];
            float h2_2 = h[18];
            float h2_3 = h[19];
            float h3_0 = h[24];
            float h3_1 = h[25];
            float h3_2 = h[26];
            float h3_3 = h[27];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_0), "+w"(h2_1), "+w"(h2_2), "+w"(h2_3), "+w"(h3_0), "+w"(h3_1), "+w"(h3_2), "+w"(h3_3));
#endif
            h2_0 += a2_0;
            h2_1 += a2_1;
            h2_2 += a2_2;
            h2_3 += a2_3;
            h3_0 += a3_0;
            h3_1 += a3_1;
            h3_2 += a3_2;
            h3_3 += a3_3;
            h[16] = h2_0;
            h[17] = h2_1;
            h[18] = h2_2;
            h[19] = h2_3;
            h[24] = h3_0;
            h[25] = h3_1;
            h[26] = h3_2;
            h[27] = h3_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            float a1_4 = cb[4];
            float a1_5 = cb[5];
            float a1_6 = cb[6];
            float a1_7 = cb[7];
            float a2_4 = cb[4];
            float a2_5 = cb[5];
            float a2_6 = cb[6];
            float a2_7 = cb[7];
            float a3_4 = cb[4];
            float a3_5 = cb[5];
            float a3_6 = cb[6];
            float a3_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a1_4 = NAM_FMA(m0_4, cv1_0, a1_4);
            a2_4 = NAM_FMA(m0_4, cv2_0, a2_4);
            a3_4 = NAM_FMA(m0_4, cv3_0, a3_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a1_5 = NAM_FMA(m0_5, cv1_0, a1_5);
            a2_5 = NAM_FMA(m0_5, cv2_0, a2_5);
            a3_5 = NAM_FMA(m0_5, cv3_0, a3_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a1_6 = NAM_FMA(m0_6, cv1_0, a1_6);
            a2_6 = NAM_FMA(m0_6, cv2_0, a2_6);
            a3_6 = NAM_FMA(m0_6, cv3_0, a3_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            a1_7 = NAM_FMA(m0_7, cv1_0, a1_7);
            a2_7 = NAM_FMA(m0_7, cv2_0, a2_7);
            a3_7 = NAM_FMA(m0_7, cv3_0, a3_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            const float s_a1_4 = a1_4 * 0.01f;
            const float s_a1_5 = a1_5 * 0.01f;
            const float s_a1_6 = a1_6 * 0.01f;
            const float s_a1_7 = a1_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            a1_4 = fmaxf(a1_4, s_a1_4);
            a1_5 = fmaxf(a1_5, s_a1_5);
            a1_6 = fmaxf(a1_6, s_a1_6);
            a1_7 = fmaxf(a1_7, s_a1_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            act[12] = a1_4;
            act[13] = a1_5;
            act[14] = a1_6;
            act[15] = a1_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
            float h1_4 = h[12];
            float h1_5 = h[13];
            float h1_6 = h[14];
            float h1_7 = h[15];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7), "+w"(h1_4), "+w"(h1_5), "+w"(h1_6), "+w"(h1_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h1_4 += a1_4;
            h1_5 += a1_5;
            h1_6 += a1_6;
            h1_7 += a1_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
            h[12] = h1_4;
            h[13] = h1_5;
            h[14] = h1_6;
            h[15] = h1_7;
            const float s_a2_4 = a2_4 * 0.01f;
            const float s_a2_5 = a2_5 * 0.01f;
            const float s_a2_6 = a2_6 * 0.01f;
            const float s_a2_7 = a2_7 * 0.01f;
            const float s_a3_4 = a3_4 * 0.01f;
            const float s_a3_5 = a3_5 * 0.01f;
            const float s_a3_6 = a3_6 * 0.01f;
            const float s_a3_7 = a3_7 * 0.01f;
            a2_4 = fmaxf(a2_4, s_a2_4);
            a2_5 = fmaxf(a2_5, s_a2_5);
            a2_6 = fmaxf(a2_6, s_a2_6);
            a2_7 = fmaxf(a2_7, s_a2_7);
            a3_4 = fmaxf(a3_4, s_a3_4);
            a3_5 = fmaxf(a3_5, s_a3_5);
            a3_6 = fmaxf(a3_6, s_a3_6);
            a3_7 = fmaxf(a3_7, s_a3_7);
            act[20] = a2_4;
            act[21] = a2_5;
            act[22] = a2_6;
            act[23] = a2_7;
            act[28] = a3_4;
            act[29] = a3_5;
            act[30] = a3_6;
            act[31] = a3_7;
            float h2_4 = h[20];
            float h2_5 = h[21];
            float h2_6 = h[22];
            float h2_7 = h[23];
            float h3_4 = h[28];
            float h3_5 = h[29];
            float h3_6 = h[30];
            float h3_7 = h[31];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_4), "+w"(h2_5), "+w"(h2_6), "+w"(h2_7), "+w"(h3_4), "+w"(h3_5), "+w"(h3_6), "+w"(h3_7));
#endif
            h2_4 += a2_4;
            h2_5 += a2_5;
            h2_6 += a2_6;
            h2_7 += a2_7;
            h3_4 += a3_4;
            h3_5 += a3_5;
            h3_6 += a3_6;
            h3_7 += a3_7;
            h[20] = h2_4;
            h[21] = h2_5;
            h[22] = h2_6;
            h[23] = h2_7;
            h[28] = h3_4;
            h[29] = h3_5;
            h[30] = h3_6;
            h[31] = h3_7;
        }
        if (out) {
            const float* restrict xin = tap[14] + f * 8;
            float* restrict o = out + (out_lin + f) * 8;
            int l0 = out_lin + f, p0 = 0, p1 = 0;
            if (out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l0 >= out_cols ? -out_cols : 0);
                int l1 = l0 + 3;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l1 >= out_cols ? -out_cols : 0);
            }
            float r[32];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                float a1_0 = lb[0];
                float a1_1 = lb[1];
                float a1_2 = lb[2];
                float a1_3 = lb[3];
                float a2_0 = lb[0];
                float a2_1 = lb[1];
                float a2_2 = lb[2];
                float a2_3 = lb[3];
                float a3_0 = lb[0];
                float a3_1 = lb[1];
                float a3_2 = lb[2];
                float a3_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
                float xi1_0 = xin[8];
                float xi1_1 = xin[9];
                float xi1_2 = xin[10];
                float xi1_3 = xin[11];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3), "+w"(xi1_0), "+w"(xi1_1), "+w"(xi1_2), "+w"(xi1_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                a1_0 += xi1_0;
                a1_1 += xi1_1;
                a1_2 += xi1_2;
                a1_3 += xi1_3;
                float xi2_0 = xin[16];
                float xi2_1 = xin[17];
                float xi2_2 = xin[18];
                float xi2_3 = xin[19];
                float xi3_0 = xin[24];
                float xi3_1 = xin[25];
                float xi3_2 = xin[26];
                float xi3_3 = xin[27];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_0), "+w"(xi2_1), "+w"(xi2_2), "+w"(xi2_3), "+w"(xi3_0), "+w"(xi3_1), "+w"(xi3_2), "+w"(xi3_3));
#endif
                a2_0 += xi2_0;
                a2_1 += xi2_1;
                a2_2 += xi2_2;
                a2_3 += xi2_3;
                a3_0 += xi3_0;
                a3_1 += xi3_1;
                a3_2 += xi3_2;
                a3_3 += xi3_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    o[8] = a1_0;
                    o[9] = a1_1;
                    o[10] = a1_2;
                    o[11] = a1_3;
                    o[16] = a2_0;
                    o[17] = a2_1;
                    o[18] = a2_2;
                    o[19] = a2_3;
                    o[24] = a3_0;
                    o[25] = a3_1;
                    o[26] = a3_2;
                    o[27] = a3_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                        om[8] = a1_0;
                        om[9] = a1_1;
                        om[10] = a1_2;
                        om[11] = a1_3;
                        om[16] = a2_0;
                        om[17] = a2_1;
                        om[18] = a2_2;
                        om[19] = a2_3;
                        om[24] = a3_0;
                        om[25] = a3_1;
                        om[26] = a3_2;
                        om[27] = a3_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                    r[8] = a1_0;
                    r[9] = a1_1;
                    r[10] = a1_2;
                    r[11] = a1_3;
                    r[16] = a2_0;
                    r[17] = a2_1;
                    r[18] = a2_2;
                    r[19] = a2_3;
                    r[24] = a3_0;
                    r[25] = a3_1;
                    r[26] = a3_2;
                    r[27] = a3_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                float a1_4 = lb[4];
                float a1_5 = lb[5];
                float a1_6 = lb[6];
                float a1_7 = lb[7];
                float a2_4 = lb[4];
                float a2_5 = lb[5];
                float a2_6 = lb[6];
                float a2_7 = lb[7];
                float a3_4 = lb[4];
                float a3_5 = lb[5];
                float a3_6 = lb[6];
                float a3_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
                float xi1_4 = xin[12];
                float xi1_5 = xin[13];
                float xi1_6 = xin[14];
                float xi1_7 = xin[15];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7), "+w"(xi1_4), "+w"(xi1_5), "+w"(xi1_6), "+w"(xi1_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                a1_4 += xi1_4;
                a1_5 += xi1_5;
                a1_6 += xi1_6;
                a1_7 += xi1_7;
                float xi2_4 = xin[20];
                float xi2_5 = xin[21];
                float xi2_6 = xin[22];
                float xi2_7 = xin[23];
                float xi3_4 = xin[28];
                float xi3_5 = xin[29];
                float xi3_6 = xin[30];
                float xi3_7 = xin[31];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_4), "+w"(xi2_5), "+w"(xi2_6), "+w"(xi2_7), "+w"(xi3_4), "+w"(xi3_5), "+w"(xi3_6), "+w"(xi3_7));
#endif
                a2_4 += xi2_4;
                a2_5 += xi2_5;
                a2_6 += xi2_6;
                a2_7 += xi2_7;
                a3_4 += xi3_4;
                a3_5 += xi3_5;
                a3_6 += xi3_6;
                a3_7 += xi3_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    o[12] = a1_4;
                    o[13] = a1_5;
                    o[14] = a1_6;
                    o[15] = a1_7;
                    o[20] = a2_4;
                    o[21] = a2_5;
                    o[22] = a2_6;
                    o[23] = a2_7;
                    o[28] = a3_4;
                    o[29] = a3_5;
                    o[30] = a3_6;
                    o[31] = a3_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                        om[12] = a1_4;
                        om[13] = a1_5;
                        om[14] = a1_6;
                        om[15] = a1_7;
                        om[20] = a2_4;
                        om[21] = a2_5;
                        om[22] = a2_6;
                        om[23] = a2_7;
                        om[28] = a3_4;
                        om[29] = a3_5;
                        om[30] = a3_6;
                        om[31] = a3_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                    r[12] = a1_4;
                    r[13] = a1_5;
                    r[14] = a1_6;
                    r[15] = a1_7;
                    r[20] = a2_4;
                    r[21] = a2_5;
                    r[22] = a2_6;
                    r[23] = a2_7;
                    r[28] = a3_4;
                    r[29] = a3_5;
                    r[30] = a3_6;
                    r[31] = a3_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 4; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l >= out_cols ? -out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
    for (; f < nf; f++) {
        float act[8];
        const float cv0_0 = cond[(f + 0) * 1 + 0];
        float* restrict h = head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = xk[1];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = xk[2];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = xk[3];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = xk[4];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = xk[5];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = xk[6];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = xk[7];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = xk[1];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = xk[2];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = xk[3];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = xk[4];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = xk[5];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = xk[6];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = xk[7];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
        }
        if (out) {
            const float* restrict xin = tap[14] + f * 8;
            float* restrict o = out + (out_lin + f) * 8;
            int l0 = out_lin + f, p0 = 0, p1 = 0;
            if (out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l0 >= out_cols ? -out_cols : 0);
                int l1 = l0 + 0;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l1 >= out_cols ? -out_cols : 0);
            }
            float r[8];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = act[1];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = act[2];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = act[3];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = act[4];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = act[5];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = act[6];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = act[7];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = act[1];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = act[2];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = act[3];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = act[4];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = act[5];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = act[6];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = act[7];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 1; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? out_cols : (l >= out_cols ? -out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
}
#endif

static NAM_NOINLINE void nam_la0_layer_k15(nam_a2full_layer_t* restrict d, const nam_blk_t* restrict blk)
{
#if NAM_M7_ASM
    const float* restrict w = d->w;
    const float* restrict rb = d->rb;
    const int wp = d->wp, cols = d->cols, dil = d->dil;
    const float* tap[15];
    for (int k = 0; k < 15; k++) {
        int c = wp - (14 - k) * dil;
        if (c < 0) c += cols;
        tap[k] = rb + c * 8;
    }
    const float* restrict cb = w + 960;
    const float* restrict mx = w + 968;
    const float* restrict lw = w + 976;
    const float* restrict lb = w + 1040;
    int f = 0;
#if NAM_M7_ASM
    /* Cortex-M7 asm tile: T=4; conv O=4 J=2; residual O=4 J=2 */
    {
        nam_tile_args_t ta;
        float act[32], r[32];
        int _rt, _rx, _rw, _rk, _rtmp;
        ta.tap = tap; ta.w = w; ta.cb = cb; ta.mx = mx; ta.act = act;
        ta.lw = lw; ta.lb = lb; ta.slope = 0.01f;
        for (; f + 4 <= blk->nf; f += 4) {
            ta.foff = f * 32;
            ta.cond = blk->cond + f * 1;
            ta.head = blk->head + f * 8;
            __asm__ volatile(
                "ldr %[rt], [%[a], #0]\n\t"
                "ldr %[rw], [%[a], #8]\n\t"
                "ldr %[rk], [%[a], #12]\n\t"
                "vldr d0, [%[rk], #0]\n\t"
                "vldr d1, [%[rk], #8]\n\t"
                "vldr d2, [%[rk], #0]\n\t"
                "vldr d3, [%[rk], #8]\n\t"
                "vldr d4, [%[rk], #0]\n\t"
                "vldr d5, [%[rk], #8]\n\t"
                "vldr d6, [%[rk], #0]\n\t"
                "vldr d7, [%[rk], #8]\n\t"
                "mov %[rk], #15\n\t"
                "1:\n\t"
                "ldr %[rx], [%[rt]], #4\n\t"
                "ldr %[rtmp], [%[a], #4]\n\t"
                "add %[rx], %[rx], %[rtmp]\n\t"
                "pld [%[rx], #128]\n\t"
                "vldr d8, [%[rx], #0]\n\t"
                "vldr d9, [%[rx], #32]\n\t"
                "vldr d10, [%[rx], #64]\n\t"
                "vldr d11, [%[rx], #96]\n\t"
                "vldr d12, [%[rw], #0]\n\t"
                "vldr d13, [%[rw], #8]\n\t"
                "vldr d14, [%[rw], #32]\n\t"
                "vldr d15, [%[rw], #40]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #8]\n\t"
                "vldr d9, [%[rx], #40]\n\t"
                "vldr d10, [%[rx], #72]\n\t"
                "vldr d11, [%[rx], #104]\n\t"
                "vldr d12, [%[rw], #64]\n\t"
                "vldr d13, [%[rw], #72]\n\t"
                "vldr d14, [%[rw], #96]\n\t"
                "vldr d15, [%[rw], #104]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #16]\n\t"
                "vldr d9, [%[rx], #48]\n\t"
                "vldr d10, [%[rx], #80]\n\t"
                "vldr d11, [%[rx], #112]\n\t"
                "vldr d12, [%[rw], #128]\n\t"
                "vldr d13, [%[rw], #136]\n\t"
                "vldr d14, [%[rw], #160]\n\t"
                "vldr d15, [%[rw], #168]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #24]\n\t"
                "vldr d9, [%[rx], #56]\n\t"
                "vldr d10, [%[rx], #88]\n\t"
                "vldr d11, [%[rx], #120]\n\t"
                "vldr d12, [%[rw], #192]\n\t"
                "vldr d13, [%[rw], #200]\n\t"
                "vldr d14, [%[rw], #224]\n\t"
                "vldr d15, [%[rw], #232]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "add %[rw], %[rw], #256\n\t"
                "subs %[rk], %[rk], #1\n\t"
                "bne 1b\n\t"
                "ldr %[rx], [%[a], #16]\n\t"
                "ldr %[rw], [%[a], #20]\n\t"
                "vldr d10, [%[rx], #0]\n\t"
                "vldr d11, [%[rx], #8]\n\t"
                "vldr d8, [%[rw], #0]\n\t"
                "vldr d9, [%[rw], #8]\n\t"
                "vfma.f32 s0, s16, s20\n\t"
                "vfma.f32 s4, s16, s21\n\t"
                "vfma.f32 s8, s16, s22\n\t"
                "vfma.f32 s12, s16, s23\n\t"
                "vfma.f32 s1, s17, s20\n\t"
                "vfma.f32 s5, s17, s21\n\t"
                "vfma.f32 s9, s17, s22\n\t"
                "vfma.f32 s13, s17, s23\n\t"
                "vfma.f32 s2, s18, s20\n\t"
                "vfma.f32 s6, s18, s21\n\t"
                "vfma.f32 s10, s18, s22\n\t"
                "vfma.f32 s14, s18, s23\n\t"
                "vfma.f32 s3, s19, s20\n\t"
                "vfma.f32 s7, s19, s21\n\t"
                "vfma.f32 s11, s19, s22\n\t"
                "vfma.f32 s15, s19, s23\n\t"
                "vldr s16, [%[a], #52]\n\t"
                "vmul.f32 s17, s0, s16\n\t"
                "vmul.f32 s18, s1, s16\n\t"
                "vmul.f32 s19, s2, s16\n\t"
                "vmul.f32 s20, s3, s16\n\t"
                "vmul.f32 s21, s4, s16\n\t"
                "vmul.f32 s22, s5, s16\n\t"
                "vmul.f32 s23, s6, s16\n\t"
                "vmul.f32 s24, s7, s16\n\t"
                "vmul.f32 s25, s8, s16\n\t"
                "vmul.f32 s26, s9, s16\n\t"
                "vmul.f32 s27, s10, s16\n\t"
                "vmul.f32 s28, s11, s16\n\t"
                "vmul.f32 s29, s12, s16\n\t"
                "vmul.f32 s30, s13, s16\n\t"
                "vmul.f32 s31, s14, s16\n\t"
                "vmaxnm.f32 s0, s0, s17\n\t"
                "vmaxnm.f32 s1, s1, s18\n\t"
                "vmaxnm.f32 s2, s2, s19\n\t"
                "vmaxnm.f32 s3, s3, s20\n\t"
                "vmaxnm.f32 s4, s4, s21\n\t"
                "vmaxnm.f32 s5, s5, s22\n\t"
                "vmaxnm.f32 s6, s6, s23\n\t"
                "vmaxnm.f32 s7, s7, s24\n\t"
                "vmaxnm.f32 s8, s8, s25\n\t"
                "vmaxnm.f32 s9, s9, s26\n\t"
                "vmaxnm.f32 s10, s10, s27\n\t"
                "vmaxnm.f32 s11, s11, s28\n\t"
                "vmaxnm.f32 s12, s12, s29\n\t"
                "vmaxnm.f32 s13, s13, s30\n\t"
                "vmaxnm.f32 s14, s14, s31\n\t"
                "vmul.f32 s17, s15, s16\n\t"
                "vmaxnm.f32 s15, s15, s17\n\t"
                "ldr %[rx], [%[a], #24]\n\t"
                "vstr d0, [%[rx], #0]\n\t"
                "vstr d1, [%[rx], #8]\n\t"
                "vstr d2, [%[rx], #32]\n\t"
                "vstr d3, [%[rx], #40]\n\t"
                "vstr d4, [%[rx], #64]\n\t"
                "vstr d5, [%[rx], #72]\n\t"
                "vstr d6, [%[rx], #96]\n\t"
                "vstr d7, [%[rx], #104]\n\t"
                "ldr %[rw], [%[a], #28]\n\t"
                "vldr d8, [%[rw], #0]\n\t"
                "vldr d9, [%[rw], #8]\n\t"
                "vldr d10, [%[rw], #32]\n\t"
                "vldr d11, [%[rw], #40]\n\t"
                "vldr d12, [%[rw], #64]\n\t"
                "vldr d13, [%[rw], #72]\n\t"
                "vldr d14, [%[rw], #96]\n\t"
                "vldr d15, [%[rw], #104]\n\t"
                "vadd.f32 s16, s16, s0\n\t"
                "vadd.f32 s17, s17, s1\n\t"
                "vadd.f32 s18, s18, s2\n\t"
                "vadd.f32 s19, s19, s3\n\t"
                "vadd.f32 s20, s20, s4\n\t"
                "vadd.f32 s21, s21, s5\n\t"
                "vadd.f32 s22, s22, s6\n\t"
                "vadd.f32 s23, s23, s7\n\t"
                "vadd.f32 s24, s24, s8\n\t"
                "vadd.f32 s25, s25, s9\n\t"
                "vadd.f32 s26, s26, s10\n\t"
                "vadd.f32 s27, s27, s11\n\t"
                "vadd.f32 s28, s28, s12\n\t"
                "vadd.f32 s29, s29, s13\n\t"
                "vadd.f32 s30, s30, s14\n\t"
                "vadd.f32 s31, s31, s15\n\t"
                "vstr d8, [%[rw], #0]\n\t"
                "vstr d9, [%[rw], #8]\n\t"
                "vstr d10, [%[rw], #32]\n\t"
                "vstr d11, [%[rw], #40]\n\t"
                "vstr d12, [%[rw], #64]\n\t"
                "vstr d13, [%[rw], #72]\n\t"
                "vstr d14, [%[rw], #96]\n\t"
                "vstr d15, [%[rw], #104]\n\t"
                "ldr %[rt], [%[a], #0]\n\t"
                "ldr %[rw], [%[a], #8]\n\t"
                "ldr %[rk], [%[a], #12]\n\t"
                "vldr d0, [%[rk], #16]\n\t"
                "vldr d1, [%[rk], #24]\n\t"
                "vldr d2, [%[rk], #16]\n\t"
                "vldr d3, [%[rk], #24]\n\t"
                "vldr d4, [%[rk], #16]\n\t"
                "vldr d5, [%[rk], #24]\n\t"
                "vldr d6, [%[rk], #16]\n\t"
                "vldr d7, [%[rk], #24]\n\t"
                "mov %[rk], #15\n\t"
                "1:\n\t"
                "ldr %[rx], [%[rt]], #4\n\t"
                "ldr %[rtmp], [%[a], #4]\n\t"
                "add %[rx], %[rx], %[rtmp]\n\t"
                "pld [%[rx], #128]\n\t"
                "vldr d8, [%[rx], #0]\n\t"
                "vldr d9, [%[rx], #32]\n\t"
                "vldr d10, [%[rx], #64]\n\t"
                "vldr d11, [%[rx], #96]\n\t"
                "vldr d12, [%[rw], #16]\n\t"
                "vldr d13, [%[rw], #24]\n\t"
                "vldr d14, [%[rw], #48]\n\t"
                "vldr d15, [%[rw], #56]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #8]\n\t"
                "vldr d9, [%[rx], #40]\n\t"
                "vldr d10, [%[rx], #72]\n\t"
                "vldr d11, [%[rx], #104]\n\t"
                "vldr d12, [%[rw], #80]\n\t"
                "vldr d13, [%[rw], #88]\n\t"
                "vldr d14, [%[rw], #112]\n\t"
                "vldr d15, [%[rw], #120]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #16]\n\t"
                "vldr d9, [%[rx], #48]\n\t"
                "vldr d10, [%[rx], #80]\n\t"
                "vldr d11, [%[rx], #112]\n\t"
                "vldr d12, [%[rw], #144]\n\t"
                "vldr d13, [%[rw], #152]\n\t"
                "vldr d14, [%[rw], #176]\n\t"
                "vldr d15, [%[rw], #184]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "vldr d8, [%[rx], #24]\n\t"
                "vldr d9, [%[rx], #56]\n\t"
                "vldr d10, [%[rx], #88]\n\t"
                "vldr d11, [%[rx], #120]\n\t"
                "vldr d12, [%[rw], #208]\n\t"
                "vldr d13, [%[rw], #216]\n\t"
                "vldr d14, [%[rw], #240]\n\t"
                "vldr d15, [%[rw], #248]\n\t"
                "vfma.f32 s0, s24, s16\n\t"
                "vfma.f32 s4, s24, s18\n\t"
                "vfma.f32 s8, s24, s20\n\t"
                "vfma.f32 s12, s24, s22\n\t"
                "vfma.f32 s1, s25, s16\n\t"
                "vfma.f32 s5, s25, s18\n\t"
                "vfma.f32 s9, s25, s20\n\t"
                "vfma.f32 s13, s25, s22\n\t"
                "vfma.f32 s2, s26, s16\n\t"
                "vfma.f32 s6, s26, s18\n\t"
                "vfma.f32 s10, s26, s20\n\t"
                "vfma.f32 s14, s26, s22\n\t"
                "vfma.f32 s3, s27, s16\n\t"
                "vfma.f32 s7, s27, s18\n\t"
                "vfma.f32 s11, s27, s20\n\t"
                "vfma.f32 s15, s27, s22\n\t"
                "vfma.f32 s0, s28, s17\n\t"
                "vfma.f32 s4, s28, s19\n\t"
                "vfma.f32 s8, s28, s21\n\t"
                "vfma.f32 s12, s28, s23\n\t"
                "vfma.f32 s1, s29, s17\n\t"
                "vfma.f32 s5, s29, s19\n\t"
                "vfma.f32 s9, s29, s21\n\t"
                "vfma.f32 s13, s29, s23\n\t"
                "vfma.f32 s2, s30, s17\n\t"
                "vfma.f32 s6, s30, s19\n\t"
                "vfma.f32 s10, s30, s21\n\t"
                "vfma.f32 s14, s30, s23\n\t"
                "vfma.f32 s3, s31, s17\n\t"
                "vfma.f32 s7, s31, s19\n\t"
                "vfma.f32 s11, s31, s21\n\t"
                "vfma.f32 s15, s31, s23\n\t"
                "add %[rw], %[rw], #256\n\t"
                "subs %[rk], %[rk], #1\n\t"
                "bne 1b\n\t"
                "ldr %[rx], [%[a], #16]\n\t"
                "ldr %[rw], [%[a], #20]\n\t"
                "vldr d10, [%[rx], #0]\n\t"
                "vldr d11, [%[rx], #8]\n\t"
                "vldr d8, [%[rw], #16]\n\t"
                "vldr d9, [%[rw], #24]\n\t"
                "vfma.f32 s0, s16, s20\n\t"
                "vfma.f32 s4, s16, s21\n\t"
                "vfma.f32 s8, s16, s22\n\t"
                "vfma.f32 s12, s16, s23\n\t"
                "vfma.f32 s1, s17, s20\n\t"
                "vfma.f32 s5, s17, s21\n\t"
                "vfma.f32 s9, s17, s22\n\t"
                "vfma.f32 s13, s17, s23\n\t"
                "vfma.f32 s2, s18, s20\n\t"
                "vfma.f32 s6, s18, s21\n\t"
                "vfma.f32 s10, s18, s22\n\t"
                "vfma.f32 s14, s18, s23\n\t"
                "vfma.f32 s3, s19, s20\n\t"
                "vfma.f32 s7, s19, s21\n\t"
                "vfma.f32 s11, s19, s22\n\t"
                "vfma.f32 s15, s19, s23\n\t"
                "vldr s16, [%[a], #52]\n\t"
                "vmul.f32 s17, s0, s16\n\t"
                "vmul.f32 s18, s1, s16\n\t"
                "vmul.f32 s19, s2, s16\n\t"
                "vmul.f32 s20, s3, s16\n\t"
                "vmul.f32 s21, s4, s16\n\t"
                "vmul.f32 s22, s5, s16\n\t"
                "vmul.f32 s23, s6, s16\n\t"
                "vmul.f32 s24, s7, s16\n\t"
                "vmul.f32 s25, s8, s16\n\t"
                "vmul.f32 s26, s9, s16\n\t"
                "vmul.f32 s27, s10, s16\n\t"
                "vmul.f32 s28, s11, s16\n\t"
                "vmul.f32 s29, s12, s16\n\t"
                "vmul.f32 s30, s13, s16\n\t"
                "vmul.f32 s31, s14, s16\n\t"
                "vmaxnm.f32 s0, s0, s17\n\t"
                "vmaxnm.f32 s1, s1, s18\n\t"
                "vmaxnm.f32 s2, s2, s19\n\t"
                "vmaxnm.f32 s3, s3, s20\n\t"
                "vmaxnm.f32 s4, s4, s21\n\t"
                "vmaxnm.f32 s5, s5, s22\n\t"
                "vmaxnm.f32 s6, s6, s23\n\t"
                "vmaxnm.f32 s7, s7, s24\n\t"
                "vmaxnm.f32 s8, s8, s25\n\t"
                "vmaxnm.f32 s9, s9, s26\n\t"
                "vmaxnm.f32 s10, s10, s27\n\t"
                "vmaxnm.f32 s11, s11, s28\n\t"
                "vmaxnm.f32 s12, s12, s29\n\t"
                "vmaxnm.f32 s13, s13, s30\n\t"
                "vmaxnm.f32 s14, s14, s31\n\t"
                "vmul.f32 s17, s15, s16\n\t"
                "vmaxnm.f32 s15, s15, s17\n\t"
                "ldr %[rx], [%[a], #24]\n\t"
                "vstr d0, [%[rx], #16]\n\t"
                "vstr d1, [%[rx], #24]\n\t"
                "vstr d2, [%[rx], #48]\n\t"
                "vstr d3, [%[rx], #56]\n\t"
                "vstr d4, [%[rx], #80]\n\t"
                "vstr d5, [%[rx], #88]\n\t"
                "vstr d6, [%[rx], #112]\n\t"
                "vstr d7, [%[rx], #120]\n\t"
                "ldr %[rw], [%[a], #28]\n\t"
                "vldr d8, [%[rw], #16]\n\t"
                "vldr d9, [%[rw], #24]\n\t"
                "vldr d10, [%[rw], #48]\n\t"
                "vldr d11, [%[rw], #56]\n\t"
                "vldr d12, [%[rw], #80]\n\t"
                "vldr d13, [%[rw], #88]\n\t"
                "vldr d14, [%[rw], #112]\n\t"
                "vldr d15, [%[rw], #120]\n\t"
                "vadd.f32 s16, s16, s0\n\t"
                "vadd.f32 s17, s17, s1\n\t"
                "vadd.f32 s18, s18, s2\n\t"
                "vadd.f32 s19, s19, s3\n\t"
                "vadd.f32 s20, s20, s4\n\t"
                "vadd.f32 s21, s21, s5\n\t"
                "vadd.f32 s22, s22, s6\n\t"
                "vadd.f32 s23, s23, s7\n\t"
                "vadd.f32 s24, s24, s8\n\t"
                "vadd.f32 s25, s25, s9\n\t"
                "vadd.f32 s26, s26, s10\n\t"
                "vadd.f32 s27, s27, s11\n\t"
                "vadd.f32 s28, s28, s12\n\t"
                "vadd.f32 s29, s29, s13\n\t"
                "vadd.f32 s30, s30, s14\n\t"
                "vadd.f32 s31, s31, s15\n\t"
                "vstr d8, [%[rw], #16]\n\t"
                "vstr d9, [%[rw], #24]\n\t"
                "vstr d10, [%[rw], #48]\n\t"
                "vstr d11, [%[rw], #56]\n\t"
                "vstr d12, [%[rw], #80]\n\t"
                "vstr d13, [%[rw], #88]\n\t"
                "vstr d14, [%[rw], #112]\n\t"
                "vstr d15, [%[rw], #120]\n\t"
                : [rt] "=&r"(_rt), [rx] "=&r"(_rx), [rw] "=&r"(_rw), [rk] "=&r"(_rk), [rtmp] "=&r"(_rtmp)
                : [a] "r"(&ta)
                : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "cc", "memory");
            if (d->out) {
                int l0 = d[1].wp + f, p0 = 0, p1 = 0;
                if (d->out_cols) {
                    p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l0 >= d->out_cols ? -d->out_cols : 0);
                    int l1 = l0 + 3;
                    p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l1 >= d->out_cols ? -d->out_cols : 0);
                }
                ta.xin = tap[14] + f * 8;
                if (p0 == p1) {
                    ta.o = d->out + l0 * 8;
                    ta.om = ta.o + p0 * 8;
                } else {
                    ta.o = ta.om = r;
                }
                __asm__ volatile(
                    "ldr %[rx], [%[a], #24]\n\t"
                    "ldr %[rw], [%[a], #32]\n\t"
                    "ldr %[rt], [%[a], #36]\n\t"
                    "ldr %[rk], [%[a], #40]\n\t"
                    "vldr d0, [%[rt], #0]\n\t"
                    "vldr d1, [%[rt], #8]\n\t"
                    "vldr d2, [%[rt], #0]\n\t"
                    "vldr d3, [%[rt], #8]\n\t"
                    "vldr d4, [%[rt], #0]\n\t"
                    "vldr d5, [%[rt], #8]\n\t"
                    "vldr d6, [%[rt], #0]\n\t"
                    "vldr d7, [%[rt], #8]\n\t"
                    "vldr d8, [%[rx], #0]\n\t"
                    "vldr d9, [%[rx], #32]\n\t"
                    "vldr d10, [%[rx], #64]\n\t"
                    "vldr d11, [%[rx], #96]\n\t"
                    "vldr d12, [%[rw], #0]\n\t"
                    "vldr d13, [%[rw], #8]\n\t"
                    "vldr d14, [%[rw], #32]\n\t"
                    "vldr d15, [%[rw], #40]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #8]\n\t"
                    "vldr d9, [%[rx], #40]\n\t"
                    "vldr d10, [%[rx], #72]\n\t"
                    "vldr d11, [%[rx], #104]\n\t"
                    "vldr d12, [%[rw], #64]\n\t"
                    "vldr d13, [%[rw], #72]\n\t"
                    "vldr d14, [%[rw], #96]\n\t"
                    "vldr d15, [%[rw], #104]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #16]\n\t"
                    "vldr d9, [%[rx], #48]\n\t"
                    "vldr d10, [%[rx], #80]\n\t"
                    "vldr d11, [%[rx], #112]\n\t"
                    "vldr d12, [%[rw], #128]\n\t"
                    "vldr d13, [%[rw], #136]\n\t"
                    "vldr d14, [%[rw], #160]\n\t"
                    "vldr d15, [%[rw], #168]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #24]\n\t"
                    "vldr d9, [%[rx], #56]\n\t"
                    "vldr d10, [%[rx], #88]\n\t"
                    "vldr d11, [%[rx], #120]\n\t"
                    "vldr d12, [%[rw], #192]\n\t"
                    "vldr d13, [%[rw], #200]\n\t"
                    "vldr d14, [%[rw], #224]\n\t"
                    "vldr d15, [%[rw], #232]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rk], #0]\n\t"
                    "vldr d9, [%[rk], #8]\n\t"
                    "vldr d10, [%[rk], #32]\n\t"
                    "vldr d11, [%[rk], #40]\n\t"
                    "vldr d12, [%[rk], #64]\n\t"
                    "vldr d13, [%[rk], #72]\n\t"
                    "vldr d14, [%[rk], #96]\n\t"
                    "vldr d15, [%[rk], #104]\n\t"
                    "vadd.f32 s0, s0, s16\n\t"
                    "vadd.f32 s1, s1, s17\n\t"
                    "vadd.f32 s2, s2, s18\n\t"
                    "vadd.f32 s3, s3, s19\n\t"
                    "vadd.f32 s4, s4, s20\n\t"
                    "vadd.f32 s5, s5, s21\n\t"
                    "vadd.f32 s6, s6, s22\n\t"
                    "vadd.f32 s7, s7, s23\n\t"
                    "vadd.f32 s8, s8, s24\n\t"
                    "vadd.f32 s9, s9, s25\n\t"
                    "vadd.f32 s10, s10, s26\n\t"
                    "vadd.f32 s11, s11, s27\n\t"
                    "vadd.f32 s12, s12, s28\n\t"
                    "vadd.f32 s13, s13, s29\n\t"
                    "vadd.f32 s14, s14, s30\n\t"
                    "vadd.f32 s15, s15, s31\n\t"
                    "ldr %[rtmp], [%[a], #44]\n\t"
                    "vstr d0, [%[rtmp], #0]\n\t"
                    "vstr d1, [%[rtmp], #8]\n\t"
                    "vstr d2, [%[rtmp], #32]\n\t"
                    "vstr d3, [%[rtmp], #40]\n\t"
                    "vstr d4, [%[rtmp], #64]\n\t"
                    "vstr d5, [%[rtmp], #72]\n\t"
                    "vstr d6, [%[rtmp], #96]\n\t"
                    "vstr d7, [%[rtmp], #104]\n\t"
                    "ldr %[rt], [%[a], #48]\n\t"
                    "cmp %[rt], %[rtmp]\n\t"
                    "beq 2f\n\t"
                    "vstr d0, [%[rt], #0]\n\t"
                    "vstr d1, [%[rt], #8]\n\t"
                    "vstr d2, [%[rt], #32]\n\t"
                    "vstr d3, [%[rt], #40]\n\t"
                    "vstr d4, [%[rt], #64]\n\t"
                    "vstr d5, [%[rt], #72]\n\t"
                    "vstr d6, [%[rt], #96]\n\t"
                    "vstr d7, [%[rt], #104]\n\t"
                    "2:\n\t"
                    "ldr %[rt], [%[a], #36]\n\t"
                    "vldr d0, [%[rt], #16]\n\t"
                    "vldr d1, [%[rt], #24]\n\t"
                    "vldr d2, [%[rt], #16]\n\t"
                    "vldr d3, [%[rt], #24]\n\t"
                    "vldr d4, [%[rt], #16]\n\t"
                    "vldr d5, [%[rt], #24]\n\t"
                    "vldr d6, [%[rt], #16]\n\t"
                    "vldr d7, [%[rt], #24]\n\t"
                    "vldr d8, [%[rx], #0]\n\t"
                    "vldr d9, [%[rx], #32]\n\t"
                    "vldr d10, [%[rx], #64]\n\t"
                    "vldr d11, [%[rx], #96]\n\t"
                    "vldr d12, [%[rw], #16]\n\t"
                    "vldr d13, [%[rw], #24]\n\t"
                    "vldr d14, [%[rw], #48]\n\t"
                    "vldr d15, [%[rw], #56]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #8]\n\t"
                    "vldr d9, [%[rx], #40]\n\t"
                    "vldr d10, [%[rx], #72]\n\t"
                    "vldr d11, [%[rx], #104]\n\t"
                    "vldr d12, [%[rw], #80]\n\t"
                    "vldr d13, [%[rw], #88]\n\t"
                    "vldr d14, [%[rw], #112]\n\t"
                    "vldr d15, [%[rw], #120]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #16]\n\t"
                    "vldr d9, [%[rx], #48]\n\t"
                    "vldr d10, [%[rx], #80]\n\t"
                    "vldr d11, [%[rx], #112]\n\t"
                    "vldr d12, [%[rw], #144]\n\t"
                    "vldr d13, [%[rw], #152]\n\t"
                    "vldr d14, [%[rw], #176]\n\t"
                    "vldr d15, [%[rw], #184]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rx], #24]\n\t"
                    "vldr d9, [%[rx], #56]\n\t"
                    "vldr d10, [%[rx], #88]\n\t"
                    "vldr d11, [%[rx], #120]\n\t"
                    "vldr d12, [%[rw], #208]\n\t"
                    "vldr d13, [%[rw], #216]\n\t"
                    "vldr d14, [%[rw], #240]\n\t"
                    "vldr d15, [%[rw], #248]\n\t"
                    "vfma.f32 s0, s24, s16\n\t"
                    "vfma.f32 s4, s24, s18\n\t"
                    "vfma.f32 s8, s24, s20\n\t"
                    "vfma.f32 s12, s24, s22\n\t"
                    "vfma.f32 s1, s25, s16\n\t"
                    "vfma.f32 s5, s25, s18\n\t"
                    "vfma.f32 s9, s25, s20\n\t"
                    "vfma.f32 s13, s25, s22\n\t"
                    "vfma.f32 s2, s26, s16\n\t"
                    "vfma.f32 s6, s26, s18\n\t"
                    "vfma.f32 s10, s26, s20\n\t"
                    "vfma.f32 s14, s26, s22\n\t"
                    "vfma.f32 s3, s27, s16\n\t"
                    "vfma.f32 s7, s27, s18\n\t"
                    "vfma.f32 s11, s27, s20\n\t"
                    "vfma.f32 s15, s27, s22\n\t"
                    "vfma.f32 s0, s28, s17\n\t"
                    "vfma.f32 s4, s28, s19\n\t"
                    "vfma.f32 s8, s28, s21\n\t"
                    "vfma.f32 s12, s28, s23\n\t"
                    "vfma.f32 s1, s29, s17\n\t"
                    "vfma.f32 s5, s29, s19\n\t"
                    "vfma.f32 s9, s29, s21\n\t"
                    "vfma.f32 s13, s29, s23\n\t"
                    "vfma.f32 s2, s30, s17\n\t"
                    "vfma.f32 s6, s30, s19\n\t"
                    "vfma.f32 s10, s30, s21\n\t"
                    "vfma.f32 s14, s30, s23\n\t"
                    "vfma.f32 s3, s31, s17\n\t"
                    "vfma.f32 s7, s31, s19\n\t"
                    "vfma.f32 s11, s31, s21\n\t"
                    "vfma.f32 s15, s31, s23\n\t"
                    "vldr d8, [%[rk], #16]\n\t"
                    "vldr d9, [%[rk], #24]\n\t"
                    "vldr d10, [%[rk], #48]\n\t"
                    "vldr d11, [%[rk], #56]\n\t"
                    "vldr d12, [%[rk], #80]\n\t"
                    "vldr d13, [%[rk], #88]\n\t"
                    "vldr d14, [%[rk], #112]\n\t"
                    "vldr d15, [%[rk], #120]\n\t"
                    "vadd.f32 s0, s0, s16\n\t"
                    "vadd.f32 s1, s1, s17\n\t"
                    "vadd.f32 s2, s2, s18\n\t"
                    "vadd.f32 s3, s3, s19\n\t"
                    "vadd.f32 s4, s4, s20\n\t"
                    "vadd.f32 s5, s5, s21\n\t"
                    "vadd.f32 s6, s6, s22\n\t"
                    "vadd.f32 s7, s7, s23\n\t"
                    "vadd.f32 s8, s8, s24\n\t"
                    "vadd.f32 s9, s9, s25\n\t"
                    "vadd.f32 s10, s10, s26\n\t"
                    "vadd.f32 s11, s11, s27\n\t"
                    "vadd.f32 s12, s12, s28\n\t"
                    "vadd.f32 s13, s13, s29\n\t"
                    "vadd.f32 s14, s14, s30\n\t"
                    "vadd.f32 s15, s15, s31\n\t"
                    "ldr %[rtmp], [%[a], #44]\n\t"
                    "vstr d0, [%[rtmp], #16]\n\t"
                    "vstr d1, [%[rtmp], #24]\n\t"
                    "vstr d2, [%[rtmp], #48]\n\t"
                    "vstr d3, [%[rtmp], #56]\n\t"
                    "vstr d4, [%[rtmp], #80]\n\t"
                    "vstr d5, [%[rtmp], #88]\n\t"
                    "vstr d6, [%[rtmp], #112]\n\t"
                    "vstr d7, [%[rtmp], #120]\n\t"
                    "ldr %[rt], [%[a], #48]\n\t"
                    "cmp %[rt], %[rtmp]\n\t"
                    "beq 2f\n\t"
                    "vstr d0, [%[rt], #16]\n\t"
                    "vstr d1, [%[rt], #24]\n\t"
                    "vstr d2, [%[rt], #48]\n\t"
                    "vstr d3, [%[rt], #56]\n\t"
                    "vstr d4, [%[rt], #80]\n\t"
                    "vstr d5, [%[rt], #88]\n\t"
                    "vstr d6, [%[rt], #112]\n\t"
                    "vstr d7, [%[rt], #120]\n\t"
                    "2:\n\t"
                    "ldr %[rt], [%[a], #36]\n\t"
                    : [rt] "=&r"(_rt), [rx] "=&r"(_rx), [rw] "=&r"(_rw), [rk] "=&r"(_rk), [rtmp] "=&r"(_rtmp)
                    : [a] "r"(&ta)
                    : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "cc", "memory");
                if (p0 != p1) {
                    for (int t = 0; t < 4; t++) {
                        int l = l0 + t;
                        int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l >= d->out_cols ? -d->out_cols : 0);
                        for (int i = 0; i < 8; i++) {
                            d->out[l * 8 + i] = r[t * 8 + i];
                            if (p) d->out[(l + p) * 8 + i] = r[t * 8 + i];
                        }
                    }
                }
            }
        }
        (void)_rt; (void)_rx; (void)_rw; (void)_rk; (void)_rtmp;
    }
#endif
    for (; f + 4 <= blk->nf; f += 4) {
        float act[32];
        const float cv0_0 = blk->cond[(f + 0) * 1 + 0];
        const float cv1_0 = blk->cond[(f + 1) * 1 + 0];
        const float cv2_0 = blk->cond[(f + 2) * 1 + 0];
        const float cv3_0 = blk->cond[(f + 3) * 1 + 0];
        float* restrict h = blk->head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            float a1_0 = cb[0];
            float a1_1 = cb[1];
            float a1_2 = cb[2];
            float a1_3 = cb[3];
            float a2_0 = cb[0];
            float a2_1 = cb[1];
            float a2_2 = cb[2];
            float a2_3 = cb[3];
            float a3_0 = cb[0];
            float a3_1 = cb[1];
            float a3_2 = cb[2];
            float a3_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a1_0 = NAM_FMA(m0_0, cv1_0, a1_0);
            a2_0 = NAM_FMA(m0_0, cv2_0, a2_0);
            a3_0 = NAM_FMA(m0_0, cv3_0, a3_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a1_1 = NAM_FMA(m0_1, cv1_0, a1_1);
            a2_1 = NAM_FMA(m0_1, cv2_0, a2_1);
            a3_1 = NAM_FMA(m0_1, cv3_0, a3_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a1_2 = NAM_FMA(m0_2, cv1_0, a1_2);
            a2_2 = NAM_FMA(m0_2, cv2_0, a2_2);
            a3_2 = NAM_FMA(m0_2, cv3_0, a3_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            a1_3 = NAM_FMA(m0_3, cv1_0, a1_3);
            a2_3 = NAM_FMA(m0_3, cv2_0, a2_3);
            a3_3 = NAM_FMA(m0_3, cv3_0, a3_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            const float s_a1_0 = a1_0 * 0.01f;
            const float s_a1_1 = a1_1 * 0.01f;
            const float s_a1_2 = a1_2 * 0.01f;
            const float s_a1_3 = a1_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            a1_0 = fmaxf(a1_0, s_a1_0);
            a1_1 = fmaxf(a1_1, s_a1_1);
            a1_2 = fmaxf(a1_2, s_a1_2);
            a1_3 = fmaxf(a1_3, s_a1_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            act[8] = a1_0;
            act[9] = a1_1;
            act[10] = a1_2;
            act[11] = a1_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
            float h1_0 = h[8];
            float h1_1 = h[9];
            float h1_2 = h[10];
            float h1_3 = h[11];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3), "+w"(h1_0), "+w"(h1_1), "+w"(h1_2), "+w"(h1_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h1_0 += a1_0;
            h1_1 += a1_1;
            h1_2 += a1_2;
            h1_3 += a1_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
            h[8] = h1_0;
            h[9] = h1_1;
            h[10] = h1_2;
            h[11] = h1_3;
            const float s_a2_0 = a2_0 * 0.01f;
            const float s_a2_1 = a2_1 * 0.01f;
            const float s_a2_2 = a2_2 * 0.01f;
            const float s_a2_3 = a2_3 * 0.01f;
            const float s_a3_0 = a3_0 * 0.01f;
            const float s_a3_1 = a3_1 * 0.01f;
            const float s_a3_2 = a3_2 * 0.01f;
            const float s_a3_3 = a3_3 * 0.01f;
            a2_0 = fmaxf(a2_0, s_a2_0);
            a2_1 = fmaxf(a2_1, s_a2_1);
            a2_2 = fmaxf(a2_2, s_a2_2);
            a2_3 = fmaxf(a2_3, s_a2_3);
            a3_0 = fmaxf(a3_0, s_a3_0);
            a3_1 = fmaxf(a3_1, s_a3_1);
            a3_2 = fmaxf(a3_2, s_a3_2);
            a3_3 = fmaxf(a3_3, s_a3_3);
            act[16] = a2_0;
            act[17] = a2_1;
            act[18] = a2_2;
            act[19] = a2_3;
            act[24] = a3_0;
            act[25] = a3_1;
            act[26] = a3_2;
            act[27] = a3_3;
            float h2_0 = h[16];
            float h2_1 = h[17];
            float h2_2 = h[18];
            float h2_3 = h[19];
            float h3_0 = h[24];
            float h3_1 = h[25];
            float h3_2 = h[26];
            float h3_3 = h[27];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_0), "+w"(h2_1), "+w"(h2_2), "+w"(h2_3), "+w"(h3_0), "+w"(h3_1), "+w"(h3_2), "+w"(h3_3));
#endif
            h2_0 += a2_0;
            h2_1 += a2_1;
            h2_2 += a2_2;
            h2_3 += a2_3;
            h3_0 += a3_0;
            h3_1 += a3_1;
            h3_2 += a3_2;
            h3_3 += a3_3;
            h[16] = h2_0;
            h[17] = h2_1;
            h[18] = h2_2;
            h[19] = h2_3;
            h[24] = h3_0;
            h[25] = h3_1;
            h[26] = h3_2;
            h[27] = h3_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            float a1_4 = cb[4];
            float a1_5 = cb[5];
            float a1_6 = cb[6];
            float a1_7 = cb[7];
            float a2_4 = cb[4];
            float a2_5 = cb[5];
            float a2_6 = cb[6];
            float a2_7 = cb[7];
            float a3_4 = cb[4];
            float a3_5 = cb[5];
            float a3_6 = cb[6];
            float a3_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float x1_0 = xk[8];
                    float x2_0 = xk[16];
                    float x3_0 = xk[24];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = xk[1];
                    float x1_1 = xk[9];
                    float x2_1 = xk[17];
                    float x3_1 = xk[25];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = xk[2];
                    float x1_2 = xk[10];
                    float x2_2 = xk[18];
                    float x3_2 = xk[26];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = xk[3];
                    float x1_3 = xk[11];
                    float x2_3 = xk[19];
                    float x3_3 = xk[27];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = xk[4];
                    float x1_4 = xk[12];
                    float x2_4 = xk[20];
                    float x3_4 = xk[28];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = xk[5];
                    float x1_5 = xk[13];
                    float x2_5 = xk[21];
                    float x3_5 = xk[29];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = xk[6];
                    float x1_6 = xk[14];
                    float x2_6 = xk[22];
                    float x3_6 = xk[30];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = xk[7];
                    float x1_7 = xk[15];
                    float x2_7 = xk[23];
                    float x3_7 = xk[31];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a1_4 = NAM_FMA(m0_4, cv1_0, a1_4);
            a2_4 = NAM_FMA(m0_4, cv2_0, a2_4);
            a3_4 = NAM_FMA(m0_4, cv3_0, a3_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a1_5 = NAM_FMA(m0_5, cv1_0, a1_5);
            a2_5 = NAM_FMA(m0_5, cv2_0, a2_5);
            a3_5 = NAM_FMA(m0_5, cv3_0, a3_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a1_6 = NAM_FMA(m0_6, cv1_0, a1_6);
            a2_6 = NAM_FMA(m0_6, cv2_0, a2_6);
            a3_6 = NAM_FMA(m0_6, cv3_0, a3_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            a1_7 = NAM_FMA(m0_7, cv1_0, a1_7);
            a2_7 = NAM_FMA(m0_7, cv2_0, a2_7);
            a3_7 = NAM_FMA(m0_7, cv3_0, a3_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            const float s_a1_4 = a1_4 * 0.01f;
            const float s_a1_5 = a1_5 * 0.01f;
            const float s_a1_6 = a1_6 * 0.01f;
            const float s_a1_7 = a1_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            a1_4 = fmaxf(a1_4, s_a1_4);
            a1_5 = fmaxf(a1_5, s_a1_5);
            a1_6 = fmaxf(a1_6, s_a1_6);
            a1_7 = fmaxf(a1_7, s_a1_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            act[12] = a1_4;
            act[13] = a1_5;
            act[14] = a1_6;
            act[15] = a1_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
            float h1_4 = h[12];
            float h1_5 = h[13];
            float h1_6 = h[14];
            float h1_7 = h[15];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7), "+w"(h1_4), "+w"(h1_5), "+w"(h1_6), "+w"(h1_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h1_4 += a1_4;
            h1_5 += a1_5;
            h1_6 += a1_6;
            h1_7 += a1_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
            h[12] = h1_4;
            h[13] = h1_5;
            h[14] = h1_6;
            h[15] = h1_7;
            const float s_a2_4 = a2_4 * 0.01f;
            const float s_a2_5 = a2_5 * 0.01f;
            const float s_a2_6 = a2_6 * 0.01f;
            const float s_a2_7 = a2_7 * 0.01f;
            const float s_a3_4 = a3_4 * 0.01f;
            const float s_a3_5 = a3_5 * 0.01f;
            const float s_a3_6 = a3_6 * 0.01f;
            const float s_a3_7 = a3_7 * 0.01f;
            a2_4 = fmaxf(a2_4, s_a2_4);
            a2_5 = fmaxf(a2_5, s_a2_5);
            a2_6 = fmaxf(a2_6, s_a2_6);
            a2_7 = fmaxf(a2_7, s_a2_7);
            a3_4 = fmaxf(a3_4, s_a3_4);
            a3_5 = fmaxf(a3_5, s_a3_5);
            a3_6 = fmaxf(a3_6, s_a3_6);
            a3_7 = fmaxf(a3_7, s_a3_7);
            act[20] = a2_4;
            act[21] = a2_5;
            act[22] = a2_6;
            act[23] = a2_7;
            act[28] = a3_4;
            act[29] = a3_5;
            act[30] = a3_6;
            act[31] = a3_7;
            float h2_4 = h[20];
            float h2_5 = h[21];
            float h2_6 = h[22];
            float h2_7 = h[23];
            float h3_4 = h[28];
            float h3_5 = h[29];
            float h3_6 = h[30];
            float h3_7 = h[31];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h2_4), "+w"(h2_5), "+w"(h2_6), "+w"(h2_7), "+w"(h3_4), "+w"(h3_5), "+w"(h3_6), "+w"(h3_7));
#endif
            h2_4 += a2_4;
            h2_5 += a2_5;
            h2_6 += a2_6;
            h2_7 += a2_7;
            h3_4 += a3_4;
            h3_5 += a3_5;
            h3_6 += a3_6;
            h3_7 += a3_7;
            h[20] = h2_4;
            h[21] = h2_5;
            h[22] = h2_6;
            h[23] = h2_7;
            h[28] = h3_4;
            h[29] = h3_5;
            h[30] = h3_6;
            h[31] = h3_7;
        }
        if (d->out) {
            const float* restrict xin = tap[14] + f * 8;
            float* restrict o = d->out + (d[1].wp + f) * 8;
            int l0 = d[1].wp + f, p0 = 0, p1 = 0;
            if (d->out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l0 >= d->out_cols ? -d->out_cols : 0);
                int l1 = l0 + 3;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l1 >= d->out_cols ? -d->out_cols : 0);
            }
            float r[32];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                float a1_0 = lb[0];
                float a1_1 = lb[1];
                float a1_2 = lb[2];
                float a1_3 = lb[3];
                float a2_0 = lb[0];
                float a2_1 = lb[1];
                float a2_2 = lb[2];
                float a2_3 = lb[3];
                float a3_0 = lb[0];
                float a3_1 = lb[1];
                float a3_2 = lb[2];
                float a3_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a1_1 = NAM_FMA(w0_1, x1_0, a1_1);
                    a2_1 = NAM_FMA(w0_1, x2_0, a2_1);
                    a3_1 = NAM_FMA(w0_1, x3_0, a3_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a1_2 = NAM_FMA(w0_2, x1_0, a1_2);
                    a2_2 = NAM_FMA(w0_2, x2_0, a2_2);
                    a3_2 = NAM_FMA(w0_2, x3_0, a3_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                    a1_3 = NAM_FMA(w0_3, x1_0, a1_3);
                    a2_3 = NAM_FMA(w0_3, x2_0, a2_3);
                    a3_3 = NAM_FMA(w0_3, x3_0, a3_3);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a1_1 = NAM_FMA(w1_1, x1_1, a1_1);
                    a2_1 = NAM_FMA(w1_1, x2_1, a2_1);
                    a3_1 = NAM_FMA(w1_1, x3_1, a3_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a1_2 = NAM_FMA(w1_2, x1_1, a1_2);
                    a2_2 = NAM_FMA(w1_2, x2_1, a2_2);
                    a3_2 = NAM_FMA(w1_2, x3_1, a3_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                    a1_3 = NAM_FMA(w1_3, x1_1, a1_3);
                    a2_3 = NAM_FMA(w1_3, x2_1, a2_3);
                    a3_3 = NAM_FMA(w1_3, x3_1, a3_3);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a1_1 = NAM_FMA(w2_1, x1_2, a1_1);
                    a2_1 = NAM_FMA(w2_1, x2_2, a2_1);
                    a3_1 = NAM_FMA(w2_1, x3_2, a3_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a1_2 = NAM_FMA(w2_2, x1_2, a1_2);
                    a2_2 = NAM_FMA(w2_2, x2_2, a2_2);
                    a3_2 = NAM_FMA(w2_2, x3_2, a3_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                    a1_3 = NAM_FMA(w2_3, x1_2, a1_3);
                    a2_3 = NAM_FMA(w2_3, x2_2, a2_3);
                    a3_3 = NAM_FMA(w2_3, x3_2, a3_3);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a1_1 = NAM_FMA(w3_1, x1_3, a1_1);
                    a2_1 = NAM_FMA(w3_1, x2_3, a2_1);
                    a3_1 = NAM_FMA(w3_1, x3_3, a3_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a1_2 = NAM_FMA(w3_2, x1_3, a1_2);
                    a2_2 = NAM_FMA(w3_2, x2_3, a2_2);
                    a3_2 = NAM_FMA(w3_2, x3_3, a3_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                    a1_3 = NAM_FMA(w3_3, x1_3, a1_3);
                    a2_3 = NAM_FMA(w3_3, x2_3, a2_3);
                    a3_3 = NAM_FMA(w3_3, x3_3, a3_3);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a1_1 = NAM_FMA(w4_1, x1_4, a1_1);
                    a2_1 = NAM_FMA(w4_1, x2_4, a2_1);
                    a3_1 = NAM_FMA(w4_1, x3_4, a3_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a1_2 = NAM_FMA(w4_2, x1_4, a1_2);
                    a2_2 = NAM_FMA(w4_2, x2_4, a2_2);
                    a3_2 = NAM_FMA(w4_2, x3_4, a3_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                    a1_3 = NAM_FMA(w4_3, x1_4, a1_3);
                    a2_3 = NAM_FMA(w4_3, x2_4, a2_3);
                    a3_3 = NAM_FMA(w4_3, x3_4, a3_3);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a1_1 = NAM_FMA(w5_1, x1_5, a1_1);
                    a2_1 = NAM_FMA(w5_1, x2_5, a2_1);
                    a3_1 = NAM_FMA(w5_1, x3_5, a3_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a1_2 = NAM_FMA(w5_2, x1_5, a1_2);
                    a2_2 = NAM_FMA(w5_2, x2_5, a2_2);
                    a3_2 = NAM_FMA(w5_2, x3_5, a3_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                    a1_3 = NAM_FMA(w5_3, x1_5, a1_3);
                    a2_3 = NAM_FMA(w5_3, x2_5, a2_3);
                    a3_3 = NAM_FMA(w5_3, x3_5, a3_3);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a1_1 = NAM_FMA(w6_1, x1_6, a1_1);
                    a2_1 = NAM_FMA(w6_1, x2_6, a2_1);
                    a3_1 = NAM_FMA(w6_1, x3_6, a3_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a1_2 = NAM_FMA(w6_2, x1_6, a1_2);
                    a2_2 = NAM_FMA(w6_2, x2_6, a2_2);
                    a3_2 = NAM_FMA(w6_2, x3_6, a3_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                    a1_3 = NAM_FMA(w6_3, x1_6, a1_3);
                    a2_3 = NAM_FMA(w6_3, x2_6, a2_3);
                    a3_3 = NAM_FMA(w6_3, x3_6, a3_3);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a1_1 = NAM_FMA(w7_1, x1_7, a1_1);
                    a2_1 = NAM_FMA(w7_1, x2_7, a2_1);
                    a3_1 = NAM_FMA(w7_1, x3_7, a3_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a1_2 = NAM_FMA(w7_2, x1_7, a1_2);
                    a2_2 = NAM_FMA(w7_2, x2_7, a2_2);
                    a3_2 = NAM_FMA(w7_2, x3_7, a3_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                    a1_3 = NAM_FMA(w7_3, x1_7, a1_3);
                    a2_3 = NAM_FMA(w7_3, x2_7, a2_3);
                    a3_3 = NAM_FMA(w7_3, x3_7, a3_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
                float xi1_0 = xin[8];
                float xi1_1 = xin[9];
                float xi1_2 = xin[10];
                float xi1_3 = xin[11];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3), "+w"(xi1_0), "+w"(xi1_1), "+w"(xi1_2), "+w"(xi1_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                a1_0 += xi1_0;
                a1_1 += xi1_1;
                a1_2 += xi1_2;
                a1_3 += xi1_3;
                float xi2_0 = xin[16];
                float xi2_1 = xin[17];
                float xi2_2 = xin[18];
                float xi2_3 = xin[19];
                float xi3_0 = xin[24];
                float xi3_1 = xin[25];
                float xi3_2 = xin[26];
                float xi3_3 = xin[27];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_0), "+w"(xi2_1), "+w"(xi2_2), "+w"(xi2_3), "+w"(xi3_0), "+w"(xi3_1), "+w"(xi3_2), "+w"(xi3_3));
#endif
                a2_0 += xi2_0;
                a2_1 += xi2_1;
                a2_2 += xi2_2;
                a2_3 += xi2_3;
                a3_0 += xi3_0;
                a3_1 += xi3_1;
                a3_2 += xi3_2;
                a3_3 += xi3_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    o[8] = a1_0;
                    o[9] = a1_1;
                    o[10] = a1_2;
                    o[11] = a1_3;
                    o[16] = a2_0;
                    o[17] = a2_1;
                    o[18] = a2_2;
                    o[19] = a2_3;
                    o[24] = a3_0;
                    o[25] = a3_1;
                    o[26] = a3_2;
                    o[27] = a3_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                        om[8] = a1_0;
                        om[9] = a1_1;
                        om[10] = a1_2;
                        om[11] = a1_3;
                        om[16] = a2_0;
                        om[17] = a2_1;
                        om[18] = a2_2;
                        om[19] = a2_3;
                        om[24] = a3_0;
                        om[25] = a3_1;
                        om[26] = a3_2;
                        om[27] = a3_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                    r[8] = a1_0;
                    r[9] = a1_1;
                    r[10] = a1_2;
                    r[11] = a1_3;
                    r[16] = a2_0;
                    r[17] = a2_1;
                    r[18] = a2_2;
                    r[19] = a2_3;
                    r[24] = a3_0;
                    r[25] = a3_1;
                    r[26] = a3_2;
                    r[27] = a3_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                float a1_4 = lb[4];
                float a1_5 = lb[5];
                float a1_6 = lb[6];
                float a1_7 = lb[7];
                float a2_4 = lb[4];
                float a2_5 = lb[5];
                float a2_6 = lb[6];
                float a2_7 = lb[7];
                float a3_4 = lb[4];
                float a3_5 = lb[5];
                float a3_6 = lb[6];
                float a3_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float x1_0 = act[8];
                    float x2_0 = act[16];
                    float x3_0 = act[24];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x1_0), "+w"(x2_0), "+w"(x3_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a1_4 = NAM_FMA(w0_4, x1_0, a1_4);
                    a2_4 = NAM_FMA(w0_4, x2_0, a2_4);
                    a3_4 = NAM_FMA(w0_4, x3_0, a3_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a1_5 = NAM_FMA(w0_5, x1_0, a1_5);
                    a2_5 = NAM_FMA(w0_5, x2_0, a2_5);
                    a3_5 = NAM_FMA(w0_5, x3_0, a3_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a1_6 = NAM_FMA(w0_6, x1_0, a1_6);
                    a2_6 = NAM_FMA(w0_6, x2_0, a2_6);
                    a3_6 = NAM_FMA(w0_6, x3_0, a3_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                    a1_7 = NAM_FMA(w0_7, x1_0, a1_7);
                    a2_7 = NAM_FMA(w0_7, x2_0, a2_7);
                    a3_7 = NAM_FMA(w0_7, x3_0, a3_7);
                }
                {
                    float x0_1 = act[1];
                    float x1_1 = act[9];
                    float x2_1 = act[17];
                    float x3_1 = act[25];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(x1_1), "+w"(x2_1), "+w"(x3_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a1_4 = NAM_FMA(w1_4, x1_1, a1_4);
                    a2_4 = NAM_FMA(w1_4, x2_1, a2_4);
                    a3_4 = NAM_FMA(w1_4, x3_1, a3_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a1_5 = NAM_FMA(w1_5, x1_1, a1_5);
                    a2_5 = NAM_FMA(w1_5, x2_1, a2_5);
                    a3_5 = NAM_FMA(w1_5, x3_1, a3_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a1_6 = NAM_FMA(w1_6, x1_1, a1_6);
                    a2_6 = NAM_FMA(w1_6, x2_1, a2_6);
                    a3_6 = NAM_FMA(w1_6, x3_1, a3_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                    a1_7 = NAM_FMA(w1_7, x1_1, a1_7);
                    a2_7 = NAM_FMA(w1_7, x2_1, a2_7);
                    a3_7 = NAM_FMA(w1_7, x3_1, a3_7);
                }
                {
                    float x0_2 = act[2];
                    float x1_2 = act[10];
                    float x2_2 = act[18];
                    float x3_2 = act[26];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x1_2), "+w"(x2_2), "+w"(x3_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a1_4 = NAM_FMA(w2_4, x1_2, a1_4);
                    a2_4 = NAM_FMA(w2_4, x2_2, a2_4);
                    a3_4 = NAM_FMA(w2_4, x3_2, a3_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a1_5 = NAM_FMA(w2_5, x1_2, a1_5);
                    a2_5 = NAM_FMA(w2_5, x2_2, a2_5);
                    a3_5 = NAM_FMA(w2_5, x3_2, a3_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a1_6 = NAM_FMA(w2_6, x1_2, a1_6);
                    a2_6 = NAM_FMA(w2_6, x2_2, a2_6);
                    a3_6 = NAM_FMA(w2_6, x3_2, a3_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                    a1_7 = NAM_FMA(w2_7, x1_2, a1_7);
                    a2_7 = NAM_FMA(w2_7, x2_2, a2_7);
                    a3_7 = NAM_FMA(w2_7, x3_2, a3_7);
                }
                {
                    float x0_3 = act[3];
                    float x1_3 = act[11];
                    float x2_3 = act[19];
                    float x3_3 = act[27];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(x1_3), "+w"(x2_3), "+w"(x3_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a1_4 = NAM_FMA(w3_4, x1_3, a1_4);
                    a2_4 = NAM_FMA(w3_4, x2_3, a2_4);
                    a3_4 = NAM_FMA(w3_4, x3_3, a3_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a1_5 = NAM_FMA(w3_5, x1_3, a1_5);
                    a2_5 = NAM_FMA(w3_5, x2_3, a2_5);
                    a3_5 = NAM_FMA(w3_5, x3_3, a3_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a1_6 = NAM_FMA(w3_6, x1_3, a1_6);
                    a2_6 = NAM_FMA(w3_6, x2_3, a2_6);
                    a3_6 = NAM_FMA(w3_6, x3_3, a3_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                    a1_7 = NAM_FMA(w3_7, x1_3, a1_7);
                    a2_7 = NAM_FMA(w3_7, x2_3, a2_7);
                    a3_7 = NAM_FMA(w3_7, x3_3, a3_7);
                }
                {
                    float x0_4 = act[4];
                    float x1_4 = act[12];
                    float x2_4 = act[20];
                    float x3_4 = act[28];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x1_4), "+w"(x2_4), "+w"(x3_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a1_4 = NAM_FMA(w4_4, x1_4, a1_4);
                    a2_4 = NAM_FMA(w4_4, x2_4, a2_4);
                    a3_4 = NAM_FMA(w4_4, x3_4, a3_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a1_5 = NAM_FMA(w4_5, x1_4, a1_5);
                    a2_5 = NAM_FMA(w4_5, x2_4, a2_5);
                    a3_5 = NAM_FMA(w4_5, x3_4, a3_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a1_6 = NAM_FMA(w4_6, x1_4, a1_6);
                    a2_6 = NAM_FMA(w4_6, x2_4, a2_6);
                    a3_6 = NAM_FMA(w4_6, x3_4, a3_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                    a1_7 = NAM_FMA(w4_7, x1_4, a1_7);
                    a2_7 = NAM_FMA(w4_7, x2_4, a2_7);
                    a3_7 = NAM_FMA(w4_7, x3_4, a3_7);
                }
                {
                    float x0_5 = act[5];
                    float x1_5 = act[13];
                    float x2_5 = act[21];
                    float x3_5 = act[29];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(x1_5), "+w"(x2_5), "+w"(x3_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a1_4 = NAM_FMA(w5_4, x1_5, a1_4);
                    a2_4 = NAM_FMA(w5_4, x2_5, a2_4);
                    a3_4 = NAM_FMA(w5_4, x3_5, a3_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a1_5 = NAM_FMA(w5_5, x1_5, a1_5);
                    a2_5 = NAM_FMA(w5_5, x2_5, a2_5);
                    a3_5 = NAM_FMA(w5_5, x3_5, a3_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a1_6 = NAM_FMA(w5_6, x1_5, a1_6);
                    a2_6 = NAM_FMA(w5_6, x2_5, a2_6);
                    a3_6 = NAM_FMA(w5_6, x3_5, a3_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                    a1_7 = NAM_FMA(w5_7, x1_5, a1_7);
                    a2_7 = NAM_FMA(w5_7, x2_5, a2_7);
                    a3_7 = NAM_FMA(w5_7, x3_5, a3_7);
                }
                {
                    float x0_6 = act[6];
                    float x1_6 = act[14];
                    float x2_6 = act[22];
                    float x3_6 = act[30];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x1_6), "+w"(x2_6), "+w"(x3_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a1_4 = NAM_FMA(w6_4, x1_6, a1_4);
                    a2_4 = NAM_FMA(w6_4, x2_6, a2_4);
                    a3_4 = NAM_FMA(w6_4, x3_6, a3_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a1_5 = NAM_FMA(w6_5, x1_6, a1_5);
                    a2_5 = NAM_FMA(w6_5, x2_6, a2_5);
                    a3_5 = NAM_FMA(w6_5, x3_6, a3_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a1_6 = NAM_FMA(w6_6, x1_6, a1_6);
                    a2_6 = NAM_FMA(w6_6, x2_6, a2_6);
                    a3_6 = NAM_FMA(w6_6, x3_6, a3_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                    a1_7 = NAM_FMA(w6_7, x1_6, a1_7);
                    a2_7 = NAM_FMA(w6_7, x2_6, a2_7);
                    a3_7 = NAM_FMA(w6_7, x3_6, a3_7);
                }
                {
                    float x0_7 = act[7];
                    float x1_7 = act[15];
                    float x2_7 = act[23];
                    float x3_7 = act[31];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(x1_7), "+w"(x2_7), "+w"(x3_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a1_4 = NAM_FMA(w7_4, x1_7, a1_4);
                    a2_4 = NAM_FMA(w7_4, x2_7, a2_4);
                    a3_4 = NAM_FMA(w7_4, x3_7, a3_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a1_5 = NAM_FMA(w7_5, x1_7, a1_5);
                    a2_5 = NAM_FMA(w7_5, x2_7, a2_5);
                    a3_5 = NAM_FMA(w7_5, x3_7, a3_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a1_6 = NAM_FMA(w7_6, x1_7, a1_6);
                    a2_6 = NAM_FMA(w7_6, x2_7, a2_6);
                    a3_6 = NAM_FMA(w7_6, x3_7, a3_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                    a1_7 = NAM_FMA(w7_7, x1_7, a1_7);
                    a2_7 = NAM_FMA(w7_7, x2_7, a2_7);
                    a3_7 = NAM_FMA(w7_7, x3_7, a3_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
                float xi1_4 = xin[12];
                float xi1_5 = xin[13];
                float xi1_6 = xin[14];
                float xi1_7 = xin[15];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7), "+w"(xi1_4), "+w"(xi1_5), "+w"(xi1_6), "+w"(xi1_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                a1_4 += xi1_4;
                a1_5 += xi1_5;
                a1_6 += xi1_6;
                a1_7 += xi1_7;
                float xi2_4 = xin[20];
                float xi2_5 = xin[21];
                float xi2_6 = xin[22];
                float xi2_7 = xin[23];
                float xi3_4 = xin[28];
                float xi3_5 = xin[29];
                float xi3_6 = xin[30];
                float xi3_7 = xin[31];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi2_4), "+w"(xi2_5), "+w"(xi2_6), "+w"(xi2_7), "+w"(xi3_4), "+w"(xi3_5), "+w"(xi3_6), "+w"(xi3_7));
#endif
                a2_4 += xi2_4;
                a2_5 += xi2_5;
                a2_6 += xi2_6;
                a2_7 += xi2_7;
                a3_4 += xi3_4;
                a3_5 += xi3_5;
                a3_6 += xi3_6;
                a3_7 += xi3_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    o[12] = a1_4;
                    o[13] = a1_5;
                    o[14] = a1_6;
                    o[15] = a1_7;
                    o[20] = a2_4;
                    o[21] = a2_5;
                    o[22] = a2_6;
                    o[23] = a2_7;
                    o[28] = a3_4;
                    o[29] = a3_5;
                    o[30] = a3_6;
                    o[31] = a3_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                        om[12] = a1_4;
                        om[13] = a1_5;
                        om[14] = a1_6;
                        om[15] = a1_7;
                        om[20] = a2_4;
                        om[21] = a2_5;
                        om[22] = a2_6;
                        om[23] = a2_7;
                        om[28] = a3_4;
                        om[29] = a3_5;
                        om[30] = a3_6;
                        om[31] = a3_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                    r[12] = a1_4;
                    r[13] = a1_5;
                    r[14] = a1_6;
                    r[15] = a1_7;
                    r[20] = a2_4;
                    r[21] = a2_5;
                    r[22] = a2_6;
                    r[23] = a2_7;
                    r[28] = a3_4;
                    r[29] = a3_5;
                    r[30] = a3_6;
                    r[31] = a3_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 4; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l >= d->out_cols ? -d->out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
    for (; f < blk->nf; f++) {
        float act[8];
        const float cv0_0 = blk->cond[(f + 0) * 1 + 0];
        float* restrict h = blk->head + f * 8;
        {
            float a0_0 = cb[0];
            float a0_1 = cb[1];
            float a0_2 = cb[2];
            float a0_3 = cb[3];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_0 = wk[0];
                    float w0_1 = wk[1];
                    float w0_2 = wk[2];
                    float w0_3 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = xk[1];
                    float w1_0 = wk[8];
                    float w1_1 = wk[9];
                    float w1_2 = wk[10];
                    float w1_3 = wk[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = xk[2];
                    float w2_0 = wk[16];
                    float w2_1 = wk[17];
                    float w2_2 = wk[18];
                    float w2_3 = wk[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = xk[3];
                    float w3_0 = wk[24];
                    float w3_1 = wk[25];
                    float w3_2 = wk[26];
                    float w3_3 = wk[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = xk[4];
                    float w4_0 = wk[32];
                    float w4_1 = wk[33];
                    float w4_2 = wk[34];
                    float w4_3 = wk[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = xk[5];
                    float w5_0 = wk[40];
                    float w5_1 = wk[41];
                    float w5_2 = wk[42];
                    float w5_3 = wk[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = xk[6];
                    float w6_0 = wk[48];
                    float w6_1 = wk[49];
                    float w6_2 = wk[50];
                    float w6_3 = wk[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = xk[7];
                    float w7_0 = wk[56];
                    float w7_1 = wk[57];
                    float w7_2 = wk[58];
                    float w7_3 = wk[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                wk += 64;
            }
            float m0_0 = mx[0];
            float m0_1 = mx[1];
            float m0_2 = mx[2];
            float m0_3 = mx[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_0), "+w"(m0_1), "+w"(m0_2), "+w"(m0_3));
#endif
            a0_0 = NAM_FMA(m0_0, cv0_0, a0_0);
            a0_1 = NAM_FMA(m0_1, cv0_0, a0_1);
            a0_2 = NAM_FMA(m0_2, cv0_0, a0_2);
            a0_3 = NAM_FMA(m0_3, cv0_0, a0_3);
            const float s_a0_0 = a0_0 * 0.01f;
            const float s_a0_1 = a0_1 * 0.01f;
            const float s_a0_2 = a0_2 * 0.01f;
            const float s_a0_3 = a0_3 * 0.01f;
            a0_0 = fmaxf(a0_0, s_a0_0);
            a0_1 = fmaxf(a0_1, s_a0_1);
            a0_2 = fmaxf(a0_2, s_a0_2);
            a0_3 = fmaxf(a0_3, s_a0_3);
            act[0] = a0_0;
            act[1] = a0_1;
            act[2] = a0_2;
            act[3] = a0_3;
            float h0_0 = h[0];
            float h0_1 = h[1];
            float h0_2 = h[2];
            float h0_3 = h[3];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_0), "+w"(h0_1), "+w"(h0_2), "+w"(h0_3));
#endif
            h0_0 += a0_0;
            h0_1 += a0_1;
            h0_2 += a0_2;
            h0_3 += a0_3;
            h[0] = h0_0;
            h[1] = h0_1;
            h[2] = h0_2;
            h[3] = h0_3;
        }
        {
            float a0_4 = cb[4];
            float a0_5 = cb[5];
            float a0_6 = cb[6];
            float a0_7 = cb[7];
            const float* restrict wk = w;
            for (int k = 0; k < 15; k++) {
                const float* restrict xk = tap[k] + f * 8;
                {
                    float x0_0 = xk[0];
                    float w0_4 = wk[4];
                    float w0_5 = wk[5];
                    float w0_6 = wk[6];
                    float w0_7 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = xk[1];
                    float w1_4 = wk[12];
                    float w1_5 = wk[13];
                    float w1_6 = wk[14];
                    float w1_7 = wk[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = xk[2];
                    float w2_4 = wk[20];
                    float w2_5 = wk[21];
                    float w2_6 = wk[22];
                    float w2_7 = wk[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = xk[3];
                    float w3_4 = wk[28];
                    float w3_5 = wk[29];
                    float w3_6 = wk[30];
                    float w3_7 = wk[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = xk[4];
                    float w4_4 = wk[36];
                    float w4_5 = wk[37];
                    float w4_6 = wk[38];
                    float w4_7 = wk[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = xk[5];
                    float w5_4 = wk[44];
                    float w5_5 = wk[45];
                    float w5_6 = wk[46];
                    float w5_7 = wk[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = xk[6];
                    float w6_4 = wk[52];
                    float w6_5 = wk[53];
                    float w6_6 = wk[54];
                    float w6_7 = wk[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = xk[7];
                    float w7_4 = wk[60];
                    float w7_5 = wk[61];
                    float w7_6 = wk[62];
                    float w7_7 = wk[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                wk += 64;
            }
            float m0_4 = mx[4];
            float m0_5 = mx[5];
            float m0_6 = mx[6];
            float m0_7 = mx[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(m0_4), "+w"(m0_5), "+w"(m0_6), "+w"(m0_7));
#endif
            a0_4 = NAM_FMA(m0_4, cv0_0, a0_4);
            a0_5 = NAM_FMA(m0_5, cv0_0, a0_5);
            a0_6 = NAM_FMA(m0_6, cv0_0, a0_6);
            a0_7 = NAM_FMA(m0_7, cv0_0, a0_7);
            const float s_a0_4 = a0_4 * 0.01f;
            const float s_a0_5 = a0_5 * 0.01f;
            const float s_a0_6 = a0_6 * 0.01f;
            const float s_a0_7 = a0_7 * 0.01f;
            a0_4 = fmaxf(a0_4, s_a0_4);
            a0_5 = fmaxf(a0_5, s_a0_5);
            a0_6 = fmaxf(a0_6, s_a0_6);
            a0_7 = fmaxf(a0_7, s_a0_7);
            act[4] = a0_4;
            act[5] = a0_5;
            act[6] = a0_6;
            act[7] = a0_7;
            float h0_4 = h[4];
            float h0_5 = h[5];
            float h0_6 = h[6];
            float h0_7 = h[7];
#if NAM_PIN_FP
            __asm__ volatile("" : "+w"(h0_4), "+w"(h0_5), "+w"(h0_6), "+w"(h0_7));
#endif
            h0_4 += a0_4;
            h0_5 += a0_5;
            h0_6 += a0_6;
            h0_7 += a0_7;
            h[4] = h0_4;
            h[5] = h0_5;
            h[6] = h0_6;
            h[7] = h0_7;
        }
        if (d->out) {
            const float* restrict xin = tap[14] + f * 8;
            float* restrict o = d->out + (d[1].wp + f) * 8;
            int l0 = d[1].wp + f, p0 = 0, p1 = 0;
            if (d->out_cols) {
                p0 = l0 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l0 >= d->out_cols ? -d->out_cols : 0);
                int l1 = l0 + 0;
                p1 = l1 < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l1 >= d->out_cols ? -d->out_cols : 0);
            }
            float r[8];
            float* restrict om = o + p0 * 8;
            {
                float a0_0 = lb[0];
                float a0_1 = lb[1];
                float a0_2 = lb[2];
                float a0_3 = lb[3];
                {
                    float x0_0 = act[0];
                    float w0_0 = lw[0];
                    float w0_1 = lw[1];
                    float w0_2 = lw[2];
                    float w0_3 = lw[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_0), "+w"(w0_1), "+w"(w0_2), "+w"(w0_3));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_1 = NAM_FMA(w0_1, x0_0, a0_1);
                    a0_2 = NAM_FMA(w0_2, x0_0, a0_2);
                    a0_3 = NAM_FMA(w0_3, x0_0, a0_3);
                }
                {
                    float x0_1 = act[1];
                    float w1_0 = lw[8];
                    float w1_1 = lw[9];
                    float w1_2 = lw[10];
                    float w1_3 = lw[11];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_0), "+w"(w1_1), "+w"(w1_2), "+w"(w1_3));
#endif
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a0_1 = NAM_FMA(w1_1, x0_1, a0_1);
                    a0_2 = NAM_FMA(w1_2, x0_1, a0_2);
                    a0_3 = NAM_FMA(w1_3, x0_1, a0_3);
                }
                {
                    float x0_2 = act[2];
                    float w2_0 = lw[16];
                    float w2_1 = lw[17];
                    float w2_2 = lw[18];
                    float w2_3 = lw[19];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_0), "+w"(w2_1), "+w"(w2_2), "+w"(w2_3));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_1 = NAM_FMA(w2_1, x0_2, a0_1);
                    a0_2 = NAM_FMA(w2_2, x0_2, a0_2);
                    a0_3 = NAM_FMA(w2_3, x0_2, a0_3);
                }
                {
                    float x0_3 = act[3];
                    float w3_0 = lw[24];
                    float w3_1 = lw[25];
                    float w3_2 = lw[26];
                    float w3_3 = lw[27];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_0), "+w"(w3_1), "+w"(w3_2), "+w"(w3_3));
#endif
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a0_1 = NAM_FMA(w3_1, x0_3, a0_1);
                    a0_2 = NAM_FMA(w3_2, x0_3, a0_2);
                    a0_3 = NAM_FMA(w3_3, x0_3, a0_3);
                }
                {
                    float x0_4 = act[4];
                    float w4_0 = lw[32];
                    float w4_1 = lw[33];
                    float w4_2 = lw[34];
                    float w4_3 = lw[35];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_0), "+w"(w4_1), "+w"(w4_2), "+w"(w4_3));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_1 = NAM_FMA(w4_1, x0_4, a0_1);
                    a0_2 = NAM_FMA(w4_2, x0_4, a0_2);
                    a0_3 = NAM_FMA(w4_3, x0_4, a0_3);
                }
                {
                    float x0_5 = act[5];
                    float w5_0 = lw[40];
                    float w5_1 = lw[41];
                    float w5_2 = lw[42];
                    float w5_3 = lw[43];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_0), "+w"(w5_1), "+w"(w5_2), "+w"(w5_3));
#endif
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a0_1 = NAM_FMA(w5_1, x0_5, a0_1);
                    a0_2 = NAM_FMA(w5_2, x0_5, a0_2);
                    a0_3 = NAM_FMA(w5_3, x0_5, a0_3);
                }
                {
                    float x0_6 = act[6];
                    float w6_0 = lw[48];
                    float w6_1 = lw[49];
                    float w6_2 = lw[50];
                    float w6_3 = lw[51];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_0), "+w"(w6_1), "+w"(w6_2), "+w"(w6_3));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_1 = NAM_FMA(w6_1, x0_6, a0_1);
                    a0_2 = NAM_FMA(w6_2, x0_6, a0_2);
                    a0_3 = NAM_FMA(w6_3, x0_6, a0_3);
                }
                {
                    float x0_7 = act[7];
                    float w7_0 = lw[56];
                    float w7_1 = lw[57];
                    float w7_2 = lw[58];
                    float w7_3 = lw[59];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_0), "+w"(w7_1), "+w"(w7_2), "+w"(w7_3));
#endif
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a0_1 = NAM_FMA(w7_1, x0_7, a0_1);
                    a0_2 = NAM_FMA(w7_2, x0_7, a0_2);
                    a0_3 = NAM_FMA(w7_3, x0_7, a0_3);
                }
                float xi0_0 = xin[0];
                float xi0_1 = xin[1];
                float xi0_2 = xin[2];
                float xi0_3 = xin[3];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_0), "+w"(xi0_1), "+w"(xi0_2), "+w"(xi0_3));
#endif
                a0_0 += xi0_0;
                a0_1 += xi0_1;
                a0_2 += xi0_2;
                a0_3 += xi0_3;
                if (p0 == p1) {
                    o[0] = a0_0;
                    o[1] = a0_1;
                    o[2] = a0_2;
                    o[3] = a0_3;
                    if (p0) {
                        om[0] = a0_0;
                        om[1] = a0_1;
                        om[2] = a0_2;
                        om[3] = a0_3;
                    }
                } else {
                    r[0] = a0_0;
                    r[1] = a0_1;
                    r[2] = a0_2;
                    r[3] = a0_3;
                }
            }
            {
                float a0_4 = lb[4];
                float a0_5 = lb[5];
                float a0_6 = lb[6];
                float a0_7 = lb[7];
                {
                    float x0_0 = act[0];
                    float w0_4 = lw[4];
                    float w0_5 = lw[5];
                    float w0_6 = lw[6];
                    float w0_7 = lw[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(w0_4), "+w"(w0_5), "+w"(w0_6), "+w"(w0_7));
#endif
                    a0_4 = NAM_FMA(w0_4, x0_0, a0_4);
                    a0_5 = NAM_FMA(w0_5, x0_0, a0_5);
                    a0_6 = NAM_FMA(w0_6, x0_0, a0_6);
                    a0_7 = NAM_FMA(w0_7, x0_0, a0_7);
                }
                {
                    float x0_1 = act[1];
                    float w1_4 = lw[12];
                    float w1_5 = lw[13];
                    float w1_6 = lw[14];
                    float w1_7 = lw[15];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_1), "+w"(w1_4), "+w"(w1_5), "+w"(w1_6), "+w"(w1_7));
#endif
                    a0_4 = NAM_FMA(w1_4, x0_1, a0_4);
                    a0_5 = NAM_FMA(w1_5, x0_1, a0_5);
                    a0_6 = NAM_FMA(w1_6, x0_1, a0_6);
                    a0_7 = NAM_FMA(w1_7, x0_1, a0_7);
                }
                {
                    float x0_2 = act[2];
                    float w2_4 = lw[20];
                    float w2_5 = lw[21];
                    float w2_6 = lw[22];
                    float w2_7 = lw[23];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(w2_4), "+w"(w2_5), "+w"(w2_6), "+w"(w2_7));
#endif
                    a0_4 = NAM_FMA(w2_4, x0_2, a0_4);
                    a0_5 = NAM_FMA(w2_5, x0_2, a0_5);
                    a0_6 = NAM_FMA(w2_6, x0_2, a0_6);
                    a0_7 = NAM_FMA(w2_7, x0_2, a0_7);
                }
                {
                    float x0_3 = act[3];
                    float w3_4 = lw[28];
                    float w3_5 = lw[29];
                    float w3_6 = lw[30];
                    float w3_7 = lw[31];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_3), "+w"(w3_4), "+w"(w3_5), "+w"(w3_6), "+w"(w3_7));
#endif
                    a0_4 = NAM_FMA(w3_4, x0_3, a0_4);
                    a0_5 = NAM_FMA(w3_5, x0_3, a0_5);
                    a0_6 = NAM_FMA(w3_6, x0_3, a0_6);
                    a0_7 = NAM_FMA(w3_7, x0_3, a0_7);
                }
                {
                    float x0_4 = act[4];
                    float w4_4 = lw[36];
                    float w4_5 = lw[37];
                    float w4_6 = lw[38];
                    float w4_7 = lw[39];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(w4_4), "+w"(w4_5), "+w"(w4_6), "+w"(w4_7));
#endif
                    a0_4 = NAM_FMA(w4_4, x0_4, a0_4);
                    a0_5 = NAM_FMA(w4_5, x0_4, a0_5);
                    a0_6 = NAM_FMA(w4_6, x0_4, a0_6);
                    a0_7 = NAM_FMA(w4_7, x0_4, a0_7);
                }
                {
                    float x0_5 = act[5];
                    float w5_4 = lw[44];
                    float w5_5 = lw[45];
                    float w5_6 = lw[46];
                    float w5_7 = lw[47];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_5), "+w"(w5_4), "+w"(w5_5), "+w"(w5_6), "+w"(w5_7));
#endif
                    a0_4 = NAM_FMA(w5_4, x0_5, a0_4);
                    a0_5 = NAM_FMA(w5_5, x0_5, a0_5);
                    a0_6 = NAM_FMA(w5_6, x0_5, a0_6);
                    a0_7 = NAM_FMA(w5_7, x0_5, a0_7);
                }
                {
                    float x0_6 = act[6];
                    float w6_4 = lw[52];
                    float w6_5 = lw[53];
                    float w6_6 = lw[54];
                    float w6_7 = lw[55];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(w6_4), "+w"(w6_5), "+w"(w6_6), "+w"(w6_7));
#endif
                    a0_4 = NAM_FMA(w6_4, x0_6, a0_4);
                    a0_5 = NAM_FMA(w6_5, x0_6, a0_5);
                    a0_6 = NAM_FMA(w6_6, x0_6, a0_6);
                    a0_7 = NAM_FMA(w6_7, x0_6, a0_7);
                }
                {
                    float x0_7 = act[7];
                    float w7_4 = lw[60];
                    float w7_5 = lw[61];
                    float w7_6 = lw[62];
                    float w7_7 = lw[63];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_7), "+w"(w7_4), "+w"(w7_5), "+w"(w7_6), "+w"(w7_7));
#endif
                    a0_4 = NAM_FMA(w7_4, x0_7, a0_4);
                    a0_5 = NAM_FMA(w7_5, x0_7, a0_5);
                    a0_6 = NAM_FMA(w7_6, x0_7, a0_6);
                    a0_7 = NAM_FMA(w7_7, x0_7, a0_7);
                }
                float xi0_4 = xin[4];
                float xi0_5 = xin[5];
                float xi0_6 = xin[6];
                float xi0_7 = xin[7];
#if NAM_PIN_FP
                __asm__ volatile("" : "+w"(xi0_4), "+w"(xi0_5), "+w"(xi0_6), "+w"(xi0_7));
#endif
                a0_4 += xi0_4;
                a0_5 += xi0_5;
                a0_6 += xi0_6;
                a0_7 += xi0_7;
                if (p0 == p1) {
                    o[4] = a0_4;
                    o[5] = a0_5;
                    o[6] = a0_6;
                    o[7] = a0_7;
                    if (p0) {
                        om[4] = a0_4;
                        om[5] = a0_5;
                        om[6] = a0_6;
                        om[7] = a0_7;
                    }
                } else {
                    r[4] = a0_4;
                    r[5] = a0_5;
                    r[6] = a0_6;
                    r[7] = a0_7;
                }
            }
            if (p0 != p1) {
                for (int t = 0; t < 1; t++) {
                    int l = l0 + t;
                    int p = l < NAM_A2FULL_MAX_BUFFER_SIZE ? d->out_cols : (l >= d->out_cols ? -d->out_cols : 0);
                    for (int i = 0; i < 8; i++) {
                        o[t * 8 + i] = r[t * 8 + i];
                        if (p) o[(t + p) * 8 + i] = r[t * 8 + i];
                    }
                }
            }
        }
    }
#else
    nam_la0_layer_k15_c(d->w, d->rb, d->wp, d->cols, d->dil, blk->cond, blk->head,
        d->out, d[1].wp, d->out_cols, blk->nf);
#endif
    { const int n = d->wp + blk->nf; d->wp = n >= d->cols ? n - d->cols : n; }
}

/* Layer array 0 head: 16-tap conv 8 -> 1 over the linear head buffer.
 * Tile T=8 x O=1, J=2. */
static NAM_NOINLINE void nam_la0_head(const float* restrict hw,
    const float* restrict hbuf, float* restrict y, int nf)
{
    const float* restrict hbias = hw + 128;
    int f = 0;
    for (; f + 8 <= nf; f += 8) {
        {
            float a0_0 = hbias[0];
            float a1_0 = hbias[0];
            float a2_0 = hbias[0];
            float a3_0 = hbias[0];
            float a4_0 = hbias[0];
            float a5_0 = hbias[0];
            float a6_0 = hbias[0];
            float a7_0 = hbias[0];
            const float* restrict wk = hw;
            for (int k = 0; k < 16; k++) {
                const float* restrict xk = hbuf + (f + k) * 8;
                {
                    float x0_0 = xk[0];
                    float x0_1 = xk[1];
                    float x1_0 = xk[8];
                    float x1_1 = xk[9];
                    float x2_0 = xk[16];
                    float x2_1 = xk[17];
                    float x3_0 = xk[24];
                    float x3_1 = xk[25];
                    float x4_0 = xk[32];
                    float x4_1 = xk[33];
                    float x5_0 = xk[40];
                    float x5_1 = xk[41];
                    float x6_0 = xk[48];
                    float x6_1 = xk[49];
                    float x7_0 = xk[56];
                    float x7_1 = xk[57];
                    float w0_0 = wk[0];
                    float w1_0 = wk[1];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x0_1), "+w"(x1_0), "+w"(x1_1), "+w"(x2_0), "+w"(x2_1), "+w"(x3_0), "+w"(x3_1), "+w"(x4_0), "+w"(x4_1), "+w"(x5_0), "+w"(x5_1), "+w"(x6_0), "+w"(x6_1));
                    __asm__ volatile("" : "+w"(x7_0), "+w"(x7_1), "+w"(w0_0), "+w"(w1_0));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a1_0 = NAM_FMA(w0_0, x1_0, a1_0);
                    a2_0 = NAM_FMA(w0_0, x2_0, a2_0);
                    a3_0 = NAM_FMA(w0_0, x3_0, a3_0);
                    a4_0 = NAM_FMA(w0_0, x4_0, a4_0);
                    a5_0 = NAM_FMA(w0_0, x5_0, a5_0);
                    a6_0 = NAM_FMA(w0_0, x6_0, a6_0);
                    a7_0 = NAM_FMA(w0_0, x7_0, a7_0);
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                    a1_0 = NAM_FMA(w1_0, x1_1, a1_0);
                    a2_0 = NAM_FMA(w1_0, x2_1, a2_0);
                    a3_0 = NAM_FMA(w1_0, x3_1, a3_0);
                    a4_0 = NAM_FMA(w1_0, x4_1, a4_0);
                    a5_0 = NAM_FMA(w1_0, x5_1, a5_0);
                    a6_0 = NAM_FMA(w1_0, x6_1, a6_0);
                    a7_0 = NAM_FMA(w1_0, x7_1, a7_0);
                }
                {
                    float x0_2 = xk[2];
                    float x0_3 = xk[3];
                    float x1_2 = xk[10];
                    float x1_3 = xk[11];
                    float x2_2 = xk[18];
                    float x2_3 = xk[19];
                    float x3_2 = xk[26];
                    float x3_3 = xk[27];
                    float x4_2 = xk[34];
                    float x4_3 = xk[35];
                    float x5_2 = xk[42];
                    float x5_3 = xk[43];
                    float x6_2 = xk[50];
                    float x6_3 = xk[51];
                    float x7_2 = xk[58];
                    float x7_3 = xk[59];
                    float w2_0 = wk[2];
                    float w3_0 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x0_3), "+w"(x1_2), "+w"(x1_3), "+w"(x2_2), "+w"(x2_3), "+w"(x3_2), "+w"(x3_3), "+w"(x4_2), "+w"(x4_3), "+w"(x5_2), "+w"(x5_3), "+w"(x6_2), "+w"(x6_3));
                    __asm__ volatile("" : "+w"(x7_2), "+w"(x7_3), "+w"(w2_0), "+w"(w3_0));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a1_0 = NAM_FMA(w2_0, x1_2, a1_0);
                    a2_0 = NAM_FMA(w2_0, x2_2, a2_0);
                    a3_0 = NAM_FMA(w2_0, x3_2, a3_0);
                    a4_0 = NAM_FMA(w2_0, x4_2, a4_0);
                    a5_0 = NAM_FMA(w2_0, x5_2, a5_0);
                    a6_0 = NAM_FMA(w2_0, x6_2, a6_0);
                    a7_0 = NAM_FMA(w2_0, x7_2, a7_0);
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                    a1_0 = NAM_FMA(w3_0, x1_3, a1_0);
                    a2_0 = NAM_FMA(w3_0, x2_3, a2_0);
                    a3_0 = NAM_FMA(w3_0, x3_3, a3_0);
                    a4_0 = NAM_FMA(w3_0, x4_3, a4_0);
                    a5_0 = NAM_FMA(w3_0, x5_3, a5_0);
                    a6_0 = NAM_FMA(w3_0, x6_3, a6_0);
                    a7_0 = NAM_FMA(w3_0, x7_3, a7_0);
                }
                {
                    float x0_4 = xk[4];
                    float x0_5 = xk[5];
                    float x1_4 = xk[12];
                    float x1_5 = xk[13];
                    float x2_4 = xk[20];
                    float x2_5 = xk[21];
                    float x3_4 = xk[28];
                    float x3_5 = xk[29];
                    float x4_4 = xk[36];
                    float x4_5 = xk[37];
                    float x5_4 = xk[44];
                    float x5_5 = xk[45];
                    float x6_4 = xk[52];
                    float x6_5 = xk[53];
                    float x7_4 = xk[60];
                    float x7_5 = xk[61];
                    float w4_0 = wk[4];
                    float w5_0 = wk[5];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x0_5), "+w"(x1_4), "+w"(x1_5), "+w"(x2_4), "+w"(x2_5), "+w"(x3_4), "+w"(x3_5), "+w"(x4_4), "+w"(x4_5), "+w"(x5_4), "+w"(x5_5), "+w"(x6_4), "+w"(x6_5));
                    __asm__ volatile("" : "+w"(x7_4), "+w"(x7_5), "+w"(w4_0), "+w"(w5_0));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a1_0 = NAM_FMA(w4_0, x1_4, a1_0);
                    a2_0 = NAM_FMA(w4_0, x2_4, a2_0);
                    a3_0 = NAM_FMA(w4_0, x3_4, a3_0);
                    a4_0 = NAM_FMA(w4_0, x4_4, a4_0);
                    a5_0 = NAM_FMA(w4_0, x5_4, a5_0);
                    a6_0 = NAM_FMA(w4_0, x6_4, a6_0);
                    a7_0 = NAM_FMA(w4_0, x7_4, a7_0);
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                    a1_0 = NAM_FMA(w5_0, x1_5, a1_0);
                    a2_0 = NAM_FMA(w5_0, x2_5, a2_0);
                    a3_0 = NAM_FMA(w5_0, x3_5, a3_0);
                    a4_0 = NAM_FMA(w5_0, x4_5, a4_0);
                    a5_0 = NAM_FMA(w5_0, x5_5, a5_0);
                    a6_0 = NAM_FMA(w5_0, x6_5, a6_0);
                    a7_0 = NAM_FMA(w5_0, x7_5, a7_0);
                }
                {
                    float x0_6 = xk[6];
                    float x0_7 = xk[7];
                    float x1_6 = xk[14];
                    float x1_7 = xk[15];
                    float x2_6 = xk[22];
                    float x2_7 = xk[23];
                    float x3_6 = xk[30];
                    float x3_7 = xk[31];
                    float x4_6 = xk[38];
                    float x4_7 = xk[39];
                    float x5_6 = xk[46];
                    float x5_7 = xk[47];
                    float x6_6 = xk[54];
                    float x6_7 = xk[55];
                    float x7_6 = xk[62];
                    float x7_7 = xk[63];
                    float w6_0 = wk[6];
                    float w7_0 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x0_7), "+w"(x1_6), "+w"(x1_7), "+w"(x2_6), "+w"(x2_7), "+w"(x3_6), "+w"(x3_7), "+w"(x4_6), "+w"(x4_7), "+w"(x5_6), "+w"(x5_7), "+w"(x6_6), "+w"(x6_7));
                    __asm__ volatile("" : "+w"(x7_6), "+w"(x7_7), "+w"(w6_0), "+w"(w7_0));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a1_0 = NAM_FMA(w6_0, x1_6, a1_0);
                    a2_0 = NAM_FMA(w6_0, x2_6, a2_0);
                    a3_0 = NAM_FMA(w6_0, x3_6, a3_0);
                    a4_0 = NAM_FMA(w6_0, x4_6, a4_0);
                    a5_0 = NAM_FMA(w6_0, x5_6, a5_0);
                    a6_0 = NAM_FMA(w6_0, x6_6, a6_0);
                    a7_0 = NAM_FMA(w6_0, x7_6, a7_0);
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                    a1_0 = NAM_FMA(w7_0, x1_7, a1_0);
                    a2_0 = NAM_FMA(w7_0, x2_7, a2_0);
                    a3_0 = NAM_FMA(w7_0, x3_7, a3_0);
                    a4_0 = NAM_FMA(w7_0, x4_7, a4_0);
                    a5_0 = NAM_FMA(w7_0, x5_7, a5_0);
                    a6_0 = NAM_FMA(w7_0, x6_7, a6_0);
                    a7_0 = NAM_FMA(w7_0, x7_7, a7_0);
                }
                wk += 8;
            }
            y[(f + 0) * 1 + 0] = a0_0;
            y[(f + 1) * 1 + 0] = a1_0;
            y[(f + 2) * 1 + 0] = a2_0;
            y[(f + 3) * 1 + 0] = a3_0;
            y[(f + 4) * 1 + 0] = a4_0;
            y[(f + 5) * 1 + 0] = a5_0;
            y[(f + 6) * 1 + 0] = a6_0;
            y[(f + 7) * 1 + 0] = a7_0;
        }
    }
    for (; f < nf; f++) {
        {
            float a0_0 = hbias[0];
            const float* restrict wk = hw;
            for (int k = 0; k < 16; k++) {
                const float* restrict xk = hbuf + (f + k) * 8;
                {
                    float x0_0 = xk[0];
                    float x0_1 = xk[1];
                    float w0_0 = wk[0];
                    float w1_0 = wk[1];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_0), "+w"(x0_1), "+w"(w0_0), "+w"(w1_0));
#endif
                    a0_0 = NAM_FMA(w0_0, x0_0, a0_0);
                    a0_0 = NAM_FMA(w1_0, x0_1, a0_0);
                }
                {
                    float x0_2 = xk[2];
                    float x0_3 = xk[3];
                    float w2_0 = wk[2];
                    float w3_0 = wk[3];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_2), "+w"(x0_3), "+w"(w2_0), "+w"(w3_0));
#endif
                    a0_0 = NAM_FMA(w2_0, x0_2, a0_0);
                    a0_0 = NAM_FMA(w3_0, x0_3, a0_0);
                }
                {
                    float x0_4 = xk[4];
                    float x0_5 = xk[5];
                    float w4_0 = wk[4];
                    float w5_0 = wk[5];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_4), "+w"(x0_5), "+w"(w4_0), "+w"(w5_0));
#endif
                    a0_0 = NAM_FMA(w4_0, x0_4, a0_0);
                    a0_0 = NAM_FMA(w5_0, x0_5, a0_0);
                }
                {
                    float x0_6 = xk[6];
                    float x0_7 = xk[7];
                    float w6_0 = wk[6];
                    float w7_0 = wk[7];
#if NAM_PIN_FP
                    __asm__ volatile("" : "+w"(x0_6), "+w"(x0_7), "+w"(w6_0), "+w"(w7_0));
#endif
                    a0_0 = NAM_FMA(w6_0, x0_6, a0_0);
                    a0_0 = NAM_FMA(w7_0, x0_7, a0_0);
                }
                wk += 8;
            }
            y[(f + 0) * 1 + 0] = a0_0;
        }
    }
}

/* Point the layer descriptors at the instance's capture and ring state. */
static void nam_bind(nam_a2full_t* inst) {
    nam_a2full_state_t* const state = inst->state;
    const nam_a2full_weights_t* const wt = inst->weights;
    (void)state; (void)wt;
    { nam_a2full_layer_t* const d = inst->la0_layers;
        d[0].w = wt->la0_w + 8; d[0].rb = state->la0_l0_rb; d[0].out = state->la0_l1_rb; d[0].cols = 5 + NAM_A2FULL_MAX_BUFFER_SIZE; d[0].dil = 1; d[0].out_cols = 15 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[1].w = wt->la0_w + 480; d[1].rb = state->la0_l1_rb; d[1].out = state->la0_l2_rb; d[1].cols = 15 + NAM_A2FULL_MAX_BUFFER_SIZE; d[1].dil = 3; d[1].out_cols = 35 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[2].w = wt->la0_w + 952; d[2].rb = state->la0_l2_rb; d[2].out = state->la0_l3_rb; d[2].cols = 35 + NAM_A2FULL_MAX_BUFFER_SIZE; d[2].dil = 7; d[2].out_cols = 85 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[3].w = wt->la0_w + 1424; d[3].rb = state->la0_l3_rb; d[3].out = state->la0_l4_rb; d[3].cols = 85 + NAM_A2FULL_MAX_BUFFER_SIZE; d[3].dil = 17; d[3].out_cols = 205 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[4].w = wt->la0_w + 1896; d[4].rb = state->la0_l4_rb; d[4].out = state->la0_l5_rb; d[4].cols = 205 + NAM_A2FULL_MAX_BUFFER_SIZE; d[4].dil = 41; d[4].out_cols = 505 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[5].w = wt->la0_w + 2368; d[5].rb = state->la0_l5_rb; d[5].out = state->la0_l6_rb; d[5].cols = 505 + NAM_A2FULL_MAX_BUFFER_SIZE; d[5].dil = 101; d[5].out_cols = 1195 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[6].w = wt->la0_w + 2840; d[6].rb = state->la0_l6_rb; d[6].out = state->la0_l7_rb; d[6].cols = 1195 + NAM_A2FULL_MAX_BUFFER_SIZE; d[6].dil = 239; d[6].out_cols = 5 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[7].w = wt->la0_w + 3312; d[7].rb = state->la0_l7_rb; d[7].out = state->la0_l8_rb; d[7].cols = 5 + NAM_A2FULL_MAX_BUFFER_SIZE; d[7].dil = 1; d[7].out_cols = 15 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[8].w = wt->la0_w + 3784; d[8].rb = state->la0_l8_rb; d[8].out = state->la0_l9_rb; d[8].cols = 15 + NAM_A2FULL_MAX_BUFFER_SIZE; d[8].dil = 3; d[8].out_cols = 35 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[9].w = wt->la0_w + 4256; d[9].rb = state->la0_l9_rb; d[9].out = state->la0_l10_rb; d[9].cols = 35 + NAM_A2FULL_MAX_BUFFER_SIZE; d[9].dil = 7; d[9].out_cols = 85 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[10].w = wt->la0_w + 4728; d[10].rb = state->la0_l10_rb; d[10].out = state->la0_l11_rb; d[10].cols = 85 + NAM_A2FULL_MAX_BUFFER_SIZE; d[10].dil = 17; d[10].out_cols = 205 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[11].w = wt->la0_w + 5200; d[11].rb = state->la0_l11_rb; d[11].out = state->la0_l12_rb; d[11].cols = 205 + NAM_A2FULL_MAX_BUFFER_SIZE; d[11].dil = 41; d[11].out_cols = 505 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[12].w = wt->la0_w + 5672; d[12].rb = state->la0_l12_rb; d[12].out = state->la0_l13_rb; d[12].cols = 505 + NAM_A2FULL_MAX_BUFFER_SIZE; d[12].dil = 101; d[12].out_cols = 1195 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[13].w = wt->la0_w + 6144; d[13].rb = state->la0_l13_rb; d[13].out = state->la0_l14_rb; d[13].cols = 1195 + NAM_A2FULL_MAX_BUFFER_SIZE; d[13].dil = 239; d[13].out_cols = 14 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[14].w = wt->la0_w + 6616; d[14].rb = state->la0_l14_rb; d[14].out = state->la0_l15_rb; d[14].cols = 14 + NAM_A2FULL_MAX_BUFFER_SIZE; d[14].dil = 1; d[14].out_cols = 182 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[15].w = wt->la0_w + 7664; d[15].rb = state->la0_l15_rb; d[15].out = state->la0_l16_rb; d[15].cols = 182 + NAM_A2FULL_MAX_BUFFER_SIZE; d[15].dil = 13; d[15].out_cols = 5 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[16].w = wt->la0_w + 8712; d[16].rb = state->la0_l16_rb; d[16].out = state->la0_l17_rb; d[16].cols = 5 + NAM_A2FULL_MAX_BUFFER_SIZE; d[16].dil = 1; d[16].out_cols = 15 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[17].w = wt->la0_w + 9184; d[17].rb = state->la0_l17_rb; d[17].out = state->la0_l18_rb; d[17].cols = 15 + NAM_A2FULL_MAX_BUFFER_SIZE; d[17].dil = 3; d[17].out_cols = 35 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[18].w = wt->la0_w + 9656; d[18].rb = state->la0_l18_rb; d[18].out = state->la0_l19_rb; d[18].cols = 35 + NAM_A2FULL_MAX_BUFFER_SIZE; d[18].dil = 7; d[18].out_cols = 85 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[19].w = wt->la0_w + 10128; d[19].rb = state->la0_l19_rb; d[19].out = state->la0_l20_rb; d[19].cols = 85 + NAM_A2FULL_MAX_BUFFER_SIZE; d[19].dil = 17; d[19].out_cols = 205 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[20].w = wt->la0_w + 10600; d[20].rb = state->la0_l20_rb; d[20].out = state->la0_l21_rb; d[20].cols = 205 + NAM_A2FULL_MAX_BUFFER_SIZE; d[20].dil = 41; d[20].out_cols = 505 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[21].w = wt->la0_w + 11072; d[21].rb = state->la0_l21_rb; d[21].out = state->la0_l22_rb; d[21].cols = 505 + NAM_A2FULL_MAX_BUFFER_SIZE; d[21].dil = 101; d[21].out_cols = 1195 + NAM_A2FULL_MAX_BUFFER_SIZE;
        d[22].w = wt->la0_w + 11544; d[22].rb = state->la0_l22_rb; d[22].out = 0; d[22].cols = 1195 + NAM_A2FULL_MAX_BUFFER_SIZE; d[22].dil = 239; d[22].out_cols = 0;
        memset(&d[23], 0, sizeof(d[23]));
    }
}

void nam_a2full_reset(nam_a2full_t* inst) {
    memset(inst->state, 0, sizeof(*inst->state));
    memset(inst->la0_hbuf, 0, sizeof(inst->la0_hbuf));
    for (int l = 0; l < 23; l++) inst->la0_layers[l].wp = 0;
}

void nam_a2full_set_weights(nam_a2full_t* inst, const nam_a2full_weights_t* weights) {
    inst->weights = weights;
    nam_bind(inst);
}

void nam_a2full_init(nam_a2full_t* inst, const nam_a2full_weights_t* weights, nam_a2full_state_t* state) {
    inst->weights = weights;
    inst->state = state;
    nam_bind(inst);
    nam_a2full_reset(inst);
}

void nam_a2full_process(nam_a2full_t* inst, const float* const* input, float* const* output, int num_frames) {
    nam_a2full_state_t* const state = inst->state;
    const nam_a2full_weights_t* const wt = inst->weights;
    const int nf = num_frames;
    const float* restrict cond = input[0];
    nam_blk_t blk;
    blk.cond = cond;
    blk.nf = nf;

    /* ===== Layer array 0 ===== */
    {
        const float* restrict W = wt->la0_w;
        NAM_OPAQUE(W);
        /* Rechannel 1 -> 8 into layer 0's ring */
        {
            float* restrict rb = state->la0_l0_rb;
            const int cols = (5 + NAM_A2FULL_MAX_BUFFER_SIZE);
            int col = inst->la0_layers[0].wp;
            for (int f = 0; f < nf; f++) {
                const float* s = &cond[f * 1];
                const float v0 = W[0] * s[0];
                const float v1 = W[1] * s[0];
                const float v2 = W[2] * s[0];
                const float v3 = W[3] * s[0];
                const float v4 = W[4] * s[0];
                const float v5 = W[5] * s[0];
                const float v6 = W[6] * s[0];
                const float v7 = W[7] * s[0];
                rb[col * 8 + 0] = v0;
                rb[col * 8 + 1] = v1;
                rb[col * 8 + 2] = v2;
                rb[col * 8 + 3] = v3;
                rb[col * 8 + 4] = v4;
                rb[col * 8 + 5] = v5;
                rb[col * 8 + 6] = v6;
                rb[col * 8 + 7] = v7;
                if (col < NAM_A2FULL_MAX_BUFFER_SIZE) {
                    rb[(col + cols) * 8 + 0] = v0;
                    rb[(col + cols) * 8 + 1] = v1;
                    rb[(col + cols) * 8 + 2] = v2;
                    rb[(col + cols) * 8 + 3] = v3;
                    rb[(col + cols) * 8 + 4] = v4;
                    rb[(col + cols) * 8 + 5] = v5;
                    rb[(col + cols) * 8 + 6] = v6;
                    rb[(col + cols) * 8 + 7] = v7;
                }
                if (++col == cols) col = 0;
            }
        }
        memset(inst->la0_hbuf + 120, 0, (size_t)nf * 8 * sizeof(float));
        blk.head = inst->la0_hbuf + 120;
        nam_la0_layer_k6(&inst->la0_layers[0], &blk);
        nam_la0_layer_k6(&inst->la0_layers[1], &blk);
        nam_la0_layer_k6(&inst->la0_layers[2], &blk);
        nam_la0_layer_k6(&inst->la0_layers[3], &blk);
        nam_la0_layer_k6(&inst->la0_layers[4], &blk);
        nam_la0_layer_k6(&inst->la0_layers[5], &blk);
        nam_la0_layer_k6(&inst->la0_layers[6], &blk);
        nam_la0_layer_k6(&inst->la0_layers[7], &blk);
        nam_la0_layer_k6(&inst->la0_layers[8], &blk);
        nam_la0_layer_k6(&inst->la0_layers[9], &blk);
        nam_la0_layer_k6(&inst->la0_layers[10], &blk);
        nam_la0_layer_k6(&inst->la0_layers[11], &blk);
        nam_la0_layer_k6(&inst->la0_layers[12], &blk);
        nam_la0_layer_k6(&inst->la0_layers[13], &blk);
        nam_la0_layer_k15(&inst->la0_layers[14], &blk);
        nam_la0_layer_k15(&inst->la0_layers[15], &blk);
        nam_la0_layer_k6(&inst->la0_layers[16], &blk);
        nam_la0_layer_k6(&inst->la0_layers[17], &blk);
        nam_la0_layer_k6(&inst->la0_layers[18], &blk);
        nam_la0_layer_k6(&inst->la0_layers[19], &blk);
        nam_la0_layer_k6(&inst->la0_layers[20], &blk);
        nam_la0_layer_k6(&inst->la0_layers[21], &blk);
        nam_la0_layer_k6(&inst->la0_layers[22], &blk);
        nam_la0_head(W + 12016, inst->la0_hbuf, inst->la0_hout, nf);
        nam_la0_hshift(inst->la0_hbuf, nf);
    }

    {
        const float hs = wt->head_scale;
        const float* restrict hout = inst->la0_hout;
        for (int f = 0; f < nf; f++)
            output[0][f] = hs * hout[f * 1 + 0];
    }
}

void nam_a2full_prewarm(nam_a2full_t* inst) {
    /* The network is feed-forward. For a held input every tap of a
     * settled layer sees the same column. Run the normal kernel once,
     * then spread its residual across the next ring and its mirror. */
    const float zero = 0.0f;
    float head[8] = {0};
    const nam_blk_t blk = {&zero, head, 1};
    nam_a2full_layer_t* const layers = inst->la0_layers;
    for (int l = 0; l < 23; ++l) layers[l].wp = 0;
    float* column = inst->state->la0_l0_rb;
    for (int ch = 0; ch < 8; ++ch) column[ch] = inst->weights->la0_w[ch] * zero;
    for (int l = 0; l < 23; ++l) {
        nam_a2full_layer_t* const d = &layers[l];
        for (int i = 1; i < d->cols + NAM_A2FULL_MAX_BUFFER_SIZE; ++i)
            memcpy(column + i * 8, column, sizeof(head));
        if (l == 14 || l == 15) nam_la0_layer_k15(d, &blk);
        else nam_la0_layer_k6(d, &blk);
        d->wp = NAM_A2FULL_PREWARM_SAMPLES % d->cols;
        column = d->out;
    }
    for (int i = 0; i < 15; ++i)
        memcpy(inst->la0_hbuf + i * 8, head, sizeof(head));
}

/* ===== Dynamic weight loader (C++ set_weights_ order) ===== */
/* conv: for out i, for in j, for tap k -> dst[(k * cin + j) * cout + i] */
static void nam_ld_conv(float* dst, const float** src, int cin, int cout, int taps) {
    const float* w = *src;
    for (int i = 0; i < cout; i++)
        for (int j = 0; j < cin; j++)
            for (int k = 0; k < taps; k++)
                dst[(k * cin + j) * cout + i] = *w++;
    *src = w;
}
static void nam_ld_copy(float* dst, const float** src, int n) {
    memcpy(dst, *src, (size_t)n * sizeof(float));
    *src += n;
}

int nam_a2full_load_weights(nam_a2full_weights_t* dst, const float* weights, int num_weights) {
    if (num_weights != 12146) return -1;
    const float* w = weights;
    nam_ld_conv(dst->la0_w + 0, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 8, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 392, &w, 8);
    nam_ld_conv(dst->la0_w + 400, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 408, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 472, &w, 8);
    nam_ld_conv(dst->la0_w + 480, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 864, &w, 8);
    nam_ld_conv(dst->la0_w + 872, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 880, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 944, &w, 8);
    nam_ld_conv(dst->la0_w + 952, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 1336, &w, 8);
    nam_ld_conv(dst->la0_w + 1344, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 1352, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 1416, &w, 8);
    nam_ld_conv(dst->la0_w + 1424, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 1808, &w, 8);
    nam_ld_conv(dst->la0_w + 1816, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 1824, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 1888, &w, 8);
    nam_ld_conv(dst->la0_w + 1896, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 2280, &w, 8);
    nam_ld_conv(dst->la0_w + 2288, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 2296, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 2360, &w, 8);
    nam_ld_conv(dst->la0_w + 2368, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 2752, &w, 8);
    nam_ld_conv(dst->la0_w + 2760, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 2768, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 2832, &w, 8);
    nam_ld_conv(dst->la0_w + 2840, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 3224, &w, 8);
    nam_ld_conv(dst->la0_w + 3232, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 3240, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 3304, &w, 8);
    nam_ld_conv(dst->la0_w + 3312, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 3696, &w, 8);
    nam_ld_conv(dst->la0_w + 3704, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 3712, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 3776, &w, 8);
    nam_ld_conv(dst->la0_w + 3784, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 4168, &w, 8);
    nam_ld_conv(dst->la0_w + 4176, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 4184, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 4248, &w, 8);
    nam_ld_conv(dst->la0_w + 4256, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 4640, &w, 8);
    nam_ld_conv(dst->la0_w + 4648, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 4656, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 4720, &w, 8);
    nam_ld_conv(dst->la0_w + 4728, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 5112, &w, 8);
    nam_ld_conv(dst->la0_w + 5120, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 5128, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 5192, &w, 8);
    nam_ld_conv(dst->la0_w + 5200, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 5584, &w, 8);
    nam_ld_conv(dst->la0_w + 5592, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 5600, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 5664, &w, 8);
    nam_ld_conv(dst->la0_w + 5672, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 6056, &w, 8);
    nam_ld_conv(dst->la0_w + 6064, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 6072, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 6136, &w, 8);
    nam_ld_conv(dst->la0_w + 6144, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 6528, &w, 8);
    nam_ld_conv(dst->la0_w + 6536, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 6544, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 6608, &w, 8);
    nam_ld_conv(dst->la0_w + 6616, &w, 8, 8, 15);
    nam_ld_copy(dst->la0_w + 7576, &w, 8);
    nam_ld_conv(dst->la0_w + 7584, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 7592, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 7656, &w, 8);
    nam_ld_conv(dst->la0_w + 7664, &w, 8, 8, 15);
    nam_ld_copy(dst->la0_w + 8624, &w, 8);
    nam_ld_conv(dst->la0_w + 8632, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 8640, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 8704, &w, 8);
    nam_ld_conv(dst->la0_w + 8712, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 9096, &w, 8);
    nam_ld_conv(dst->la0_w + 9104, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 9112, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 9176, &w, 8);
    nam_ld_conv(dst->la0_w + 9184, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 9568, &w, 8);
    nam_ld_conv(dst->la0_w + 9576, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 9584, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 9648, &w, 8);
    nam_ld_conv(dst->la0_w + 9656, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 10040, &w, 8);
    nam_ld_conv(dst->la0_w + 10048, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 10056, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 10120, &w, 8);
    nam_ld_conv(dst->la0_w + 10128, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 10512, &w, 8);
    nam_ld_conv(dst->la0_w + 10520, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 10528, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 10592, &w, 8);
    nam_ld_conv(dst->la0_w + 10600, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 10984, &w, 8);
    nam_ld_conv(dst->la0_w + 10992, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 11000, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 11064, &w, 8);
    nam_ld_conv(dst->la0_w + 11072, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 11456, &w, 8);
    nam_ld_conv(dst->la0_w + 11464, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 11472, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 11536, &w, 8);
    nam_ld_conv(dst->la0_w + 11544, &w, 8, 8, 6);
    nam_ld_copy(dst->la0_w + 11928, &w, 8);
    nam_ld_conv(dst->la0_w + 11936, &w, 1, 8, 1);
    nam_ld_conv(dst->la0_w + 11944, &w, 8, 8, 1);
    nam_ld_copy(dst->la0_w + 12008, &w, 8);
    nam_ld_conv(dst->la0_w + 12016, &w, 8, 1, 16);
    nam_ld_copy(dst->la0_w + 12144, &w, 1);
    dst->head_scale = *w++;
    return 0;
}
