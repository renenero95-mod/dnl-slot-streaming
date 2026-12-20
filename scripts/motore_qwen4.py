#!/usr/bin/env python3
"""
DNL Qwen4-35B-A3B Engine v5.0 — BF16, INT8 (dnl_q8_per_row_v1) & INT4 (dnl_q4_g32_v1), 4-Slot Unified Streaming, NEON + ARM SDOT + Persistent Pool + Batch Prefill + Multimodal Vision/Video (mRoPE 3D).
"""
import argparse, ctypes, gc, hashlib, json, math, os, platform, re, shutil, struct, subprocess, sys, threading, time
import numpy as np

MODEL_DIR_DEFAULT = os.path.expanduser("~/dnl/Qwen4-35B-A3B")
_REAL_DIR = os.path.dirname(os.path.realpath(__file__))
_DNL_HOME = os.path.expanduser("~/dnl")
KERN_DIR = _DNL_HOME if ("/storage/" in _REAL_DIR or "/sdcard/" in _REAL_DIR) else _REAL_DIR

C_SRC = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define USE_NEON 1
#else
#define USE_NEON 0
#endif

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float dot_bf16_f32(const uint16_t *row, const float *x, int cols) {
#if USE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 7 < cols; c += 8) {
        uint16x8_t bw = vld1q_u16(row + c);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + c));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + c + 4));
    }
    float32x4_t acc = vaddq_f32(acc0, acc1);
    float sum = vaddvq_f32(acc);
    for (; c < cols; c++) sum += bf16_to_f32(row[c]) * x[c];
    return sum;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int c = 0;
    for (; c + 3 < cols; c += 4) {
        s0 += bf16_to_f32(row[c])     * x[c];
        s1 += bf16_to_f32(row[c + 1]) * x[c + 1];
        s2 += bf16_to_f32(row[c + 2]) * x[c + 2];
        s3 += bf16_to_f32(row[c + 3]) * x[c + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; c < cols; c++) sum += bf16_to_f32(row[c]) * x[c];
    return sum;
#endif
}

static inline void dot_bf16_f32_4tok(
    const uint16_t *row,
    const float *x0, const float *x1, const float *x2, const float *x3,
    int cols, float out4[4]
) {
#if USE_NEON
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 7 < cols; c += 8) {
        uint16x8_t bw = vld1q_u16(row + c);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
        float32x4_t v00 = vld1q_f32(x0 + c), v01 = vld1q_f32(x0 + c + 4);
        float32x4_t v10 = vld1q_f32(x1 + c), v11 = vld1q_f32(x1 + c + 4);
        float32x4_t v20 = vld1q_f32(x2 + c), v21 = vld1q_f32(x2 + c + 4);
        float32x4_t v30 = vld1q_f32(x3 + c), v31 = vld1q_f32(x3 + c + 4);
        a00 = vfmaq_f32(a00, w0, v00); a01 = vfmaq_f32(a01, w1, v01);
        a10 = vfmaq_f32(a10, w0, v10); a11 = vfmaq_f32(a11, w1, v11);
        a20 = vfmaq_f32(a20, w0, v20); a21 = vfmaq_f32(a21, w1, v21);
        a30 = vfmaq_f32(a30, w0, v30); a31 = vfmaq_f32(a31, w1, v31);
    }
    float s0 = vaddvq_f32(vaddq_f32(a00, a01));
    float s1 = vaddvq_f32(vaddq_f32(a10, a11));
    float s2 = vaddvq_f32(vaddq_f32(a20, a21));
    float s3 = vaddvq_f32(vaddq_f32(a30, a31));
    for (; c < cols; c++) {
        float w = bf16_to_f32(row[c]);
        s0 += w * x0[c]; s1 += w * x1[c]; s2 += w * x2[c]; s3 += w * x3[c];
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < cols; c++) {
        float w = bf16_to_f32(row[c]);
        s0 += w * x0[c]; s1 += w * x1[c]; s2 += w * x2[c]; s3 += w * x3[c];
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
#endif
}

/* Persistent worker pool (anti-deadlock) */
#define MAX_POOL_W 8
typedef void (*PoolFn)(int tid, int nthreads, void *ctx);
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_go = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;
static pthread_t g_th[MAX_POOL_W];
static int g_pool_n = 0;
static PoolFn g_fn = NULL;
static void *g_ctx = NULL;
static int g_active_n = 1;
static uint64_t g_epoch = 0;
static int g_done_cnt = 0;

static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t my_ep = 0;
    for (;;) {
        pthread_mutex_lock(&g_mu);
        while (g_epoch == my_ep) pthread_cond_wait(&g_cv_go, &g_mu);
        my_ep = g_epoch;
        PoolFn fn = g_fn;
        void *ctx = g_ctx;
        int n = g_active_n;
        pthread_mutex_unlock(&g_mu);

        if (tid < n && fn) fn(tid, n, ctx);

        pthread_mutex_lock(&g_mu);
        g_done_cnt++;
        if (g_done_cnt >= g_pool_n) pthread_cond_signal(&g_cv_done);
        pthread_mutex_unlock(&g_mu);
    }
    return NULL;
}

static void ensure_pool(int want) {
    if (want > MAX_POOL_W) want = MAX_POOL_W;
    if (g_pool_n >= want - 1) return;
    pthread_mutex_lock(&g_mu);
    while (g_pool_n < want - 1) {
        int tid = g_pool_n + 1;
        pthread_create(&g_th[g_pool_n], NULL, pool_worker, (void *)(intptr_t)tid);
        g_pool_n++;
    }
    pthread_mutex_unlock(&g_mu);
}

static void pool_run(PoolFn fn, int nthreads, void *ctx) {
    if (nthreads <= 1) { fn(0, 1, ctx); return; }
    if (nthreads > MAX_POOL_W + 1) nthreads = MAX_POOL_W + 1;
    ensure_pool(nthreads);
    int n = (nthreads <= g_pool_n + 1) ? nthreads : (g_pool_n + 1);
    pthread_mutex_lock(&g_mu);
    g_fn = fn;
    g_ctx = ctx;
    g_active_n = n;
    g_done_cnt = 0;
    g_epoch++;
    pthread_cond_broadcast(&g_cv_go);
    pthread_mutex_unlock(&g_mu);

    fn(0, n, ctx);

    pthread_mutex_lock(&g_mu);
    while (g_done_cnt < g_pool_n) pthread_cond_wait(&g_cv_done, &g_mu);
    pthread_mutex_unlock(&g_mu);
}

typedef struct {
    const uint16_t *w;
    const float *X;
    float *Y;
    int M, rows, cols;
} MatmulCtx;

static void matmul_task(int tid, int nthreads, void *arg) {
    MatmulCtx *c = (MatmulCtx *)arg;
    int step = (c->rows + nthreads - 1) / nthreads;
    int r0 = tid * step;
    if (r0 >= c->rows) return;
    int r1 = r0 + step;
    if (r1 > c->rows) r1 = c->rows;
    const int cols = c->cols, rows = c->rows, M = c->M;
    if (M == 1) {
        for (int r = r0; r < r1; r++) {
            c->Y[r] = dot_bf16_f32(c->w + (size_t)r * cols, c->X, cols);
        }
        return;
    }
    for (int r = r0; r < r1; r++) {
        const uint16_t *row = c->w + (size_t)r * cols;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            float out4[4];
            dot_bf16_f32_4tok(
                row,
                c->X + (size_t)m * cols, c->X + (size_t)(m + 1) * cols,
                c->X + (size_t)(m + 2) * cols, c->X + (size_t)(m + 3) * cols,
                cols, out4
            );
            c->Y[(size_t)m * rows + r] = out4[0];
            c->Y[(size_t)(m + 1) * rows + r] = out4[1];
            c->Y[(size_t)(m + 2) * rows + r] = out4[2];
            c->Y[(size_t)(m + 3) * rows + r] = out4[3];
        }
        for (; m < M; m++) {
            c->Y[(size_t)m * rows + r] = dot_bf16_f32(row, c->X + (size_t)m * cols, cols);
        }
    }
}

void bf16_matvec(const uint16_t *w, const float *x, float *y, int rows, int cols, int nthreads) {
    MatmulCtx ctx = {w, x, y, 1, rows, cols};
    if (nthreads <= 1 || rows < 64) { matmul_task(0, 1, &ctx); return; }
    pool_run(matmul_task, nthreads, &ctx);
}

void bf16_matmul(const uint16_t *w, const float *X, float *Y, int M, int rows, int cols, int nthreads) {
    MatmulCtx ctx = {w, X, Y, M, rows, cols};
    if (nthreads <= 1 || rows < 32) { matmul_task(0, 1, &ctx); return; }
    pool_run(matmul_task, nthreads, &ctx);
}

static void run_one_expert_tok(
    const uint16_t *gk, const uint16_t *uk, const uint16_t *dk,
    const float *x, float wk, float *out, float *act,
    int hid, int inter, int gu_t, int dn_t
) {
    if (gu_t) {
        float *sg = act;
        float *su = act + inter;
        memset(sg, 0, (size_t)(2 * inter) * sizeof(float));
        for (int c = 0; c < hid; c++) {
            float xc = x[c];
            const uint16_t *row = gk + (size_t)c * (2 * inter);
            for (int i = 0; i < inter; i++) {
                sg[i] += bf16_to_f32(row[i]) * xc;
                su[i] += bf16_to_f32(row[inter + i]) * xc;
            }
        }
        for (int i = 0; i < inter; i++) {
            float g = sg[i];
            act[i] = (g / (1.0f + expf(-g))) * su[i];
        }
    } else {
        for (int i = 0; i < inter; i++) {
            float g = dot_bf16_f32(gk + (size_t)i * hid, x, hid);
            float u = dot_bf16_f32(uk + (size_t)i * hid, x, hid);
            act[i] = (g / (1.0f + expf(-g))) * u;
        }
    }
    if (dn_t) {
        memset(out, 0, (size_t)hid * sizeof(float));
        for (int i = 0; i < inter; i++) {
            float ai = act[i] * wk;
            const uint16_t *row = dk + (size_t)i * hid;
            for (int r = 0; r < hid; r++) out[r] += bf16_to_f32(row[r]) * ai;
        }
    } else {
        for (int r = 0; r < hid; r++) {
            out[r] = dot_bf16_f32(dk + (size_t)r * inter, act, inter) * wk;
        }
    }
}

typedef struct {
    const uint16_t *gu, *dn;
    const float *x, *weights;
    float *part_out, *tmp_act;
    int k_num, hid, inter, gu_t, dn_t;
} MoeCtx;

static void moe_task(int tid, int nthreads, void *arg) {
    MoeCtx *c = (MoeCtx *)arg;
    const int hid = c->hid, inter = c->inter;
    for (int k = tid; k < c->k_num; k += nthreads) {
        const uint16_t *gk = c->gu + (size_t)k * (2 * inter) * hid;
        const uint16_t *uk = gk + (size_t)inter * hid;
        const uint16_t *dk = c->dn + (size_t)k * hid * inter;
        float *act = c->tmp_act + (size_t)k * 2 * inter;
        float *out = c->part_out + (size_t)k * hid;
        run_one_expert_tok(gk, uk, dk, c->x, c->weights[k], out, act, hid, inter, c->gu_t, c->dn_t);
    }
}

void bf16_moe_experts(
    const uint16_t *gu, const uint16_t *dn, const float *x,
    const float *weights, float *out, float *scratch,
    int k_num, int hid, int inter, int nthreads, int gu_t, int dn_t
) {
    float *part_out = scratch;
    float *tmp_act = scratch + (size_t)k_num * hid;
    MoeCtx ctx = {gu, dn, x, weights, part_out, tmp_act, k_num, hid, inter, gu_t, dn_t};
    int nt = (nthreads > k_num) ? k_num : nthreads;
    if (nt < 1) nt = 1;
    pool_run(moe_task, nt, &ctx);
    memset(out, 0, (size_t)hid * sizeof(float));
    for (int k = 0; k < k_num; k++) {
        const float *pk = part_out + (size_t)k * hid;
        for (int r = 0; r < hid; r++) out[r] += pk[r];
    }
}

typedef struct {
    const uint16_t *gu, *dn;
    const float *X, *tok_w;
    const int *exp_off, *tok_idx;
    float *th_out, *th_act;
    int n_exp, T, hid, inter, gu_t, dn_t, act_stride;
} MoeBatchCtx;

static void moe_batch_task(int tid, int nthreads, void *arg) {
    MoeBatchCtx *c = (MoeBatchCtx *)arg;
    const int hid = c->hid, inter = c->inter, T = c->T;
    float *my_out = c->th_out + (size_t)tid * T * hid;
    float *my_act = c->th_act + (size_t)tid * c->act_stride;
    memset(my_out, 0, (size_t)T * hid * sizeof(float));
    for (int e = tid; e < c->n_exp; e += nthreads) {
        int s = c->exp_off[e], en = c->exp_off[e + 1];
        int m = en - s;
        if (m <= 0) continue;
        const uint16_t *gk = c->gu + (size_t)e * (2 * inter) * hid;
        const uint16_t *uk = gk + (size_t)inter * hid;
        const uint16_t *dk = c->dn + (size_t)e * hid * inter;
        if (!c->gu_t && !c->dn_t) {
            float *act = my_act;
            for (int i = 0; i < inter; i++) {
                const uint16_t *gr = gk + (size_t)i * hid;
                const uint16_t *ur = uk + (size_t)i * hid;
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float g4[4], u4[4];
                    const float *x0 = c->X + (size_t)c->tok_idx[s + j] * hid;
                    const float *x1 = c->X + (size_t)c->tok_idx[s + j + 1] * hid;
                    const float *x2 = c->X + (size_t)c->tok_idx[s + j + 2] * hid;
                    const float *x3 = c->X + (size_t)c->tok_idx[s + j + 3] * hid;
                    dot_bf16_f32_4tok(gr, x0, x1, x2, x3, hid, g4);
                    dot_bf16_f32_4tok(ur, x0, x1, x2, x3, hid, u4);
                    for (int q = 0; q < 4; q++) {
                        float g = g4[q];
                        act[(size_t)(j + q) * inter + i] = (g / (1.0f + expf(-g))) * u4[q];
                    }
                }
                for (; j < m; j++) {
                    const float *xp = c->X + (size_t)c->tok_idx[s + j] * hid;
                    float g = dot_bf16_f32(gr, xp, hid);
                    float u = dot_bf16_f32(ur, xp, hid);
                    act[(size_t)j * inter + i] = (g / (1.0f + expf(-g))) * u;
                }
            }
            for (int r = 0; r < hid; r++) {
                const uint16_t *dr = dk + (size_t)r * inter;
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float y4[4];
                    dot_bf16_f32_4tok(
                        dr,
                        act + (size_t)j * inter, act + (size_t)(j + 1) * inter,
                        act + (size_t)(j + 2) * inter, act + (size_t)(j + 3) * inter,
                        inter, y4
                    );
                    for (int q = 0; q < 4; q++) {
                        int ti = c->tok_idx[s + j + q];
                        my_out[(size_t)ti * hid + r] += y4[q] * c->tok_w[s + j + q];
                    }
                }
                for (; j < m; j++) {
                    float y = dot_bf16_f32(dr, act + (size_t)j * inter, inter);
                    int ti = c->tok_idx[s + j];
                    my_out[(size_t)ti * hid + r] += y * c->tok_w[s + j];
                }
            }
        } else {
            float *tmp_one = my_act + (size_t)2 * inter;
            for (int j = 0; j < m; j++) {
                int ti = c->tok_idx[s + j];
                run_one_expert_tok(gk, uk, dk, c->X + (size_t)ti * hid, c->tok_w[s + j], tmp_one, my_act, hid, inter, c->gu_t, c->dn_t);
                float *dst = my_out + (size_t)ti * hid;
                for (int r = 0; r < hid; r++) dst[r] += tmp_one[r];
            }
        }
    }
}

void bf16_moe_batch(
    const uint16_t *gu, const uint16_t *dn, const float *X,
    const int *exp_off, const int *tok_idx, const float *tok_w,
    float *out, float *scratch,
    int n_exp, int T, int hid, int inter, int nthreads, int gu_t, int dn_t
) {
    int nt = (nthreads > n_exp) ? n_exp : nthreads;
    if (nt < 1) nt = 1;
    if (nt > MAX_POOL_W + 1) nt = MAX_POOL_W + 1;
    int act_stride = T * inter + hid + 2 * inter;
    float *th_out = scratch;
    float *th_act = scratch + (size_t)nt * T * hid;
    MoeBatchCtx ctx = {gu, dn, X, tok_w, exp_off, tok_idx, th_out, th_act, n_exp, T, hid, inter, gu_t, dn_t, act_stride};
    pool_run(moe_batch_task, nt, &ctx);
    for (int t = 0; t < nt; t++) {
        const float *po = th_out + (size_t)t * T * hid;
        for (int i = 0; i < T * hid; i++) out[i] += po[i];
    }
}

/* ---------- INT8 per-row symmetric (dnl_q8_per_row_v1) NEON + ARM SDOT kernels ---------- */
#define I8_STACK_COLS 16384

int i8_has_sdot(void) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

static inline void quant_f32_g32(const float *x, int cols, int8_t *xq, float *xs) {
    int ng = (cols + 31) >> 5;
#if USE_NEON
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vmhalf = vdupq_n_f32(-0.5f);
    const int32x4_t vmax127 = vdupq_n_s32(127);
    const int32x4_t vmin127 = vdupq_n_s32(-127);
#endif
    for (int g = 0; g < ng; g++) {
        int base = g << 5;
        int lim = cols - base;
        if (lim > 32) lim = 32;
#if USE_NEON
        if (lim == 32) {
            const float *xp = x + base;
            float32x4_t f0 = vld1q_f32(xp);
            float32x4_t f1 = vld1q_f32(xp + 4);
            float32x4_t f2 = vld1q_f32(xp + 8);
            float32x4_t f3 = vld1q_f32(xp + 12);
            float32x4_t f4 = vld1q_f32(xp + 16);
            float32x4_t f5 = vld1q_f32(xp + 20);
            float32x4_t f6 = vld1q_f32(xp + 24);
            float32x4_t f7 = vld1q_f32(xp + 28);
            float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1)), vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3)));
            float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5)), vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7)));
            float mx = vmaxvq_f32(vmaxq_f32(m0, m1));
            float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            xs[g] = mx * (1.0f / 127.0f);
            float32x4_t vinv = vdupq_n_f32(inv);
            int8_t *qp = xq + base;
            float32x4_t arr[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
            int16x8_t p16[2];
            for (int b = 0; b < 2; b++) {
                float32x4_t a0 = vmulq_f32(arr[b * 4 + 0], vinv);
                float32x4_t a1 = vmulq_f32(arr[b * 4 + 1], vinv);
                float32x4_t a2 = vmulq_f32(arr[b * 4 + 2], vinv);
                float32x4_t a3 = vmulq_f32(arr[b * 4 + 3], vinv);
                int32x4_t r0 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(a0, vbslq_f32(vcgeq_f32(a0, vzero), vhalf, vmhalf))), vmin127), vmax127);
                int32x4_t r1 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(a1, vbslq_f32(vcgeq_f32(a1, vzero), vhalf, vmhalf))), vmin127), vmax127);
                int32x4_t r2 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(a2, vbslq_f32(vcgeq_f32(a2, vzero), vhalf, vmhalf))), vmin127), vmax127);
                int32x4_t r3 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(a3, vbslq_f32(vcgeq_f32(a3, vzero), vhalf, vmhalf))), vmin127), vmax127);
                int16x8_t lo = vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1));
                int16x8_t hi = vcombine_s16(vqmovn_s32(r2), vqmovn_s32(r3));
                p16[0] = lo; p16[1] = hi;
                vst1q_s8(qp + b * 16, vcombine_s8(vqmovn_s16(p16[0]), vqmovn_s16(p16[1])));
            }
            continue;
        }
#endif
        float mx = 0.0f;
        for (int k = 0; k < lim; k++) {
            float v = fabsf(x[base + k]);
            if (v > mx) mx = v;
        }
        float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        xs[g] = mx * (1.0f / 127.0f);
        for (int k = 0; k < lim; k++) {
            float s = x[base + k] * inv;
            int iv = (int)(s >= 0.0f ? s + 0.5f : s - 0.5f);
            if (iv > 127) iv = 127;
            else if (iv < -127) iv = -127;
            xq[base + k] = (int8_t)iv;
        }
    }
}

static inline float dot_i8_sdot(const int8_t *w, const int8_t *xq, const float *xs, int cols) {
    int i = 0;
    int g = 0;
    float sum = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc_f = vdupq_n_f32(0.0f);
    for (; i + 31 < cols; i += 32, g++) {
        int8x16_t w0 = vld1q_s8(w + i);
        int8x16_t w1 = vld1q_s8(w + i + 16);
        int32x4_t acc_i = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq + i));
        acc_i = vdotq_s32(acc_i, w1, vld1q_s8(xq + i + 16));
        acc_f = vfmaq_f32(acc_f, vcvtq_f32_s32(acc_i), vdupq_n_f32(xs[g]));
    }
    sum = vaddvq_f32(acc_f);
#else
    for (; i + 31 < cols; i += 32, g++) {
        int32_t acc = 0;
        for (int k = 0; k < 32; k++) acc += (int32_t)w[i + k] * (int32_t)xq[i + k];
        sum += (float)acc * xs[g];
    }
#endif
    if (i < cols) {
        int32_t rem = 0;
        for (; i < cols; i++) rem += (int32_t)w[i] * (int32_t)xq[i];
        sum += (float)rem * xs[g];
    }
    return sum;
}

static inline void dot_i8_sdot_4tok(
    const int8_t *w,
    const int8_t *xq0, const float *xs0,
    const int8_t *xq1, const float *xs1,
    const int8_t *xq2, const float *xs2,
    const int8_t *xq3, const float *xs3,
    int cols, int ng, float out4[4]
) {
    int i = 0;
    int g = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t af0 = vdupq_n_f32(0.0f), af1 = vdupq_n_f32(0.0f);
    float32x4_t af2 = vdupq_n_f32(0.0f), af3 = vdupq_n_f32(0.0f);
    for (; i + 31 < cols; i += 32, g++) {
        int8x16_t w0 = vld1q_s8(w + i);
        int8x16_t w1 = vld1q_s8(w + i + 16);
        int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq0 + i));
        i0 = vdotq_s32(i0, w1, vld1q_s8(xq0 + i + 16));
        int32x4_t i1 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq1 + i));
        i1 = vdotq_s32(i1, w1, vld1q_s8(xq1 + i + 16));
        int32x4_t i2 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq2 + i));
        i2 = vdotq_s32(i2, w1, vld1q_s8(xq2 + i + 16));
        int32x4_t i3 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq3 + i));
        i3 = vdotq_s32(i3, w1, vld1q_s8(xq3 + i + 16));
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(i0), vdupq_n_f32(xs0[g]));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(i1), vdupq_n_f32(xs1[g]));
        af2 = vfmaq_f32(af2, vcvtq_f32_s32(i2), vdupq_n_f32(xs2[g]));
        af3 = vfmaq_f32(af3, vcvtq_f32_s32(i3), vdupq_n_f32(xs3[g]));
    }
    float s0 = vaddvq_f32(af0), s1 = vaddvq_f32(af1), s2 = vaddvq_f32(af2), s3 = vaddvq_f32(af3);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 31 < cols; i += 32, g++) {
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int k = 0; k < 32; k++) {
            int32_t wk = (int32_t)w[i + k];
            a0 += wk * (int32_t)xq0[i + k];
            a1 += wk * (int32_t)xq1[i + k];
            a2 += wk * (int32_t)xq2[i + k];
            a3 += wk * (int32_t)xq3[i + k];
        }
        s0 += (float)a0 * xs0[g]; s1 += (float)a1 * xs1[g];
        s2 += (float)a2 * xs2[g]; s3 += (float)a3 * xs3[g];
    }
#endif
    if (i < cols && g < ng) {
        int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        for (; i < cols; i++) {
            int32_t wk = (int32_t)w[i];
            r0 += wk * (int32_t)xq0[i]; r1 += wk * (int32_t)xq1[i];
            r2 += wk * (int32_t)xq2[i]; r3 += wk * (int32_t)xq3[i];
        }
        s0 += (float)r0 * xs0[g]; s1 += (float)r1 * xs1[g];
        s2 += (float)r2 * xs2[g]; s3 += (float)r3 * xs3[g];
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
}

static inline float dot_i8_f32(const int8_t *row, const float *x, int cols) {
#if USE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 7 < cols; c += 8) {
        int8x8_t bw = vld1_s8(row + c);
        int16x8_t s16 = vmovl_s8(bw);
        float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
        float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + c));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + c + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; c < cols; c++) sum += (float)row[c] * x[c];
    return sum;
#else
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) sum += (float)row[c] * x[c];
    return sum;
#endif
}

static inline void dot_i8_f32_4tok(
    const int8_t *row,
    const float *x0, const float *x1, const float *x2, const float *x3,
    int cols, float out4[4]
) {
#if USE_NEON
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 7 < cols; c += 8) {
        int8x8_t bw = vld1_s8(row + c);
        int16x8_t s16 = vmovl_s8(bw);
        float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
        float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
        a00 = vfmaq_f32(a00, w0, vld1q_f32(x0 + c)); a01 = vfmaq_f32(a01, w1, vld1q_f32(x0 + c + 4));
        a10 = vfmaq_f32(a10, w0, vld1q_f32(x1 + c)); a11 = vfmaq_f32(a11, w1, vld1q_f32(x1 + c + 4));
        a20 = vfmaq_f32(a20, w0, vld1q_f32(x2 + c)); a21 = vfmaq_f32(a21, w1, vld1q_f32(x2 + c + 4));
        a30 = vfmaq_f32(a30, w0, vld1q_f32(x3 + c)); a31 = vfmaq_f32(a31, w1, vld1q_f32(x3 + c + 4));
    }
    float s0 = vaddvq_f32(vaddq_f32(a00, a01));
    float s1 = vaddvq_f32(vaddq_f32(a10, a11));
    float s2 = vaddvq_f32(vaddq_f32(a20, a21));
    float s3 = vaddvq_f32(vaddq_f32(a30, a31));
    for (; c < cols; c++) {
        float w = (float)row[c];
        s0 += w * x0[c]; s1 += w * x1[c]; s2 += w * x2[c]; s3 += w * x3[c];
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < cols; c++) {
        float w = (float)row[c];
        s0 += w * x0[c]; s1 += w * x1[c]; s2 += w * x2[c]; s3 += w * x3[c];
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
#endif
}

typedef struct {
    const int8_t *w;
    const float *scale;
    const float *X;
    const int8_t *Xq;
    const float *Xs;
    float *Y;
    int M, rows, cols, ng, use_sdot, chunk;
    volatile int next_row;
} I8MatmulCtx;

static void i8_matmul_task(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    I8MatmulCtx *c = (I8MatmulCtx *)arg;
    const int cols = c->cols, rows = c->rows, M = c->M, ng = c->ng, chunk = c->chunk;
    int r0;
    while ((r0 = __atomic_fetch_add(&c->next_row, chunk, __ATOMIC_RELAXED)) < rows) {
        int r1 = r0 + chunk;
        if (r1 > rows) r1 = rows;
        if (M == 1) {
            if (c->use_sdot) {
                for (int r = r0; r < r1; r++) {
                    c->Y[r] = dot_i8_sdot(c->w + (size_t)r * cols, c->Xq, c->Xs, cols) * c->scale[r];
                }
            } else {
                for (int r = r0; r < r1; r++) {
                    c->Y[r] = dot_i8_f32(c->w + (size_t)r * cols, c->X, cols) * c->scale[r];
                }
            }
            continue;
        }
        for (int r = r0; r < r1; r++) {
            const int8_t *row = c->w + (size_t)r * cols;
            float sc = c->scale[r];
            int m = 0;
            if (c->use_sdot) {
                for (; m + 3 < M; m += 4) {
                    float out4[4];
                    dot_i8_sdot_4tok(
                        row,
                        c->Xq + (size_t)m * cols, c->Xs + (size_t)m * ng,
                        c->Xq + (size_t)(m + 1) * cols, c->Xs + (size_t)(m + 1) * ng,
                        c->Xq + (size_t)(m + 2) * cols, c->Xs + (size_t)(m + 2) * ng,
                        c->Xq + (size_t)(m + 3) * cols, c->Xs + (size_t)(m + 3) * ng,
                        cols, ng, out4
                    );
                    c->Y[(size_t)m * rows + r] = out4[0] * sc;
                    c->Y[(size_t)(m + 1) * rows + r] = out4[1] * sc;
                    c->Y[(size_t)(m + 2) * rows + r] = out4[2] * sc;
                    c->Y[(size_t)(m + 3) * rows + r] = out4[3] * sc;
                }
                for (; m < M; m++) {
                    c->Y[(size_t)m * rows + r] = dot_i8_sdot(row, c->Xq + (size_t)m * cols, c->Xs + (size_t)m * ng, cols) * sc;
                }
            } else {
                for (; m + 3 < M; m += 4) {
                    float out4[4];
                    dot_i8_f32_4tok(
                        row,
                        c->X + (size_t)m * cols, c->X + (size_t)(m + 1) * cols,
                        c->X + (size_t)(m + 2) * cols, c->X + (size_t)(m + 3) * cols,
                        cols, out4
                    );
                    c->Y[(size_t)m * rows + r] = out4[0] * sc;
                    c->Y[(size_t)(m + 1) * rows + r] = out4[1] * sc;
                    c->Y[(size_t)(m + 2) * rows + r] = out4[2] * sc;
                    c->Y[(size_t)(m + 3) * rows + r] = out4[3] * sc;
                }
                for (; m < M; m++) {
                    c->Y[(size_t)m * rows + r] = dot_i8_f32(row, c->X + (size_t)m * cols, cols) * sc;
                }
            }
        }
    }
}

void i8_matvec(const int8_t *w, const float *scale, const float *x, float *y, int rows, int cols, int nthreads, int use_sdot) {
    int ng = (cols + 31) >> 5;
    int8_t st_xq[I8_STACK_COLS];
    float st_xs[I8_STACK_COLS / 32 + 2];
    int8_t *xq = NULL;
    float *xs = NULL;
    int heap = 0;
    if (use_sdot) {
        if (cols <= I8_STACK_COLS) {
            xq = st_xq; xs = st_xs;
        } else {
            heap = 1;
            xq = (int8_t *)malloc((size_t)cols);
            xs = (float *)malloc((size_t)ng * sizeof(float));
        }
        quant_f32_g32(x, cols, xq, xs);
    }
    int chunk = (rows >= 4096) ? 64 : ((rows >= 512) ? 32 : 16);
    I8MatmulCtx ctx = {w, scale, x, xq, xs, y, 1, rows, cols, ng, use_sdot, chunk, 0};
    if (nthreads <= 1 || rows < 64) { i8_matmul_task(0, 1, &ctx); }
    else { pool_run(i8_matmul_task, nthreads, &ctx); }
    if (heap) { free(xq); free(xs); }
}

static inline void dot_i8_sdot_4rows(
    const int8_t *w0r, const int8_t *w1r, const int8_t *w2r, const int8_t *w3r,
    const int8_t *xq, const float *xs, int cols, float out4[4]
) {
    int i = 0, g = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t af0 = vdupq_n_f32(0.0f), af1 = vdupq_n_f32(0.0f);
    float32x4_t af2 = vdupq_n_f32(0.0f), af3 = vdupq_n_f32(0.0f);
    for (; i + 31 < cols; i += 32, g++) {
        int8x16_t x0 = vld1q_s8(xq + i);
        int8x16_t x1 = vld1q_s8(xq + i + 16);
        float32x4_t sc = vdupq_n_f32(xs[g]);
        int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0r + i), x0);
        i0 = vdotq_s32(i0, vld1q_s8(w0r + i + 16), x1);
        int32x4_t i1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1r + i), x0);
        i1 = vdotq_s32(i1, vld1q_s8(w1r + i + 16), x1);
        int32x4_t i2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2r + i), x0);
        i2 = vdotq_s32(i2, vld1q_s8(w2r + i + 16), x1);
        int32x4_t i3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3r + i), x0);
        i3 = vdotq_s32(i3, vld1q_s8(w3r + i + 16), x1);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(i0), sc);
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(i1), sc);
        af2 = vfmaq_f32(af2, vcvtq_f32_s32(i2), sc);
        af3 = vfmaq_f32(af3, vcvtq_f32_s32(i3), sc);
    }
    float s0 = vaddvq_f32(af0), s1 = vaddvq_f32(af1), s2 = vaddvq_f32(af2), s3 = vaddvq_f32(af3);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 31 < cols; i += 32, g++) {
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int k = 0; k < 32; k++) {
            int32_t xk = (int32_t)xq[i + k];
            a0 += (int32_t)w0r[i + k] * xk;
            a1 += (int32_t)w1r[i + k] * xk;
            a2 += (int32_t)w2r[i + k] * xk;
            a3 += (int32_t)w3r[i + k] * xk;
        }
        float sc = xs[g];
        s0 += (float)a0 * sc; s1 += (float)a1 * sc; s2 += (float)a2 * sc; s3 += (float)a3 * sc;
    }
#endif
    if (i < cols) {
        int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        for (; i < cols; i++) {
            int32_t xk = (int32_t)xq[i];
            r0 += (int32_t)w0r[i] * xk; r1 += (int32_t)w1r[i] * xk;
            r2 += (int32_t)w2r[i] * xk; r3 += (int32_t)w3r[i] * xk;
        }
        float sc = xs[g];
        s0 += (float)r0 * sc; s1 += (float)r1 * sc; s2 += (float)r2 * sc; s3 += (float)r3 * sc;
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
}

static void i8_matvec_r4_task(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    I8MatmulCtx *c = (I8MatmulCtx *)arg;
    const int cols = c->cols, rows = c->rows, chunk = c->chunk;
    int r0;
    while ((r0 = __atomic_fetch_add(&c->next_row, chunk, __ATOMIC_RELAXED)) < rows) {
        int r1 = r0 + chunk;
        if (r1 > rows) r1 = rows;
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            float o4[4];
            dot_i8_sdot_4rows(
                c->w + (size_t)r * cols, c->w + (size_t)(r + 1) * cols,
                c->w + (size_t)(r + 2) * cols, c->w + (size_t)(r + 3) * cols,
                c->Xq, c->Xs, cols, o4
            );
            c->Y[r] = o4[0] * c->scale[r];
            c->Y[r + 1] = o4[1] * c->scale[r + 1];
            c->Y[r + 2] = o4[2] * c->scale[r + 2];
            c->Y[r + 3] = o4[3] * c->scale[r + 3];
        }
        for (; r < r1; r++) {
            c->Y[r] = dot_i8_sdot(c->w + (size_t)r * cols, c->Xq, c->Xs, cols) * c->scale[r];
        }
    }
}

void i8_matvec_r4(const int8_t *w, const float *scale, const float *x, float *y, int rows, int cols, int nthreads, int use_sdot) {
    if (!use_sdot) { i8_matvec(w, scale, x, y, rows, cols, nthreads, 0); return; }
    int ng = (cols + 31) >> 5;
    int8_t st_xq[I8_STACK_COLS];
    float st_xs[I8_STACK_COLS / 32 + 2];
    int8_t *xq = NULL; float *xs = NULL; int heap = 0;
    if (cols <= I8_STACK_COLS) { xq = st_xq; xs = st_xs; }
    else { heap = 1; xq = (int8_t *)malloc((size_t)cols); xs = (float *)malloc((size_t)ng * sizeof(float)); }
    quant_f32_g32(x, cols, xq, xs);
    int chunk = (rows >= 4096) ? 64 : ((rows >= 512) ? 32 : 16);
    I8MatmulCtx ctx = {w, scale, x, xq, xs, y, 1, rows, cols, ng, 1, chunk, 0};
    if (nthreads <= 1 || rows < 64) { i8_matvec_r4_task(0, 1, &ctx); }
    else { pool_run(i8_matvec_r4_task, nthreads, &ctx); }
    if (heap) { free(xq); free(xs); }
}

typedef struct {
    const int8_t *w;
    const float *scale;
    float *out_norms;
    int rows, cols;
} I8NormCtx;

static void i8_row_norms_task(int tid, int nthreads, void *arg) {
    I8NormCtx *c = (I8NormCtx *)arg;
    int step = (c->rows + nthreads - 1) / nthreads;
    int r0 = tid * step;
    if (r0 >= c->rows) return;
    int r1 = r0 + step;
    if (r1 > c->rows) r1 = c->rows;
    const int cols = c->cols;
    for (int r = r0; r < r1; r++) {
        const int8_t *row = c->w + (size_t)r * cols;
        int64_t ss = 0;
        for (int i = 0; i < cols; i++) {
            int32_t v = (int32_t)row[i];
            ss += (int64_t)(v * v);
        }
        c->out_norms[r] = (float)(sqrt((double)ss) * (double)fabsf(c->scale[r]));
    }
}

void i8_row_norms(const int8_t *w, const float *scale, float *out_norms, int rows, int cols, int nthreads) {
    I8NormCtx ctx = {w, scale, out_norms, rows, cols};
    if (nthreads <= 1 || rows < 256) { i8_row_norms_task(0, 1, &ctx); }
    else { pool_run(i8_row_norms_task, nthreads, &ctx); }
}

float i8_quant_x_norm(const float *x, int cols, int use_sdot) {
    double ss = 0.0;
    if (!use_sdot) {
        for (int i = 0; i < cols; i++) ss += (double)x[i] * (double)x[i];
        return (float)sqrt(ss);
    }
    int ng = (cols + 31) >> 5;
    int8_t st_xq[I8_STACK_COLS];
    float st_xs[I8_STACK_COLS / 32 + 2];
    int8_t *xq = NULL; float *xs = NULL; int heap = 0;
    if (cols <= I8_STACK_COLS) { xq = st_xq; xs = st_xs; }
    else { heap = 1; xq = (int8_t *)malloc((size_t)cols); xs = (float *)malloc((size_t)ng * sizeof(float)); }
    quant_f32_g32(x, cols, xq, xs);
    for (int g = 0; g < ng; g++) {
        int base = g << 5;
        int lim = cols - base; if (lim > 32) lim = 32;
        int32_t gss = 0;
        for (int k = 0; k < lim; k++) {
            int32_t v = (int32_t)xq[base + k];
            gss += v * v;
        }
        double sc = (double)xs[g];
        ss += (double)gss * sc * sc;
    }
    if (heap) { free(xq); free(xs); }
    return (float)sqrt(ss);
}

void i8_matmul(const int8_t *w, const float *scale, const float *X, float *Y, int M, int rows, int cols, int nthreads, int use_sdot) {
    if (M == 1) {
        i8_matvec(w, scale, X, Y, rows, cols, nthreads, use_sdot);
        return;
    }
    int ng = (cols + 31) >> 5;
    int8_t *xq = NULL;
    float *xs = NULL;
    if (use_sdot) {
        xq = (int8_t *)malloc((size_t)M * cols);
        xs = (float *)malloc((size_t)M * ng * sizeof(float));
        for (int m = 0; m < M; m++) {
            quant_f32_g32(X + (size_t)m * cols, cols, xq + (size_t)m * cols, xs + (size_t)m * ng);
        }
    }
    int chunk = (rows >= 4096) ? 32 : 16;
    I8MatmulCtx ctx = {w, scale, X, xq, xs, Y, M, rows, cols, ng, use_sdot, chunk, 0};
    if (nthreads <= 1 || rows < 32) { i8_matmul_task(0, 1, &ctx); }
    else { pool_run(i8_matmul_task, nthreads, &ctx); }
    if (use_sdot) { free(xq); free(xs); }
}

typedef struct {
    const int8_t *gu, *dn;
    const float *gu_s, *dn_s;
    const float *x, *weights;
    const int8_t *xq, *act_q;
    const float *xs, *act_s;
    float *act, *out;
    int k_num, hid, inter, ng_i, use_sdot, tot1;
    volatile int next1, next2;
} I8MoeDynCtx;

static void i8_moe_phase1(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    I8MoeDynCtx *c = (I8MoeDynCtx *)arg;
    const int hid = c->hid, inter = c->inter, tot1 = c->tot1;
    int idx;
    while ((idx = __atomic_fetch_add(&c->next1, 32, __ATOMIC_RELAXED)) < tot1) {
        int end = idx + 32;
        if (end > tot1) end = tot1;
        for (int it = idx; it < end; it++) {
            int k = it / inter;
            int i = it - k * inter;
            const int8_t *gk = c->gu + (size_t)k * (2 * inter) * hid + (size_t)i * hid;
            const int8_t *uk = c->gu + (size_t)k * (2 * inter) * hid + (size_t)(inter + i) * hid;
            const float *gks = c->gu_s + (size_t)k * (2 * inter);
            float g, u;
            if (c->use_sdot) {
                g = dot_i8_sdot(gk, c->xq, c->xs, hid) * gks[i];
                u = dot_i8_sdot(uk, c->xq, c->xs, hid) * gks[inter + i];
            } else {
                g = dot_i8_f32(gk, c->x, hid) * gks[i];
                u = dot_i8_f32(uk, c->x, hid) * gks[inter + i];
            }
            c->act[it] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

static void i8_moe_phase2(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    I8MoeDynCtx *c = (I8MoeDynCtx *)arg;
    const int hid = c->hid, inter = c->inter, k_num = c->k_num;
    int r0;
    while ((r0 = __atomic_fetch_add(&c->next2, 32, __ATOMIC_RELAXED)) < hid) {
        int r1 = r0 + 32;
        if (r1 > hid) r1 = hid;
        int len = r1 - r0;
        float acc_buf[32];
        for (int j = 0; j < len; j++) acc_buf[j] = 0.0f;
        for (int k = 0; k < k_num; k++) {
            float wk = c->weights[k];
            const int8_t *dk = c->dn + (size_t)k * hid * inter;
            const float *dks = c->dn_s + (size_t)k * hid;
            if (c->use_sdot) {
                const int8_t *aq = c->act_q + (size_t)k * inter;
                const float *as = c->act_s + (size_t)k * c->ng_i;
                for (int j = 0; j < len; j++) {
                    int r = r0 + j;
                    acc_buf[j] += dot_i8_sdot(dk + (size_t)r * inter, aq, as, inter) * (dks[r] * wk);
                }
            } else {
                const float *af = c->act + (size_t)k * inter;
                for (int j = 0; j < len; j++) {
                    int r = r0 + j;
                    acc_buf[j] += dot_i8_f32(dk + (size_t)r * inter, af, inter) * (dks[r] * wk);
                }
            }
        }
        for (int j = 0; j < len; j++) c->out[r0 + j] = acc_buf[j];
    }
}

void i8_moe_experts(
    const int8_t *gu, const float *gu_s, const int8_t *dn, const float *dn_s,
    const float *x, const float *weights, float *out, float *scratch,
    int k_num, int hid, int inter, int nthreads, int use_sdot
) {
    float *act = scratch;
    int ng_h = (hid + 31) >> 5;
    int ng_i = (inter + 31) >> 5;
    int tot_act = k_num * inter;
    int8_t st_xq[I8_STACK_COLS], st_aq[I8_STACK_COLS];
    float st_xs[I8_STACK_COLS / 32 + 2], st_as[I8_STACK_COLS / 32 + 2];
    int8_t *xq = NULL, *act_q = NULL;
    float *xs = NULL, *act_s = NULL;
    int heap_x = 0, heap_a = 0;
    if (use_sdot) {
        if (hid <= I8_STACK_COLS) { xq = st_xq; xs = st_xs; }
        else { heap_x = 1; xq = (int8_t *)malloc((size_t)hid); xs = (float *)malloc((size_t)ng_h * sizeof(float)); }
        if (tot_act <= I8_STACK_COLS && k_num * ng_i <= (I8_STACK_COLS / 32 + 2)) {
            act_q = st_aq; act_s = st_as;
        } else {
            heap_a = 1;
            act_q = (int8_t *)malloc((size_t)tot_act);
            act_s = (float *)malloc((size_t)k_num * ng_i * sizeof(float));
        }
        quant_f32_g32(x, hid, xq, xs);
    }
    I8MoeDynCtx ctx = {gu, dn, gu_s, dn_s, x, weights, xq, act_q, xs, act_s, act, out, k_num, hid, inter, ng_i, use_sdot, tot_act, 0, 0};
    int nt = nthreads;
    if (nt < 1) nt = 1;
    pool_run(i8_moe_phase1, nt, &ctx);
    if (use_sdot) {
        for (int k = 0; k < k_num; k++) {
            quant_f32_g32(act + (size_t)k * inter, inter, act_q + (size_t)k * inter, act_s + (size_t)k * ng_i);
        }
    }
    pool_run(i8_moe_phase2, nt, &ctx);
    if (heap_x) { free(xq); free(xs); }
    if (heap_a) { free(act_q); free(act_s); }
}

typedef struct {
    const int8_t * const *gu_ptrs;
    const float * const *gu_s_ptrs;
    const int8_t * const *dn_ptrs;
    const float * const *dn_s_ptrs;
    const float *x, *weights;
    const int8_t *xq;
    int8_t *act_q;
    const float *xs;
    float *act_s;
    float *act, *out;
    int k_num, hid, inter, ng_i, use_sdot, accum_out, tot1;
    volatile int next1, next2;
} I8MoePtrsCtx;

static void i8_moe_ptrs_phase1(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    I8MoePtrsCtx *c = (I8MoePtrsCtx *)arg;
    const int hid = c->hid, inter = c->inter, tot1 = c->tot1;
    int idx;
    while ((idx = __atomic_fetch_add(&c->next1, 32, __ATOMIC_RELAXED)) < tot1) {
        int end = idx + 32;
        if (end > tot1) end = tot1;
        for (int it = idx; it < end; it++) {
            int k = it / inter;
            int i = it - k * inter;
            const int8_t *gk = c->gu_ptrs[k] + (size_t)i * hid;
            const int8_t *uk = c->gu_ptrs[k] + (size_t)(inter + i) * hid;
            const float *gsp = c->gu_s_ptrs[k];
            float g, u;
            if (c->use_sdot) {
                g = dot_i8_sdot(gk, c->xq, c->xs, hid) * gsp[i];
                u = dot_i8_sdot(uk, c->xq, c->xs, hid) * gsp[inter + i];
            } else {
                g = dot_i8_f32(gk, c->x, hid) * gsp[i];
                u = dot_i8_f32(uk, c->x, hid) * gsp[inter + i];
            }
            c->act[it] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

static void i8_moe_ptrs_phase2(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    I8MoePtrsCtx *c = (I8MoePtrsCtx *)arg;
    const int hid = c->hid, inter = c->inter, k_num = c->k_num;
    int r0;
    while ((r0 = __atomic_fetch_add(&c->next2, 32, __ATOMIC_RELAXED)) < hid) {
        int r1 = r0 + 32;
        if (r1 > hid) r1 = hid;
        int len = r1 - r0;
        float acc_buf[32];
        if (c->accum_out) {
            for (int j = 0; j < len; j++) acc_buf[j] = c->out[r0 + j];
        } else {
            for (int j = 0; j < len; j++) acc_buf[j] = 0.0f;
        }
        for (int k = 0; k < k_num; k++) {
            float wk = c->weights[k];
            const int8_t *dk = c->dn_ptrs[k];
            const float *dks = c->dn_s_ptrs[k];
            if (c->use_sdot) {
                const int8_t *aq = c->act_q + (size_t)k * inter;
                const float *as = c->act_s + (size_t)k * c->ng_i;
                for (int j = 0; j < len; j++) {
                    int r = r0 + j;
                    acc_buf[j] += dot_i8_sdot(dk + (size_t)r * inter, aq, as, inter) * dks[r] * wk;
                }
            } else {
                const float *af = c->act + (size_t)k * inter;
                for (int j = 0; j < len; j++) {
                    int r = r0 + j;
                    acc_buf[j] += dot_i8_f32(dk + (size_t)r * inter, af, inter) * dks[r] * wk;
                }
            }
        }
        for (int j = 0; j < len; j++) c->out[r0 + j] = acc_buf[j];
    }
}

void i8_moe_experts_ptrs(
    const int8_t * const *gu_ptrs, const float * const *gu_s_ptrs,
    const int8_t * const *dn_ptrs, const float * const *dn_s_ptrs,
    const float *x, const float *weights, float *out, float *scratch,
    int k_num, int hid, int inter, int nthreads, int use_sdot, int accum_out
) {
    if (k_num <= 0) {
        if (!accum_out) memset(out, 0, (size_t)hid * sizeof(float));
        return;
    }
    int nt = (nthreads < 1) ? 1 : nthreads;
    int ng_h = (hid + 31) >> 5;
    int ng_i = (inter + 31) >> 5;
    int8_t st_xq[I8_STACK_COLS];
    float st_xs[I8_STACK_COLS / 32 + 2];
    int8_t *xq = NULL, *act_q = NULL;
    float *xs = NULL, *act_s = NULL;
    int heap_x = 0, heap_a = 0;
    if (use_sdot) {
        if (hid <= I8_STACK_COLS) { xq = st_xq; xs = st_xs; }
        else { heap_x = 1; xq = (int8_t *)malloc((size_t)hid); xs = (float *)malloc((size_t)ng_h * sizeof(float)); }
        quant_f32_g32(x, hid, xq, xs);
        heap_a = 1;
        act_q = (int8_t *)malloc((size_t)k_num * inter);
        act_s = (float *)malloc((size_t)k_num * ng_i * sizeof(float));
    }
    float *act = scratch;
    I8MoePtrsCtx ctx = {gu_ptrs, gu_s_ptrs, dn_ptrs, dn_s_ptrs, x, weights, xq, act_q, xs, act_s, act, out, k_num, hid, inter, ng_i, use_sdot, accum_out, k_num * inter, 0, 0};
    pool_run(i8_moe_ptrs_phase1, nt, &ctx);
    if (use_sdot) {
        for (int k = 0; k < k_num; k++) {
            quant_f32_g32(act + (size_t)k * inter, inter, act_q + (size_t)k * inter, act_s + (size_t)k * ng_i);
        }
    }
    pool_run(i8_moe_ptrs_phase2, nt, &ctx);
    if (heap_x) { free(xq); free(xs); }
    if (heap_a) { free(act_q); free(act_s); }
}

typedef struct {
    const int8_t *gu, *dn;
    const float *gu_s, *dn_s;
    const float *X, *tok_w;
    const int *exp_off, *tok_idx;
    float *th_out, *th_act;
    int n_exp, T, hid, inter, act_stride, use_sdot;
} I8MoeBatchCtx;

static void i8_moe_batch_task(int tid, int nthreads, void *arg) {
    I8MoeBatchCtx *c = (I8MoeBatchCtx *)arg;
    const int hid = c->hid, inter = c->inter, T = c->T;
    const int ng_h = (hid + 31) >> 5;
    const int ng_i = (inter + 31) >> 5;
    float *my_out = c->th_out + (size_t)tid * T * hid;
    float *my_act = c->th_act + (size_t)tid * c->act_stride;
    memset(my_out, 0, (size_t)T * hid * sizeof(float));
    int8_t *xq_buf = NULL, *aq_buf = NULL;
    float *xs_buf = NULL, *as_buf = NULL;
    if (c->use_sdot) {
        xq_buf = (int8_t *)malloc((size_t)T * hid);
        xs_buf = (float *)malloc((size_t)T * ng_h * sizeof(float));
        aq_buf = (int8_t *)malloc((size_t)T * inter);
        as_buf = (float *)malloc((size_t)T * ng_i * sizeof(float));
    }
    for (int e = tid; e < c->n_exp; e += nthreads) {
        int s = c->exp_off[e], en = c->exp_off[e + 1];
        int m = en - s;
        if (m <= 0) continue;
        const int8_t *gk = c->gu + (size_t)e * (2 * inter) * hid;
        const int8_t *uk = gk + (size_t)inter * hid;
        const float *gks = c->gu_s + (size_t)e * (2 * inter);
        const float *uks = gks + inter;
        const int8_t *dk = c->dn + (size_t)e * hid * inter;
        const float *dks = c->dn_s + (size_t)e * hid;
        float *act = my_act;
        if (c->use_sdot) {
            for (int j = 0; j < m; j++) {
                quant_f32_g32(c->X + (size_t)c->tok_idx[s + j] * hid, hid,
                              xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h);
            }
            for (int i = 0; i < inter; i++) {
                const int8_t *gr = gk + (size_t)i * hid;
                const int8_t *ur = uk + (size_t)i * hid;
                float gs = gks[i], us = uks[i];
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float g4[4], u4[4];
                    dot_i8_sdot_4tok(
                        gr,
                        xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h,
                        xq_buf + (size_t)(j + 1) * hid, xs_buf + (size_t)(j + 1) * ng_h,
                        xq_buf + (size_t)(j + 2) * hid, xs_buf + (size_t)(j + 2) * ng_h,
                        xq_buf + (size_t)(j + 3) * hid, xs_buf + (size_t)(j + 3) * ng_h,
                        hid, ng_h, g4
                    );
                    dot_i8_sdot_4tok(
                        ur,
                        xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h,
                        xq_buf + (size_t)(j + 1) * hid, xs_buf + (size_t)(j + 1) * ng_h,
                        xq_buf + (size_t)(j + 2) * hid, xs_buf + (size_t)(j + 2) * ng_h,
                        xq_buf + (size_t)(j + 3) * hid, xs_buf + (size_t)(j + 3) * ng_h,
                        hid, ng_h, u4
                    );
                    for (int q = 0; q < 4; q++) {
                        float g = g4[q] * gs;
                        act[(size_t)(j + q) * inter + i] = (g / (1.0f + expf(-g))) * (u4[q] * us);
                    }
                }
                for (; j < m; j++) {
                    float g = dot_i8_sdot(gr, xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h, hid) * gs;
                    float u = dot_i8_sdot(ur, xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h, hid) * us;
                    act[(size_t)j * inter + i] = (g / (1.0f + expf(-g))) * u;
                }
            }
            for (int j = 0; j < m; j++) {
                quant_f32_g32(act + (size_t)j * inter, inter,
                              aq_buf + (size_t)j * inter, as_buf + (size_t)j * ng_i);
            }
            for (int r = 0; r < hid; r++) {
                const int8_t *dr = dk + (size_t)r * inter;
                float ds = dks[r];
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float y4[4];
                    dot_i8_sdot_4tok(
                        dr,
                        aq_buf + (size_t)j * inter, as_buf + (size_t)j * ng_i,
                        aq_buf + (size_t)(j + 1) * inter, as_buf + (size_t)(j + 1) * ng_i,
                        aq_buf + (size_t)(j + 2) * inter, as_buf + (size_t)(j + 2) * ng_i,
                        aq_buf + (size_t)(j + 3) * inter, as_buf + (size_t)(j + 3) * ng_i,
                        inter, ng_i, y4
                    );
                    for (int q = 0; q < 4; q++) {
                        int ti = c->tok_idx[s + j + q];
                        my_out[(size_t)ti * hid + r] += y4[q] * ds * c->tok_w[s + j + q];
                    }
                }
                for (; j < m; j++) {
                    float y = dot_i8_sdot(dr, aq_buf + (size_t)j * inter, as_buf + (size_t)j * ng_i, inter) * ds;
                    int ti = c->tok_idx[s + j];
                    my_out[(size_t)ti * hid + r] += y * c->tok_w[s + j];
                }
            }
        } else {
            for (int i = 0; i < inter; i++) {
                const int8_t *gr = gk + (size_t)i * hid;
                const int8_t *ur = uk + (size_t)i * hid;
                float gs = gks[i], us = uks[i];
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float g4[4], u4[4];
                    const float *x0 = c->X + (size_t)c->tok_idx[s + j] * hid;
                    const float *x1 = c->X + (size_t)c->tok_idx[s + j + 1] * hid;
                    const float *x2 = c->X + (size_t)c->tok_idx[s + j + 2] * hid;
                    const float *x3 = c->X + (size_t)c->tok_idx[s + j + 3] * hid;
                    dot_i8_f32_4tok(gr, x0, x1, x2, x3, hid, g4);
                    dot_i8_f32_4tok(ur, x0, x1, x2, x3, hid, u4);
                    for (int q = 0; q < 4; q++) {
                        float g = g4[q] * gs;
                        act[(size_t)(j + q) * inter + i] = (g / (1.0f + expf(-g))) * (u4[q] * us);
                    }
                }
                for (; j < m; j++) {
                    const float *xp = c->X + (size_t)c->tok_idx[s + j] * hid;
                    float g = dot_i8_f32(gr, xp, hid) * gs;
                    float u = dot_i8_f32(ur, xp, hid) * us;
                    act[(size_t)j * inter + i] = (g / (1.0f + expf(-g))) * u;
                }
            }
            for (int r = 0; r < hid; r++) {
                const int8_t *dr = dk + (size_t)r * inter;
                float ds = dks[r];
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float y4[4];
                    dot_i8_f32_4tok(
                        dr,
                        act + (size_t)j * inter, act + (size_t)(j + 1) * inter,
                        act + (size_t)(j + 2) * inter, act + (size_t)(j + 3) * inter,
                        inter, y4
                    );
                    for (int q = 0; q < 4; q++) {
                        int ti = c->tok_idx[s + j + q];
                        my_out[(size_t)ti * hid + r] += y4[q] * ds * c->tok_w[s + j + q];
                    }
                }
                for (; j < m; j++) {
                    float y = dot_i8_f32(dr, act + (size_t)j * inter, inter) * ds;
                    int ti = c->tok_idx[s + j];
                    my_out[(size_t)ti * hid + r] += y * c->tok_w[s + j];
                }
            }
        }
    }
    if (c->use_sdot) { free(xq_buf); free(xs_buf); free(aq_buf); free(as_buf); }
}

void i8_moe_batch(
    const int8_t *gu, const float *gu_s, const int8_t *dn, const float *dn_s,
    const float *X, const int *exp_off, const int *tok_idx, const float *tok_w,
    float *out, float *scratch,
    int n_exp, int T, int hid, int inter, int nthreads, int use_sdot
) {
    int nt = (nthreads > n_exp) ? n_exp : nthreads;
    if (nt < 1) nt = 1;
    if (nt > MAX_POOL_W + 1) nt = MAX_POOL_W + 1;
    int act_stride = T * inter + hid + 2 * inter;
    float *th_out = scratch;
    float *th_act = scratch + (size_t)nt * T * hid;
    I8MoeBatchCtx ctx = {gu, dn, gu_s, dn_s, X, tok_w, exp_off, tok_idx, th_out, th_act, n_exp, T, hid, inter, act_stride, use_sdot};
    pool_run(i8_moe_batch_task, nt, &ctx);
    for (int t = 0; t < nt; t++) {
        const float *po = th_out + (size_t)t * T * hid;
        for (int i = 0; i < T * hid; i++) out[i] += po[i];
    }
}

/* ---------- INT4 group-32 symmetric (dnl_q4_g32_v1) NEON + ARM SDOT kernels ---------- */
static inline float dot_q4_sdot(const uint8_t *w, const uint16_t *wscale, const int8_t *xq, const float *xs, int ng) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t otto = vdupq_n_s8(8);
    float32x4_t acc_f = vdupq_n_f32(0.0f);
    for (int g = 0; g < ng; g++) {
        uint8x16_t pb = vld1q_u8(w + (size_t)g * 16);
        int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pb, mask0f)), otto);
        int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pb, 4)), otto);
        const int8_t *xqg = xq + (size_t)g * 32;
        int32x4_t acc_i = vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xqg));
        acc_i = vdotq_s32(acc_i, q1, vld1q_s8(xqg + 16));
        float32x4_t vs = vdupq_n_f32(bf16_to_f32(wscale[g]) * xs[g]);
        acc_f = vfmaq_f32(acc_f, vcvtq_f32_s32(acc_i), vs);
    }
    return vaddvq_f32(acc_f);
#else
    float sum = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *wg = w + (size_t)g * 16;
        const int8_t *xqg = xq + (size_t)g * 32;
        int32_t acc = 0;
        for (int k = 0; k < 16; k++) {
            int32_t q0 = (int32_t)(wg[k] & 0x0F) - 8;
            int32_t q1 = (int32_t)(wg[k] >> 4) - 8;
            acc += q0 * (int32_t)xqg[k] + q1 * (int32_t)xqg[16 + k];
        }
        sum += (float)acc * (bf16_to_f32(wscale[g]) * xs[g]);
    }
    return sum;
#endif
}

static inline void dot_q4_sdot_r4(
    const uint8_t *w0, const uint16_t *ws0,
    const uint8_t *w1, const uint16_t *ws1,
    const uint8_t *w2, const uint16_t *ws2,
    const uint8_t *w3, const uint16_t *ws3,
    const int8_t *xq, const float *xs, int ng,
    float out4[4]
) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t otto = vdupq_n_s8(8);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int g = 0; g < ng; g++) {
        size_t off = (size_t)g * 16;
        size_t xoff = (size_t)g * 32;
        int8x16_t x0 = vld1q_s8(xq + xoff);
        int8x16_t x1 = vld1q_s8(xq + xoff + 16);

        uint8x16_t p0 = vld1q_u8(w0 + off);
        uint8x16_t p1 = vld1q_u8(w1 + off);
        uint8x16_t p2 = vld1q_u8(w2 + off);
        uint8x16_t p3 = vld1q_u8(w3 + off);

        int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), otto), x0);
        i0 = vdotq_s32(i0, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), otto), x1);

        int32x4_t i1 = vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), otto), x0);
        i1 = vdotq_s32(i1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), otto), x1);

        int32x4_t i2 = vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask0f)), otto), x0);
        i2 = vdotq_s32(i2, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), otto), x1);

        int32x4_t i3 = vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask0f)), otto), x0);
        i3 = vdotq_s32(i3, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), otto), x1);

        int32x4_t sum4 = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
        uint16x4_t ws16 = vdup_n_u16(0);
        ws16 = vset_lane_u16(ws0[g], ws16, 0);
        ws16 = vset_lane_u16(ws1[g], ws16, 1);
        ws16 = vset_lane_u16(ws2[g], ws16, 2);
        ws16 = vset_lane_u16(ws3[g], ws16, 3);
        float32x4_t wsf = vreinterpretq_f32_u32(vshll_n_u16(ws16, 16));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(wsf, vdupq_n_f32(xs[g])));
    }
    vst1q_f32(out4, acc);
#else
    out4[0] = dot_q4_sdot(w0, ws0, xq, xs, ng);
    out4[1] = dot_q4_sdot(w1, ws1, xq, xs, ng);
    out4[2] = dot_q4_sdot(w2, ws2, xq, xs, ng);
    out4[3] = dot_q4_sdot(w3, ws3, xq, xs, ng);
#endif
}

static inline void dot_q4_sdot_4tok(
    const uint8_t *w, const uint16_t *wscale,
    const int8_t *xq0, const float *xs0,
    const int8_t *xq1, const float *xs1,
    const int8_t *xq2, const float *xs2,
    const int8_t *xq3, const float *xs3,
    int ng, float out4[4]
) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t otto = vdupq_n_s8(8);
    float32x4_t af0 = vdupq_n_f32(0.0f), af1 = vdupq_n_f32(0.0f);
    float32x4_t af2 = vdupq_n_f32(0.0f), af3 = vdupq_n_f32(0.0f);
    for (int g = 0; g < ng; g++) {
        uint8x16_t pb = vld1q_u8(w + (size_t)g * 16);
        int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pb, mask0f)), otto);
        int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pb, 4)), otto);
        float sc_w = bf16_to_f32(wscale[g]);
        size_t xoff = (size_t)g * 32;
        int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xq0 + xoff));
        i0 = vdotq_s32(i0, q1, vld1q_s8(xq0 + xoff + 16));
        int32x4_t i1 = vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xq1 + xoff));
        i1 = vdotq_s32(i1, q1, vld1q_s8(xq1 + xoff + 16));
        int32x4_t i2 = vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xq2 + xoff));
        i2 = vdotq_s32(i2, q1, vld1q_s8(xq2 + xoff + 16));
        int32x4_t i3 = vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xq3 + xoff));
        i3 = vdotq_s32(i3, q1, vld1q_s8(xq3 + xoff + 16));
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(i0), vdupq_n_f32(sc_w * xs0[g]));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(i1), vdupq_n_f32(sc_w * xs1[g]));
        af2 = vfmaq_f32(af2, vcvtq_f32_s32(i2), vdupq_n_f32(sc_w * xs2[g]));
        af3 = vfmaq_f32(af3, vcvtq_f32_s32(i3), vdupq_n_f32(sc_w * xs3[g]));
    }
    out4[0] = vaddvq_f32(af0); out4[1] = vaddvq_f32(af1);
    out4[2] = vaddvq_f32(af2); out4[3] = vaddvq_f32(af3);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *wg = w + (size_t)g * 16;
        float sc_w = bf16_to_f32(wscale[g]);
        size_t xoff = (size_t)g * 32;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int k = 0; k < 16; k++) {
            int32_t q0 = (int32_t)(wg[k] & 0x0F) - 8;
            int32_t q1 = (int32_t)(wg[k] >> 4) - 8;
            a0 += q0 * (int32_t)xq0[xoff + k] + q1 * (int32_t)xq0[xoff + 16 + k];
            a1 += q0 * (int32_t)xq1[xoff + k] + q1 * (int32_t)xq1[xoff + 16 + k];
            a2 += q0 * (int32_t)xq2[xoff + k] + q1 * (int32_t)xq2[xoff + 16 + k];
            a3 += q0 * (int32_t)xq3[xoff + k] + q1 * (int32_t)xq3[xoff + 16 + k];
        }
        s0 += (float)a0 * (sc_w * xs0[g]);
        s1 += (float)a1 * (sc_w * xs1[g]);
        s2 += (float)a2 * (sc_w * xs2[g]);
        s3 += (float)a3 * (sc_w * xs3[g]);
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
#endif
}

static inline float dot_q4_f32(const uint8_t *w, const uint16_t *wscale, const float *x, int ng) {
#if USE_NEON
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t otto = vdupq_n_s8(8);
    float sum = 0.0f;
    for (int g = 0; g < ng; g++) {
        uint8x16_t pb = vld1q_u8(w + (size_t)g * 16);
        int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pb, mask0f)), otto);
        int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pb, 4)), otto);
        int16x8_t q0_lo = vmovl_s8(vget_low_s8(q0));
        int16x8_t q0_hi = vmovl_s8(vget_high_s8(q0));
        int16x8_t q1_lo = vmovl_s8(vget_low_s8(q1));
        int16x8_t q1_hi = vmovl_s8(vget_high_s8(q1));
        const float *xg = x + (size_t)g * 32;
        float32x4_t a = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo))), vld1q_f32(xg));
        float32x4_t b = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo))), vld1q_f32(xg + 4));
        a = vfmaq_f32(a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi))), vld1q_f32(xg + 8));
        b = vfmaq_f32(b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi))), vld1q_f32(xg + 12));
        a = vfmaq_f32(a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo))), vld1q_f32(xg + 16));
        b = vfmaq_f32(b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo))), vld1q_f32(xg + 20));
        a = vfmaq_f32(a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi))), vld1q_f32(xg + 24));
        b = vfmaq_f32(b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi))), vld1q_f32(xg + 28));
        sum += vaddvq_f32(vaddq_f32(a, b)) * bf16_to_f32(wscale[g]);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *wg = w + (size_t)g * 16;
        const float *xg = x + (size_t)g * 32;
        float parz = 0.0f;
        for (int k = 0; k < 16; k++) {
            float q0 = (float)((int32_t)(wg[k] & 0x0F) - 8);
            float q1 = (float)((int32_t)(wg[k] >> 4) - 8);
            parz += q0 * xg[k] + q1 * xg[16 + k];
        }
        sum += parz * bf16_to_f32(wscale[g]);
    }
    return sum;
#endif
}

static inline void dot_q4_f32_4tok(
    const uint8_t *w, const uint16_t *wscale,
    const float *x0, const float *x1, const float *x2, const float *x3,
    int ng, float out4[4]
) {
#if USE_NEON
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t otto = vdupq_n_s8(8);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int g = 0; g < ng; g++) {
        uint8x16_t pb = vld1q_u8(w + (size_t)g * 16);
        int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pb, mask0f)), otto);
        int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pb, 4)), otto);
        int16x8_t q0_lo = vmovl_s8(vget_low_s8(q0));
        int16x8_t q0_hi = vmovl_s8(vget_high_s8(q0));
        int16x8_t q1_lo = vmovl_s8(vget_low_s8(q1));
        int16x8_t q1_hi = vmovl_s8(vget_high_s8(q1));
        float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo)));
        float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo)));
        float32x4_t w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi)));
        float32x4_t w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi)));
        float32x4_t w4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo)));
        float32x4_t w5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo)));
        float32x4_t w6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi)));
        float32x4_t w7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi)));
        float sc_w = bf16_to_f32(wscale[g]);
        size_t xoff = (size_t)g * 32;
        const float *xs[4] = {x0 + xoff, x1 + xoff, x2 + xoff, x3 + xoff};
        float p[4];
        for (int t = 0; t < 4; t++) {
            float32x4_t a = vmulq_f32(w0, vld1q_f32(xs[t]));
            float32x4_t b = vmulq_f32(w1, vld1q_f32(xs[t] + 4));
            a = vfmaq_f32(a, w2, vld1q_f32(xs[t] + 8));
            b = vfmaq_f32(b, w3, vld1q_f32(xs[t] + 12));
            a = vfmaq_f32(a, w4, vld1q_f32(xs[t] + 16));
            b = vfmaq_f32(b, w5, vld1q_f32(xs[t] + 20));
            a = vfmaq_f32(a, w6, vld1q_f32(xs[t] + 24));
            b = vfmaq_f32(b, w7, vld1q_f32(xs[t] + 28));
            p[t] = vaddvq_f32(vaddq_f32(a, b)) * sc_w;
        }
        s0 += p[0]; s1 += p[1]; s2 += p[2]; s3 += p[3];
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *wg = w + (size_t)g * 16;
        float sc_w = bf16_to_f32(wscale[g]);
        size_t xoff = (size_t)g * 32;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (int k = 0; k < 16; k++) {
            float q0 = (float)((int32_t)(wg[k] & 0x0F) - 8);
            float q1 = (float)((int32_t)(wg[k] >> 4) - 8);
            p0 += q0 * x0[xoff + k] + q1 * x0[xoff + 16 + k];
            p1 += q0 * x1[xoff + k] + q1 * x1[xoff + 16 + k];
            p2 += q0 * x2[xoff + k] + q1 * x2[xoff + 16 + k];
            p3 += q0 * x3[xoff + k] + q1 * x3[xoff + 16 + k];
        }
        s0 += p0 * sc_w; s1 += p1 * sc_w; s2 += p2 * sc_w; s3 += p3 * sc_w;
    }
    out4[0] = s0; out4[1] = s1; out4[2] = s2; out4[3] = s3;
#endif
}

typedef struct {
    const uint8_t *w;
    const uint16_t *scale;
    const float *X;
    const int8_t *Xq;
    const float *Xs;
    float *Y;
    int M, rows, cols, ng, use_sdot, chunk;
    volatile int next_row;
} Q4MatmulCtx;

static void q4_matmul_task(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    Q4MatmulCtx *c = (Q4MatmulCtx *)arg;
    const int cols = c->cols, rows = c->rows, M = c->M, ng = c->ng, chunk = c->chunk;
    const size_t w_stride = (size_t)ng * 16;
    int r0;
    while ((r0 = __atomic_fetch_add(&c->next_row, chunk, __ATOMIC_RELAXED)) < rows) {
        int r1 = r0 + chunk;
        if (r1 > rows) r1 = rows;
        if (M == 1) {
            if (c->use_sdot) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t *wr = c->w + (size_t)r * w_stride;
                    const uint16_t *sr = c->scale + (size_t)r * ng;
                    dot_q4_sdot_r4(
                        wr, sr,
                        wr + w_stride, sr + ng,
                        wr + 2 * w_stride, sr + 2 * ng,
                        wr + 3 * w_stride, sr + 3 * ng,
                        c->Xq, c->Xs, ng, c->Y + r
                    );
                }
                for (; r < r1; r++) {
                    c->Y[r] = dot_q4_sdot(c->w + (size_t)r * w_stride, c->scale + (size_t)r * ng, c->Xq, c->Xs, ng);
                }
            } else {
                for (int r = r0; r < r1; r++) {
                    c->Y[r] = dot_q4_f32(c->w + (size_t)r * w_stride, c->scale + (size_t)r * ng, c->X, ng);
                }
            }
            continue;
        }
        for (int r = r0; r < r1; r++) {
            const uint8_t *row = c->w + (size_t)r * w_stride;
            const uint16_t *rs = c->scale + (size_t)r * ng;
            int m = 0;
            if (c->use_sdot) {
                for (; m + 3 < M; m += 4) {
                    float out4[4];
                    dot_q4_sdot_4tok(
                        row, rs,
                        c->Xq + (size_t)m * cols, c->Xs + (size_t)m * ng,
                        c->Xq + (size_t)(m + 1) * cols, c->Xs + (size_t)(m + 1) * ng,
                        c->Xq + (size_t)(m + 2) * cols, c->Xs + (size_t)(m + 2) * ng,
                        c->Xq + (size_t)(m + 3) * cols, c->Xs + (size_t)(m + 3) * ng,
                        ng, out4
                    );
                    c->Y[(size_t)m * rows + r] = out4[0];
                    c->Y[(size_t)(m + 1) * rows + r] = out4[1];
                    c->Y[(size_t)(m + 2) * rows + r] = out4[2];
                    c->Y[(size_t)(m + 3) * rows + r] = out4[3];
                }
                for (; m < M; m++) {
                    c->Y[(size_t)m * rows + r] = dot_q4_sdot(row, rs, c->Xq + (size_t)m * cols, c->Xs + (size_t)m * ng, ng);
                }
            } else {
                for (; m + 3 < M; m += 4) {
                    float out4[4];
                    dot_q4_f32_4tok(
                        row, rs,
                        c->X + (size_t)m * cols, c->X + (size_t)(m + 1) * cols,
                        c->X + (size_t)(m + 2) * cols, c->X + (size_t)(m + 3) * cols,
                        ng, out4
                    );
                    c->Y[(size_t)m * rows + r] = out4[0];
                    c->Y[(size_t)(m + 1) * rows + r] = out4[1];
                    c->Y[(size_t)(m + 2) * rows + r] = out4[2];
                    c->Y[(size_t)(m + 3) * rows + r] = out4[3];
                }
                for (; m < M; m++) {
                    c->Y[(size_t)m * rows + r] = dot_q4_f32(row, rs, c->X + (size_t)m * cols, ng);
                }
            }
        }
    }
}

void q4_matvec(const uint8_t *w, const uint16_t *scale, const float *x, float *y, int rows, int cols, int nthreads, int use_sdot) {
    int ng = cols >> 5;
    int8_t st_xq[I8_STACK_COLS];
    float st_xs[I8_STACK_COLS / 32 + 2];
    int8_t *xq = NULL;
    float *xs = NULL;
    int heap = 0;
    if (use_sdot) {
        if (cols <= I8_STACK_COLS) { xq = st_xq; xs = st_xs; }
        else { heap = 1; xq = (int8_t *)malloc((size_t)cols); xs = (float *)malloc((size_t)ng * sizeof(float)); }
        quant_f32_g32(x, cols, xq, xs);
    }
    int chunk = (rows >= 4096) ? 64 : ((rows >= 512) ? 32 : 16);
    Q4MatmulCtx ctx = {w, scale, x, xq, xs, y, 1, rows, cols, ng, use_sdot, chunk, 0};
    if (nthreads <= 1 || rows < 64) { q4_matmul_task(0, 1, &ctx); }
    else { pool_run(q4_matmul_task, nthreads, &ctx); }
    if (heap) { free(xq); free(xs); }
}

void q4_matmul(const uint8_t *w, const uint16_t *scale, const float *X, float *Y, int M, int rows, int cols, int nthreads, int use_sdot) {
    if (M == 1) {
        q4_matvec(w, scale, X, Y, rows, cols, nthreads, use_sdot);
        return;
    }
    int ng = cols >> 5;
    int8_t *xq = NULL;
    float *xs = NULL;
    if (use_sdot) {
        xq = (int8_t *)malloc((size_t)M * cols);
        xs = (float *)malloc((size_t)M * ng * sizeof(float));
        for (int m = 0; m < M; m++) {
            quant_f32_g32(X + (size_t)m * cols, cols, xq + (size_t)m * cols, xs + (size_t)m * ng);
        }
    }
    int chunk = (rows >= 4096) ? 32 : 16;
    Q4MatmulCtx ctx = {w, scale, X, xq, xs, Y, M, rows, cols, ng, use_sdot, chunk, 0};
    if (nthreads <= 1 || rows < 32) { q4_matmul_task(0, 1, &ctx); }
    else { pool_run(q4_matmul_task, nthreads, &ctx); }
    if (use_sdot) { free(xq); free(xs); }
}

typedef struct {
    const uint8_t * const *gu_ptrs;
    const uint16_t * const *gu_s_ptrs;
    const uint8_t * const *dn_ptrs;
    const uint16_t * const *dn_s_ptrs;
    const float *x, *weights;
    const int8_t *xq, *act_q;
    const float *xs, *act_s;
    float *act, *out;
    int k_num, hid, inter, ng_h, ng_i, use_sdot, accum_out, tot1;
    volatile int next1, next2;
} Q4MoePtrsCtx;

static void q4_moe_ptrs_phase1(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    Q4MoePtrsCtx *c = (Q4MoePtrsCtx *)arg;
    const int inter = c->inter, tot1 = c->tot1, ng_h = c->ng_h;
    const size_t w_stride = (size_t)ng_h * 16;
    if (c->use_sdot && ((inter & 3) == 0)) {
        const int blocks_per_exp = inter >> 2;
        const int tot_b = c->k_num * blocks_per_exp;
        int idx;
        while ((idx = __atomic_fetch_add(&c->next1, 8, __ATOMIC_RELAXED)) < tot_b) {
            int end = idx + 8;
            if (end > tot_b) end = tot_b;
            for (int blk = idx; blk < end; blk++) {
                int k = blk / blocks_per_exp;
                int i = (blk - k * blocks_per_exp) << 2;
                const uint8_t *gu_e = c->gu_ptrs[k];
                const uint16_t *gu_se = c->gu_s_ptrs[k];
                const uint8_t *gk = gu_e + (size_t)i * w_stride;
                const uint8_t *uk = gu_e + (size_t)(inter + i) * w_stride;
                const uint16_t *gks = gu_se + (size_t)i * ng_h;
                const uint16_t *uks = gu_se + (size_t)(inter + i) * ng_h;
                float g4[4], u4[4];
                dot_q4_sdot_r4(
                    gk, gks,
                    gk + w_stride, gks + ng_h,
                    gk + 2 * w_stride, gks + 2 * ng_h,
                    gk + 3 * w_stride, gks + 3 * ng_h,
                    c->xq, c->xs, ng_h, g4
                );
                dot_q4_sdot_r4(
                    uk, uks,
                    uk + w_stride, uks + ng_h,
                    uk + 2 * w_stride, uks + 2 * ng_h,
                    uk + 3 * w_stride, uks + 3 * ng_h,
                    c->xq, c->xs, ng_h, u4
                );
                float *dst = c->act + (size_t)k * inter + i;
                for (int q = 0; q < 4; q++) {
                    float g = g4[q];
                    dst[q] = (g / (1.0f + expf(-g))) * u4[q];
                }
            }
        }
        return;
    }
    int idx;
    while ((idx = __atomic_fetch_add(&c->next1, 32, __ATOMIC_RELAXED)) < tot1) {
        int end = idx + 32;
        if (end > tot1) end = tot1;
        for (int it = idx; it < end; it++) {
            int k = it / inter;
            int i = it - k * inter;
            const uint8_t *gu_e = c->gu_ptrs[k];
            const uint16_t *gu_se = c->gu_s_ptrs[k];
            const uint8_t *gk = gu_e + (size_t)i * w_stride;
            const uint8_t *uk = gu_e + (size_t)(inter + i) * w_stride;
            const uint16_t *gks = gu_se + (size_t)i * ng_h;
            const uint16_t *uks = gu_se + (size_t)(inter + i) * ng_h;
            float g, u;
            if (c->use_sdot) {
                g = dot_q4_sdot(gk, gks, c->xq, c->xs, ng_h);
                u = dot_q4_sdot(uk, uks, c->xq, c->xs, ng_h);
            } else {
                g = dot_q4_f32(gk, gks, c->x, ng_h);
                u = dot_q4_f32(uk, uks, c->x, ng_h);
            }
            c->act[it] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

static void q4_moe_ptrs_phase2(int tid, int nthreads, void *arg) {
    (void)tid; (void)nthreads;
    Q4MoePtrsCtx *c = (Q4MoePtrsCtx *)arg;
    const int hid = c->hid, inter = c->inter, k_num = c->k_num, ng_i = c->ng_i;
    const size_t w_stride = (size_t)ng_i * 16;
    int r0;
    while ((r0 = __atomic_fetch_add(&c->next2, 32, __ATOMIC_RELAXED)) < hid) {
        int r1 = r0 + 32;
        if (r1 > hid) r1 = hid;
        int len = r1 - r0;
        float acc_buf[32];
        if (c->accum_out) {
            for (int j = 0; j < len; j++) acc_buf[j] = c->out[r0 + j];
        } else {
            for (int j = 0; j < len; j++) acc_buf[j] = 0.0f;
        }
        for (int k = 0; k < k_num; k++) {
            float wk = c->weights[k];
            const uint8_t *dk = c->dn_ptrs[k];
            const uint16_t *dks = c->dn_s_ptrs[k];
            if (c->use_sdot) {
                const int8_t *aq = c->act_q + (size_t)k * inter;
                const float *as = c->act_s + (size_t)k * ng_i;
                int j = 0;
                for (; j + 3 < len; j += 4) {
                    int r = r0 + j;
                    const uint8_t *dr = dk + (size_t)r * w_stride;
                    const uint16_t *sr = dks + (size_t)r * ng_i;
                    float out4[4];
                    dot_q4_sdot_r4(
                        dr, sr,
                        dr + w_stride, sr + ng_i,
                        dr + 2 * w_stride, sr + 2 * ng_i,
                        dr + 3 * w_stride, sr + 3 * ng_i,
                        aq, as, ng_i, out4
                    );
                    acc_buf[j] += out4[0] * wk;
                    acc_buf[j + 1] += out4[1] * wk;
                    acc_buf[j + 2] += out4[2] * wk;
                    acc_buf[j + 3] += out4[3] * wk;
                }
                for (; j < len; j++) {
                    int r = r0 + j;
                    acc_buf[j] += dot_q4_sdot(dk + (size_t)r * w_stride, dks + (size_t)r * ng_i, aq, as, ng_i) * wk;
                }
            } else {
                const float *af = c->act + (size_t)k * inter;
                for (int j = 0; j < len; j++) {
                    int r = r0 + j;
                    acc_buf[j] += dot_q4_f32(dk + (size_t)r * w_stride, dks + (size_t)r * ng_i, af, ng_i) * wk;
                }
            }
        }
        for (int j = 0; j < len; j++) c->out[r0 + j] = acc_buf[j];
    }
}

void q4_moe_experts_ptrs(
    const uint8_t * const *gu_ptrs, const uint16_t * const *gu_s_ptrs,
    const uint8_t * const *dn_ptrs, const uint16_t * const *dn_s_ptrs,
    const float *x, const float *weights, float *out, float *scratch,
    int k_num, int hid, int inter, int nthreads, int use_sdot, int accum_out
) {
    if (k_num <= 0) {
        if (!accum_out) memset(out, 0, (size_t)hid * sizeof(float));
        return;
    }
    float *act = scratch;
    int nt = (nthreads < 1) ? 1 : nthreads;
    int ng_h = hid >> 5;
    int ng_i = inter >> 5;
    int tot_act = k_num * inter;
    int8_t st_xq[I8_STACK_COLS], st_aq[I8_STACK_COLS];
    float st_xs[I8_STACK_COLS / 32 + 2], st_as[I8_STACK_COLS / 32 + 2];
    int8_t *xq = NULL, *act_q = NULL;
    float *xs = NULL, *act_s = NULL;
    int heap_x = 0, heap_a = 0;
    if (use_sdot) {
        if (hid <= I8_STACK_COLS) { xq = st_xq; xs = st_xs; }
        else { heap_x = 1; xq = (int8_t *)malloc((size_t)hid); xs = (float *)malloc((size_t)ng_h * sizeof(float)); }
        if (tot_act <= I8_STACK_COLS && k_num * ng_i <= (I8_STACK_COLS / 32 + 2)) {
            act_q = st_aq; act_s = st_as;
        } else {
            heap_a = 1;
            act_q = (int8_t *)malloc((size_t)tot_act);
            act_s = (float *)malloc((size_t)k_num * ng_i * sizeof(float));
        }
        quant_f32_g32(x, hid, xq, xs);
    }
    Q4MoePtrsCtx ctx = {gu_ptrs, gu_s_ptrs, dn_ptrs, dn_s_ptrs, x, weights, xq, act_q, xs, act_s, act, out, k_num, hid, inter, ng_h, ng_i, use_sdot, accum_out, tot_act, 0, 0};
    pool_run(q4_moe_ptrs_phase1, nt, &ctx);
    if (use_sdot) {
        for (int k = 0; k < k_num; k++) {
            quant_f32_g32(act + (size_t)k * inter, inter, act_q + (size_t)k * inter, act_s + (size_t)k * ng_i);
        }
    }
    pool_run(q4_moe_ptrs_phase2, nt, &ctx);
    if (heap_x) { free(xq); free(xs); }
    if (heap_a) { free(act_q); free(act_s); }
}

void q4_moe_experts(
    const uint8_t *gu, const uint16_t *gu_s, const uint8_t *dn, const uint16_t *dn_s,
    const float *x, const float *weights, float *out, float *scratch,
    int k_num, int hid, int inter, int nthreads, int use_sdot
) {
    if (k_num <= 0) { memset(out, 0, (size_t)hid * sizeof(float)); return; }
    int ng_h = hid >> 5, ng_i = inter >> 5;
    size_t gu_e = (size_t)2 * inter * ng_h * 16;
    size_t gus_e = (size_t)2 * inter * ng_h;
    size_t dn_e = (size_t)hid * ng_i * 16;
    size_t dns_e = (size_t)hid * ng_i;
    const uint8_t *st_gu[32], *st_dn[32];
    const uint16_t *st_gus[32], *st_dns[32];
    const uint8_t **gu_p = st_gu, **dn_p = st_dn;
    const uint16_t **gus_p = st_gus, **dns_p = st_dns;
    int heap_p = 0;
    if (k_num > 32) {
        heap_p = 1;
        gu_p = (const uint8_t **)malloc((size_t)k_num * sizeof(uint8_t *));
        dn_p = (const uint8_t **)malloc((size_t)k_num * sizeof(uint8_t *));
        gus_p = (const uint16_t **)malloc((size_t)k_num * sizeof(uint16_t *));
        dns_p = (const uint16_t **)malloc((size_t)k_num * sizeof(uint16_t *));
    }
    for (int k = 0; k < k_num; k++) {
        gu_p[k] = gu + (size_t)k * gu_e;
        gus_p[k] = gu_s + (size_t)k * gus_e;
        dn_p[k] = dn + (size_t)k * dn_e;
        dns_p[k] = dn_s + (size_t)k * dns_e;
    }
    q4_moe_experts_ptrs(gu_p, gus_p, dn_p, dns_p, x, weights, out, scratch, k_num, hid, inter, nthreads, use_sdot, 0);
    if (heap_p) { free(gu_p); free(dn_p); free(gus_p); free(dns_p); }
}

typedef struct {
    const uint8_t *gu, *dn;
    const uint16_t *gu_s, *dn_s;
    const float *X, *tok_w;
    const int *exp_off, *tok_idx;
    float *th_out, *th_act;
    int n_exp, T, hid, inter, act_stride, use_sdot;
} Q4MoeBatchCtx;

static void q4_moe_batch_task(int tid, int nthreads, void *arg) {
    Q4MoeBatchCtx *c = (Q4MoeBatchCtx *)arg;
    const int hid = c->hid, inter = c->inter, T = c->T;
    const int ng_h = hid >> 5;
    const int ng_i = inter >> 5;
    const size_t gu_row_b = (size_t)ng_h * 16;
    const size_t dn_row_b = (size_t)ng_i * 16;
    float *my_out = c->th_out + (size_t)tid * T * hid;
    float *my_act = c->th_act + (size_t)tid * c->act_stride;
    memset(my_out, 0, (size_t)T * hid * sizeof(float));
    int8_t *xq_buf = NULL, *aq_buf = NULL;
    float *xs_buf = NULL, *as_buf = NULL;
    if (c->use_sdot) {
        xq_buf = (int8_t *)malloc((size_t)T * hid);
        xs_buf = (float *)malloc((size_t)T * ng_h * sizeof(float));
        aq_buf = (int8_t *)malloc((size_t)T * inter);
        as_buf = (float *)malloc((size_t)T * ng_i * sizeof(float));
    }
    for (int e = tid; e < c->n_exp; e += nthreads) {
        int s = c->exp_off[e], en = c->exp_off[e + 1];
        int m = en - s;
        if (m <= 0) continue;
        const uint8_t *gk = c->gu + (size_t)e * (2 * inter) * gu_row_b;
        const uint8_t *uk = gk + (size_t)inter * gu_row_b;
        const uint16_t *gks = c->gu_s + (size_t)e * (2 * inter) * ng_h;
        const uint16_t *uks = gks + (size_t)inter * ng_h;
        const uint8_t *dk = c->dn + (size_t)e * hid * dn_row_b;
        const uint16_t *dks = c->dn_s + (size_t)e * hid * ng_i;
        float *act = my_act;
        if (c->use_sdot) {
            for (int j = 0; j < m; j++) {
                quant_f32_g32(c->X + (size_t)c->tok_idx[s + j] * hid, hid,
                              xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h);
            }
            for (int i = 0; i < inter; i++) {
                const uint8_t *gr = gk + (size_t)i * gu_row_b;
                const uint8_t *ur = uk + (size_t)i * gu_row_b;
                const uint16_t *gs = gks + (size_t)i * ng_h;
                const uint16_t *us = uks + (size_t)i * ng_h;
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float g4[4], u4[4];
                    dot_q4_sdot_4tok(
                        gr, gs,
                        xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h,
                        xq_buf + (size_t)(j + 1) * hid, xs_buf + (size_t)(j + 1) * ng_h,
                        xq_buf + (size_t)(j + 2) * hid, xs_buf + (size_t)(j + 2) * ng_h,
                        xq_buf + (size_t)(j + 3) * hid, xs_buf + (size_t)(j + 3) * ng_h,
                        ng_h, g4
                    );
                    dot_q4_sdot_4tok(
                        ur, us,
                        xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h,
                        xq_buf + (size_t)(j + 1) * hid, xs_buf + (size_t)(j + 1) * ng_h,
                        xq_buf + (size_t)(j + 2) * hid, xs_buf + (size_t)(j + 2) * ng_h,
                        xq_buf + (size_t)(j + 3) * hid, xs_buf + (size_t)(j + 3) * ng_h,
                        ng_h, u4
                    );
                    for (int q = 0; q < 4; q++) {
                        float g = g4[q];
                        act[(size_t)(j + q) * inter + i] = (g / (1.0f + expf(-g))) * u4[q];
                    }
                }
                for (; j < m; j++) {
                    float g = dot_q4_sdot(gr, gs, xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h, ng_h);
                    float u = dot_q4_sdot(ur, us, xq_buf + (size_t)j * hid, xs_buf + (size_t)j * ng_h, ng_h);
                    act[(size_t)j * inter + i] = (g / (1.0f + expf(-g))) * u;
                }
            }
            for (int j = 0; j < m; j++) {
                quant_f32_g32(act + (size_t)j * inter, inter,
                              aq_buf + (size_t)j * inter, as_buf + (size_t)j * ng_i);
            }
            for (int r = 0; r < hid; r++) {
                const uint8_t *dr = dk + (size_t)r * dn_row_b;
                const uint16_t *ds = dks + (size_t)r * ng_i;
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float y4[4];
                    dot_q4_sdot_4tok(
                        dr, ds,
                        aq_buf + (size_t)j * inter, as_buf + (size_t)j * ng_i,
                        aq_buf + (size_t)(j + 1) * inter, as_buf + (size_t)(j + 1) * ng_i,
                        aq_buf + (size_t)(j + 2) * inter, as_buf + (size_t)(j + 2) * ng_i,
                        aq_buf + (size_t)(j + 3) * inter, as_buf + (size_t)(j + 3) * ng_i,
                        ng_i, y4
                    );
                    for (int q = 0; q < 4; q++) {
                        int ti = c->tok_idx[s + j + q];
                        my_out[(size_t)ti * hid + r] += y4[q] * c->tok_w[s + j + q];
                    }
                }
                for (; j < m; j++) {
                    float y = dot_q4_sdot(dr, ds, aq_buf + (size_t)j * inter, as_buf + (size_t)j * ng_i, ng_i);
                    int ti = c->tok_idx[s + j];
                    my_out[(size_t)ti * hid + r] += y * c->tok_w[s + j];
                }
            }
        } else {
            for (int i = 0; i < inter; i++) {
                const uint8_t *gr = gk + (size_t)i * gu_row_b;
                const uint8_t *ur = uk + (size_t)i * gu_row_b;
                const uint16_t *gs = gks + (size_t)i * ng_h;
                const uint16_t *us = uks + (size_t)i * ng_h;
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float g4[4], u4[4];
                    const float *x0 = c->X + (size_t)c->tok_idx[s + j] * hid;
                    const float *x1 = c->X + (size_t)c->tok_idx[s + j + 1] * hid;
                    const float *x2 = c->X + (size_t)c->tok_idx[s + j + 2] * hid;
                    const float *x3 = c->X + (size_t)c->tok_idx[s + j + 3] * hid;
                    dot_q4_f32_4tok(gr, gs, x0, x1, x2, x3, ng_h, g4);
                    dot_q4_f32_4tok(ur, us, x0, x1, x2, x3, ng_h, u4);
                    for (int q = 0; q < 4; q++) {
                        float g = g4[q];
                        act[(size_t)(j + q) * inter + i] = (g / (1.0f + expf(-g))) * u4[q];
                    }
                }
                for (; j < m; j++) {
                    const float *xp = c->X + (size_t)c->tok_idx[s + j] * hid;
                    float g = dot_q4_f32(gr, gs, xp, ng_h);
                    float u = dot_q4_f32(ur, us, xp, ng_h);
                    act[(size_t)j * inter + i] = (g / (1.0f + expf(-g))) * u;
                }
            }
            for (int r = 0; r < hid; r++) {
                const uint8_t *dr = dk + (size_t)r * dn_row_b;
                const uint16_t *ds = dks + (size_t)r * ng_i;
                int j = 0;
                for (; j + 3 < m; j += 4) {
                    float y4[4];
                    dot_q4_f32_4tok(
                        dr, ds,
                        act + (size_t)j * inter, act + (size_t)(j + 1) * inter,
                        act + (size_t)(j + 2) * inter, act + (size_t)(j + 3) * inter,
                        ng_i, y4
                    );
                    for (int q = 0; q < 4; q++) {
                        int ti = c->tok_idx[s + j + q];
                        my_out[(size_t)ti * hid + r] += y4[q] * c->tok_w[s + j + q];
                    }
                }
                for (; j < m; j++) {
                    float y = dot_q4_f32(dr, ds, act + (size_t)j * inter, ng_i);
                    int ti = c->tok_idx[s + j];
                    my_out[(size_t)ti * hid + r] += y * c->tok_w[s + j];
                }
            }
        }
    }
    if (c->use_sdot) { free(xq_buf); free(xs_buf); free(aq_buf); free(as_buf); }
}

void q4_moe_batch(
    const uint8_t *gu, const uint16_t *gu_s, const uint8_t *dn, const uint16_t *dn_s,
    const float *X, const int *exp_off, const int *tok_idx, const float *tok_w,
    float *out, float *scratch,
    int n_exp, int T, int hid, int inter, int nthreads, int use_sdot
) {
    int nt = (nthreads > n_exp) ? n_exp : nthreads;
    if (nt < 1) nt = 1;
    if (nt > MAX_POOL_W + 1) nt = MAX_POOL_W + 1;
    int act_stride = T * inter + hid + 2 * inter;
    float *th_out = scratch;
    float *th_act = scratch + (size_t)nt * T * hid;
    Q4MoeBatchCtx ctx = {gu, dn, gu_s, dn_s, X, tok_w, exp_off, tok_idx, th_out, th_act, n_exp, T, hid, inter, act_stride, use_sdot};
    pool_run(q4_moe_batch_task, nt, &ctx);
    for (int t = 0; t < nt; t++) {
        const float *po = th_out + (size_t)t * T * hid;
        for (int i = 0; i < T * hid; i++) out[i] += po[i];
    }
}

void gdn_step(
    float *S, const float *q, const float *k, const float *v,
    const float *decay, const float *beta, float *out,
    int nk, int nv, int dk, int dv
) {
    int rep = nv / nk;
    for (int h = 0; h < nv; h++) {
        int kh = h / rep;
        const float *qh = q + kh * dk, *kh_vec = k + kh * dk, *vh = v + h * dv;
        float *Sh = S + (size_t)h * dv * dk, *oh = out + h * dv;
        float dec = decay[h], bet = beta[h];
        for (int i = 0; i < dv; i++) {
            float *row = Sh + (size_t)i * dk;
#if USE_NEON
            float32x4_t vdec = vdupq_n_f32(dec);
            float32x4_t vkv0 = vdupq_n_f32(0.0f), vkv1 = vdupq_n_f32(0.0f);
            int j = 0;
            for (; j + 7 < dk; j += 8) {
                float32x4_t s0 = vmulq_f32(vld1q_f32(row + j), vdec);
                float32x4_t s1 = vmulq_f32(vld1q_f32(row + j + 4), vdec);
                vst1q_f32(row + j, s0);
                vst1q_f32(row + j + 4, s1);
                vkv0 = vfmaq_f32(vkv0, s0, vld1q_f32(kh_vec + j));
                vkv1 = vfmaq_f32(vkv1, s1, vld1q_f32(kh_vec + j + 4));
            }
            float kv_mem = vaddvq_f32(vaddq_f32(vkv0, vkv1));
            for (; j < dk; j++) {
                float s = row[j] * dec; row[j] = s; kv_mem += s * kh_vec[j];
            }
            float delta = (vh[i] - kv_mem) * bet;
            float32x4_t vdel = vdupq_n_f32(delta);
            float32x4_t vac0 = vdupq_n_f32(0.0f), vac1 = vdupq_n_f32(0.0f);
            j = 0;
            for (; j + 7 < dk; j += 8) {
                float32x4_t s0 = vfmaq_f32(vld1q_f32(row + j), vdel, vld1q_f32(kh_vec + j));
                float32x4_t s1 = vfmaq_f32(vld1q_f32(row + j + 4), vdel, vld1q_f32(kh_vec + j + 4));
                vst1q_f32(row + j, s0);
                vst1q_f32(row + j + 4, s1);
                vac0 = vfmaq_f32(vac0, s0, vld1q_f32(qh + j));
                vac1 = vfmaq_f32(vac1, s1, vld1q_f32(qh + j + 4));
            }
            float acc = vaddvq_f32(vaddq_f32(vac0, vac1));
            for (; j < dk; j++) {
                float s = row[j] + delta * kh_vec[j]; row[j] = s; acc += s * qh[j];
            }
            oh[i] = acc;
#else
            float kv_mem = 0.0f;
            for (int j = 0; j < dk; j++) {
                float s = row[j] * dec; row[j] = s; kv_mem += s * kh_vec[j];
            }
            float delta = (vh[i] - kv_mem) * bet;
            float acc = 0.0f;
            for (int j = 0; j < dk; j++) {
                float s = row[j] + delta * kh_vec[j]; row[j] = s; acc += s * qh[j];
            }
            oh[i] = acc;
#endif
        }
    }
}

typedef struct {
    float *S;
    const float *q, *k, *v, *decay, *beta;
    float *out;
    int nk, nv, dk, dv, rep;
} GdnMtCtx;

static void gdn_step_task(int tid, int nthreads, void *arg) {
    GdnMtCtx *c = (GdnMtCtx *)arg;
    const int dk = c->dk, dv = c->dv, rep = c->rep, nv = c->nv;
    for (int h = tid; h < nv; h += nthreads) {
        int kh = h / rep;
        const float *qh = c->q + kh * dk, *kh_vec = c->k + kh * dk, *vh = c->v + h * dv;
        float *Sh = c->S + (size_t)h * dv * dk, *oh = c->out + h * dv;
        float dec = c->decay[h], bet = c->beta[h];
        for (int i = 0; i < dv; i++) {
            float *row = Sh + (size_t)i * dk;
#if USE_NEON
            float32x4_t vdec = vdupq_n_f32(dec);
            float32x4_t vkv0 = vdupq_n_f32(0.0f), vkv1 = vdupq_n_f32(0.0f);
            int j = 0;
            for (; j + 7 < dk; j += 8) {
                float32x4_t s0 = vmulq_f32(vld1q_f32(row + j), vdec);
                float32x4_t s1 = vmulq_f32(vld1q_f32(row + j + 4), vdec);
                vst1q_f32(row + j, s0);
                vst1q_f32(row + j + 4, s1);
                vkv0 = vfmaq_f32(vkv0, s0, vld1q_f32(kh_vec + j));
                vkv1 = vfmaq_f32(vkv1, s1, vld1q_f32(kh_vec + j + 4));
            }
            float kv_mem = vaddvq_f32(vaddq_f32(vkv0, vkv1));
            for (; j < dk; j++) {
                float s = row[j] * dec; row[j] = s; kv_mem += s * kh_vec[j];
            }
            float delta = (vh[i] - kv_mem) * bet;
            float32x4_t vdel = vdupq_n_f32(delta);
            float32x4_t vac0 = vdupq_n_f32(0.0f), vac1 = vdupq_n_f32(0.0f);
            j = 0;
            for (; j + 7 < dk; j += 8) {
                float32x4_t s0 = vfmaq_f32(vld1q_f32(row + j), vdel, vld1q_f32(kh_vec + j));
                float32x4_t s1 = vfmaq_f32(vld1q_f32(row + j + 4), vdel, vld1q_f32(kh_vec + j + 4));
                vst1q_f32(row + j, s0);
                vst1q_f32(row + j + 4, s1);
                vac0 = vfmaq_f32(vac0, s0, vld1q_f32(qh + j));
                vac1 = vfmaq_f32(vac1, s1, vld1q_f32(qh + j + 4));
            }
            float acc = vaddvq_f32(vaddq_f32(vac0, vac1));
            for (; j < dk; j++) {
                float s = row[j] + delta * kh_vec[j]; row[j] = s; acc += s * qh[j];
            }
            oh[i] = acc;
#else
            float kv_mem = 0.0f;
            for (int j = 0; j < dk; j++) {
                float s = row[j] * dec; row[j] = s; kv_mem += s * kh_vec[j];
            }
            float delta = (vh[i] - kv_mem) * bet;
            float acc = 0.0f;
            for (int j = 0; j < dk; j++) {
                float s = row[j] + delta * kh_vec[j]; row[j] = s; acc += s * qh[j];
            }
            oh[i] = acc;
#endif
        }
    }
}

void gdn_step_mt(
    float *S, const float *q, const float *k, const float *v,
    const float *decay, const float *beta, float *out,
    int nk, int nv, int dk, int dv, int nthreads
) {
    if (nthreads <= 1 || nv < 8) {
        gdn_step(S, q, k, v, decay, beta, out, nk, nv, dk, dv);
        return;
    }
    int nt = (nthreads > nv) ? nv : nthreads;
    GdnMtCtx ctx = {S, q, k, v, decay, beta, out, nk, nv, dk, dv, nv / nk};
    pool_run(gdn_step_task, nt, &ctx);
}

void gdn_step_seq(
    float *S, const float *q_all, const float *k_all, const float *v_all,
    const float *decay_all, const float *beta_all, float *out_all,
    int T, int nk, int nv, int dk, int dv
) {
    for (int t = 0; t < T; t++) {
        gdn_step(
            S,
            q_all + (size_t)t * nk * dk,
            k_all + (size_t)t * nk * dk,
            v_all + (size_t)t * nv * dv,
            decay_all + (size_t)t * nv,
            beta_all + (size_t)t * nv,
            out_all + (size_t)t * nv * dv,
            nk, nv, dk, dv
        );
    }
}

void causal_conv_silu(float *buf, const float *w, const float *inp, float *out, int dim, int ksize) {
    for (int d = 0; d < dim; d++) {
        float *bd = buf + (size_t)d * ksize;
        const float *wd = w + (size_t)d * ksize;
        for (int j = 0; j < ksize - 1; j++) bd[j] = bd[j + 1];
        bd[ksize - 1] = inp[d];
        float s = 0.0f;
        for (int j = 0; j < ksize; j++) s += bd[j] * wd[j];
        out[d] = s / (1.0f + expf(-s));
    }
}

void causal_conv_silu_seq(float *buf, const float *w, const float *inp_all, float *out_all, int T, int dim, int ksize) {
    for (int t = 0; t < T; t++) {
        causal_conv_silu(buf, w, inp_all + (size_t)t * dim, out_all + (size_t)t * dim, dim, ksize);
    }
}

void dilated_causal_conv_silu(
    float *buf, const float *w, const float *inp, float *out,
    int dim, int ksize, int dilation, int buf_len
) {
    int start = buf_len - 1 - (ksize - 1) * dilation;
    for (int d = 0; d < dim; d++) {
        float *bd = buf + (size_t)d * buf_len;
        const float *wd = w + (size_t)d * ksize;
        for (int j = 0; j < buf_len - 1; j++) bd[j] = bd[j + 1];
        bd[buf_len - 1] = inp[d];
        float s = 0.0f;
        for (int j = 0; j < ksize; j++) s += bd[start + j * dilation] * wd[j];
        out[d] = s / (1.0f + expf(-s));
    }
}

typedef struct { int fd; uint64_t off; uint64_t len; void *dst; } IoItem;
typedef struct { const IoItem *items; int start, end, err, dontneed; } IoJob;

static void *io_worker(void *arg) {
    IoJob *j = (IoJob *)arg;
    for (int i = j->start; i < j->end; i++) {
        uint64_t done = 0, len = j->items[i].len, off = j->items[i].off;
        uint8_t *p = (uint8_t *)j->items[i].dst;
        int fd = j->items[i].fd;
        while (done < len) {
            ssize_t n = pread(fd, p + done, (size_t)(len - done), (off_t)(off + done));
            if (n <= 0) { j->err = -1; return NULL; }
            done += (uint64_t)n;
        }
#ifdef POSIX_FADV_DONTNEED
        if (j->dontneed) posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
#endif
    }
    return NULL;
}

int io_read_batch(const IoItem *items, int count, int nthreads, int dontneed) {
    if (count <= 0) return 0;
    if (nthreads <= 1 || count == 1) { IoJob j = {items, 0, count, 0, dontneed}; io_worker(&j); return j.err; }
    if (nthreads > 16) nthreads = 16;
    if (nthreads > count) nthreads = count;
    pthread_t th[16]; IoJob jobs[16];
    int step = (count + nthreads - 1) / nthreads, used = 0;
    for (int t = 0; t < nthreads; t++) {
        int s = t * step; if (s >= count) break;
        int e = s + step; if (e > count) e = count;
        jobs[t] = (IoJob){items, s, e, 0, dontneed};
        pthread_create(&th[t], NULL, io_worker, &jobs[t]);
        used++;
    }
    int err = 0;
    for (int t = 0; t < used; t++) { pthread_join(th[t], NULL); if (jobs[t].err) err = -1; }
    return err;
}
"""

class IoItem(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int), ("off", ctypes.c_uint64),
                ("len", ctypes.c_uint64), ("dst", ctypes.c_void_p)]

def has_dotprod():
    if platform.machine() != "aarch64":
        return False
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            tokens = f.read().split()
        return any(t in ("asimddp", "dotprod") for t in tokens)
    except OSError:
        return False

def load_c_kernel():
    os.makedirs(KERN_DIR, exist_ok=True)
    c_path = os.path.join(KERN_DIR, "_qwen4_kern.c")
    so_path = os.path.join(KERN_DIR, "_qwen4_kern.so")
    h_path = os.path.join(KERN_DIR, "_qwen4_kern.sha")
    want_sdot = has_dotprod()
    arch_flag = "-march=armv8.2-a+dotprod" if want_sdot else ("-march=armv8.2-a" if platform.machine() == "aarch64" else "")
    want = hashlib.sha256((C_SRC + "|" + arch_flag).encode()).hexdigest()[:16]
    have = open(h_path).read().strip() if os.path.exists(h_path) else ""
    if not os.path.exists(so_path) or have != want:
        with open(c_path, "w") as f:
            f.write(C_SRC)
        cc = "clang" if subprocess.run(["which", "clang"], capture_output=True).returncode == 0 else "gcc"
        cmd = [cc, "-O3", "-shared", "-fPIC", "-pthread"] + ([arch_flag] if arch_flag else []) + [c_path, "-o", so_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 and want_sdot:
            cmd = [cc, "-O3", "-shared", "-fPIC", "-pthread", "-march=armv8.2-a", c_path, "-o", so_path, "-lm"]
            res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError("Errore compilazione kernel C:\n" + (res.stderr or "")[:1200])
        with open(h_path, "w") as f:
            f.write(want)
    lib = ctypes.CDLL(so_path)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int)
    lib.i8_has_sdot.argtypes = []
    lib.i8_has_sdot.restype = ctypes.c_int
    lib.bf16_matvec.argtypes = [c_u16_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bf16_matmul.argtypes = [c_u16_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bf16_moe_experts.argtypes = [c_u16_p, c_u16_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.bf16_moe_batch.argtypes = [c_u16_p, c_u16_p, c_f32_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_f32_p,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i8_matvec.argtypes = [c_i8_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i8_matvec_r4.argtypes = [c_i8_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i8_row_norms.argtypes = [c_i8_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i8_quant_x_norm.argtypes = [c_f32_p, ctypes.c_int, ctypes.c_int]
    lib.i8_quant_x_norm.restype = ctypes.c_float
    lib.i8_matmul.argtypes = [c_i8_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i8_moe_experts.argtypes = [c_i8_p, c_f32_p, c_i8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i8_moe_batch.argtypes = [c_i8_p, c_f32_p, c_i8_p, c_f32_p, c_f32_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_f32_p,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q4_matvec.argtypes = [c_u8_p, c_u16_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q4_matmul.argtypes = [c_u8_p, c_u16_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q4_moe_experts.argtypes = [c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i8_moe_experts_ptrs.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.q4_moe_experts_ptrs.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.q4_moe_batch.argtypes = [c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_f32_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_f32_p,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.gdn_step.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.gdn_step_mt.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.gdn_step_seq.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.causal_conv_silu.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int]
    lib.causal_conv_silu_seq.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.dilated_causal_conv_silu.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.io_read_batch.argtypes = [ctypes.POINTER(IoItem), ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.io_read_batch.restype = ctypes.c_int
    return lib

def mem_info_mb():
    rss = avail = 0.0
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
                break
    except Exception:
        pass
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1024.0
                break
    except Exception:
        pass
    return rss, avail

class SafetensorsStore:
    def __init__(self, model_dir, kern, io_threads=4):
        self.model_dir = model_dir
        self.kern = kern
        self.io_threads = io_threads
        self.fds = {}
        self.tensors = {}
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            shards = sorted(set(json.load(open(idx_path))["weight_map"].values()))
        else:
            shards = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
        for sh in shards:
            fp = os.path.join(model_dir, sh)
            fd = os.open(fp, os.O_RDONLY)
            self.fds[sh] = fd
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hlen, 8))
            base = 8 + hlen
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                o0, o1 = meta["data_offsets"]
                self.tensors[name] = (fd, base + o0, o1 - o0, meta["dtype"], tuple(meta["shape"]))

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()

    def batch_read_into(self, specs, dontneed=1):
        if not specs:
            return
        arr = (IoItem * len(specs))()
        for i, (fd, off, nbytes, dst_ptr) in enumerate(specs):
            arr[i].fd = fd
            arr[i].off = off
            arr[i].len = nbytes
            arr[i].dst = dst_ptr
        rc = self.kern.io_read_batch(arr, len(specs), self.io_threads, 1 if dontneed else 0)
        if rc != 0:
            raise RuntimeError("io_read_batch failed")

    def read_array(self, name, as_f32=False, dontneed=1):
        fd, off, nbytes, dtype, shape = self.tensors[name]
        raw = np.empty(nbytes, dtype=np.uint8)
        self.batch_read_into([(fd, off, nbytes, raw.ctypes.data)], dontneed=dontneed)
        if dtype == "BF16":
            u16 = raw.view(np.uint16).reshape(shape)
            if not as_f32:
                return u16
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dtype == "F32":
            return raw.view(np.float32).reshape(shape)
        if dtype == "I64":
            return raw.view(np.int64).reshape(shape)
        if dtype == "I8":
            return raw.view(np.int8).reshape(shape)
        if dtype == "U8":
            return raw.view(np.uint8).reshape(shape)
        return raw.view(np.uint16).reshape(shape)

    def read_row_f32(self, name, row_idx):
        if name.endswith(".q4") and name in self.tensors:
            q4_name, s4_name = name, name[:-3] + ".scale"
        elif (name + ".q4") in self.tensors:
            q4_name, s4_name = name + ".q4", name + ".scale"
        else:
            q4_name = s4_name = None
        if q4_name is not None:
            fd_q, off_q, _, _, shape_q = self.tensors[q4_name]
            fd_s, off_s, _, _, shape_s = self.tensors[s4_name]
            q_cols = int(np.prod(shape_q[1:]))
            ng = int(np.prod(shape_s[1:]))
            raw_q = np.empty(q_cols, dtype=np.uint8)
            raw_s = np.empty(ng, dtype=np.uint16)
            self.batch_read_into([
                (fd_q, off_q + row_idx * q_cols, q_cols, raw_q.ctypes.data),
                (fd_s, off_s + row_idx * ng * 2, ng * 2, raw_s.ctypes.data),
            ], dontneed=1)
            p = raw_q.reshape(ng, 16)
            lo = (p & 0x0F).astype(np.int8) - 8
            hi = (p >> 4).astype(np.int8) - 8
            sc = (raw_s.astype(np.uint32) << 16).view(np.float32)[:, None]
            return (np.concatenate([lo, hi], axis=1).astype(np.float32) * sc).reshape(ng * 32)
        if name.endswith(".q8") and name in self.tensors:
            q_name, s_name = name, name[:-3] + ".scale"
        elif (name + ".q8") in self.tensors:
            q_name, s_name = name + ".q8", name + ".scale"
        else:
            q_name = s_name = None
        if q_name is not None:
            fd_q, off_q, _, _, shape_q = self.tensors[q_name]
            fd_s, off_s, _, _, _ = self.tensors[s_name]
            cols = int(np.prod(shape_q[1:]))
            raw_q = np.empty(cols, dtype=np.uint8)
            raw_s = np.empty(1, dtype=np.float32)
            self.batch_read_into([
                (fd_q, off_q + row_idx * cols, cols, raw_q.ctypes.data),
                (fd_s, off_s + row_idx * 4, 4, raw_s.ctypes.data),
            ], dontneed=1)
            return raw_q.view(np.int8).astype(np.float32) * raw_s[0]
        fd, off, _, dtype, shape = self.tensors[name]
        cols = int(np.prod(shape[1:]))
        bps = 2 if dtype == "BF16" else 4
        rbytes = cols * bps
        raw = np.empty(rbytes, dtype=np.uint8)
        self.batch_read_into([(fd, off + row_idx * rbytes, rbytes, raw.ctypes.data)], dontneed=1)
        if dtype == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return raw.view(np.float32)

def ptr_f32(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

def ptr_u16(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))

def ptr_u8(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

def ptr_i8(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

def ptr_i32(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def rmsnorm(x, w, eps=1e-6, offset=0.0):
    if w.ndim == 1 and x.shape[-1] != w.shape[0]:
        w = w.reshape(x.shape[-2:])
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + eps)
    return (x * inv) * (w + offset)

def layernorm(x, w, b=None, eps=1e-6):
    m = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    d = x - m
    inv = 1.0 / np.sqrt(np.mean(d * d, axis=-1, keepdims=True, dtype=np.float32) + eps)
    y = d * inv * w
    return y + b if b is not None else y

def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

def gelu_tanh(x):
    x32 = np.clip(x, -20.0, 20.0)
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x32 + 0.044715 * x32 * x32 * x32)))

def _erf_approx(x):
    sgn = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * np.exp(-np.clip(ax * ax, 0.0, 80.0))
    return sgn * y

def gelu_exact(x):
    return 0.5 * x * (1.0 + _erf_approx(x * 0.7071067811865475))

def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)

def find_special_id(tok, text, default_id):
    for i in range(248040, 248120):
        try:
            if tok.decode([i]) == text:
                return i
        except Exception:
            pass
    return default_id

def resize_rgb_bilinear(img_u8, target_h, target_w):
    h, w, c = img_u8.shape
    if h == target_h and w == target_w:
        return img_u8
    ys = np.linspace(0, h - 1, target_h, dtype=np.float32)
    xs = np.linspace(0, w - 1, target_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    dy = (ys - y0)[:, None, None]
    dx = (xs - x0)[None, :, None]
    f = img_u8.astype(np.float32)
    out = (
        f[y0[:, None], x0[None, :]] * (1.0 - dy) * (1.0 - dx)
        + f[y0[:, None], x1[None, :]] * (1.0 - dy) * dx
        + f[y1[:, None], x0[None, :]] * dy * (1.0 - dx)
        + f[y1[:, None], x1[None, :]] * dy * dx
    )
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def align_hw_32(h, w, max_edge=384, mult=32):
    scale = min(1.0, float(max_edge) / float(max(h, w, 1)))
    nh = max(mult * 2, int(round((h * scale) / mult)) * mult)
    nw = max(mult * 2, int(round((w * scale) / mult)) * mult)
    return nh, nw

def _read_pnm_u8(path):
    with open(path, "rb") as f:
        data = f.read()
    if not (data.startswith(b"P6") or data.startswith(b"P5")):
        raise ValueError("Solo P6/P5 PNM supportato nativamente")
    is_rgb = data.startswith(b"P6")
    i = 2
    tokens = []
    n = len(data)
    while len(tokens) < 3 and i < n:
        ch = data[i:i + 1]
        if ch == b"#":
            while i < n and data[i:i + 1] != b"\n":
                i += 1
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < n and not data[j:j + 1].isspace():
                j += 1
            tokens.append(int(data[i:j]))
            i = j
    i += 1
    w, h, _ = tokens
    if is_rgb:
        return np.frombuffer(data[i:i + w * h * 3], dtype=np.uint8).reshape(h, w, 3).copy()
    g = np.frombuffer(data[i:i + w * h], dtype=np.uint8).reshape(h, w)
    return np.repeat(g[:, :, None], 3, axis=2)

def load_media_frames_cli(path, kind="image", max_frames=4, max_edge=384):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if kind == "image" and ext in (".ppm", ".pgm", ".pnm"):
        arr = _read_pnm_u8(path)
        nh, nw = align_hw_32(arr.shape[0], arr.shape[1], max_edge=max_edge)
        return resize_rgb_bilinear(arr, nh, nw)[None, ...]

    if kind == "image":
        try:
            from PIL import Image
            im = Image.open(path).convert("RGB")
            nh, nw = align_hw_32(im.height, im.width, max_edge=max_edge)
            if (im.width, im.height) != (nw, nh):
                im = im.resize((nw, nh))
            return np.asarray(im, dtype=np.uint8)[None, ...]
        except ImportError:
            pass

    ff = shutil.which("ffmpeg")
    if ff:
        if kind == "image":
            vf = f"scale='min({max_edge},iw)':-2"
            p = subprocess.run([ff, "-v", "error", "-i", path, "-vf", vf, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"], capture_output=True, check=True)
            # Parse ppm from stdout
            raw = p.stdout
            hdr_end = raw.find(b"\n255\n")
            if hdr_end == -1:
                hdr_end = raw.find(b"\n255 ")
            dims = raw[:hdr_end].decode("ascii", errors="ignore").split()
            w, h = int(dims[-2]), int(dims[-1])
            pix = np.frombuffer(raw[hdr_end + 5:hdr_end + 5 + w * h * 3], dtype=np.uint8).reshape(h, w, 3).copy()
            nh, nw = align_hw_32(h, w, max_edge=max_edge)
            return resize_rgb_bilinear(pix, nh, nw)[None, ...]
        else:
            # Probe or sample video to evenly spaced PNG/PPM frames via fps filter
            tmp_dir = os.path.join("/tmp", f"dnl_vid_{os.getpid()}")
            os.makedirs(tmp_dir, exist_ok=True)
            try:
                p_dur = subprocess.run([ff, "-i", path], capture_output=True, text=True)
                m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", p_dur.stderr or "")
                dur = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else 4.0
                n_want = max(2, int(max_frames))
                if n_want % 2 == 1:
                    n_want += 1
                fps = max(0.2, n_want / max(0.5, dur))
                subprocess.run(
                    [ff, "-v", "error", "-i", path, "-vf", f"fps={fps:.4f},scale='min({max_edge},iw)':-2", "-frames:v", str(n_want), os.path.join(tmp_dir, "f_%03d.ppm")],
                    check=True,
                )
                fnames = sorted(x for x in os.listdir(tmp_dir) if x.endswith(".ppm"))
                if not fnames:
                    raise RuntimeError("Nessun fotogramma estratto dal video")
                frames = [_read_pnm_u8(os.path.join(tmp_dir, fn)) for fn in fnames]
                nh, nw = align_hw_32(frames[0].shape[0], frames[0].shape[1], max_edge=max_edge)
                frames = [resize_rgb_bilinear(fr, nh, nw) for fr in frames]
                while len(frames) % 2 != 0:
                    frames.append(frames[-1])
                return np.stack(frames, axis=0)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    raise RuntimeError("Per leggere questo file da riga di comando serve Pillow oppure ffmpeg (pkg install ffmpeg), oppure usa DNL Studio da Chrome.")

def safe_encode_chat(tok, prompt, think=False):
    if not hasattr(tok, "encode_chat"):
        return tok.encode(prompt)
    msgs = [{"role": "user", "content": prompt}]
    try:
        ids = list(tok.encode_chat(msgs, add_generation_prompt=True))
    except TypeError:
        try:
            ids = list(tok.encode_chat(msgs))
        except TypeError:
            ids = list(tok.encode_chat(prompt))
    im_start = find_special_id(tok, "<|im_start|>", 248045)
    im_end = find_special_id(tok, "<|im_end|>", 248046)
    if ids and (ids[-1] == im_end or (len(ids) >= 2 and ids[-2] == im_end and ids[-1] == 198)):
        if ids[-1] == im_end:
            ids.append(198)
        ids.extend([im_start] + list(tok.encode("assistant\n")))
    tk_open = find_special_id(tok, "<think>", -1)
    tk_close = find_special_id(tok, "</think>", -1)
    if not think:
        if tk_open >= 0 and tk_close >= 0:
            ids.extend([tk_open] + list(tok.encode("\n")) + [tk_close] + list(tok.encode("\n\n")))
        else:
            ids.extend(list(tok.encode("<think>\n</think>\n\n")))
    else:
        if tk_open >= 0:
            ids.extend([tk_open] + list(tok.encode("\n")))
        else:
            ids.extend(list(tok.encode("<think>\n")))
    return ids

def build_multimodal_user_tokens(tok, prompt, vision_specs, think=False, vis_start=248053, vis_end=248054, img_pad=248056, vid_pad=248057):
    im_start = find_special_id(tok, "<|im_start|>", 248045)
    im_end = find_special_id(tok, "<|im_end|>", 248046)
    tk_open = find_special_id(tok, "<think>", 248068)
    tk_close = find_special_id(tok, "</think>", 248069)
    nl = list(tok.encode("\n"))
    ids = [im_start] + list(tok.encode("user")) + nl
    for kind, n_toks, _ in vision_specs:
        pad_id = vid_pad if kind == "video" else img_pad
        ids.append(vis_start)
        ids.extend([pad_id] * int(n_toks))
        ids.append(vis_end)
    if prompt:
        ids.extend(list(tok.encode(prompt)))
    ids.extend([im_end] + nl + [im_start] + list(tok.encode("assistant")) + nl)
    if think:
        ids.extend([tk_open] + nl)
    else:
        ids.extend([tk_open] + nl + [tk_close] + list(tok.encode("\n\n")))
    return ids

def load_tok(model_dir):
    for p in (os.path.expanduser("~/dnl"), os.path.dirname(os.path.abspath(__file__))):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    import tokenizzatore_qwen4 as tq
    for _, v in vars(tq).items():
        if isinstance(v, type) and not getattr(v, "_is_protocol", False) and v.__module__ == tq.__name__:
            if hasattr(v, "encode") and hasattr(v, "decode"):
                return v(model_dir)
    raise RuntimeError("Classe tokenizzatore non trovata in tokenizzatore_qwen4.py")

class SlotBuffer:
    def __init__(self, cap_bytes=224 * 1024 * 1024):
        self.buf = np.empty(cap_bytes, dtype=np.uint8)
        self.cap = cap_bytes
        self.views = {}
        self.layer_id = -1

    def ensure(self, need):
        if need > self.cap:
            self.buf = np.empty(need, dtype=np.uint8)
            self.cap = need

class ExpertReservoir:
    """Slot dinamico persistente in RAM per expert MoE (LFU + Clock + guardian Android meminfo)."""
    def __init__(self, nlayers, n_exp, exp_is_q4, exp_is_q8, hid, inter, min_liberi_mb, extra_reserve_mb=0, reservoir_mb=-1):
        self.nlayers = int(nlayers)
        self.n_exp = int(n_exp)
        self.exp_is_q4 = bool(exp_is_q4)
        self.exp_is_q8 = bool(exp_is_q8)
        self.hid = int(hid)
        self.inter = int(inter)
        self.min_liberi_mb = float(min_liberi_mb)
        self.safe_floor_mb = float(min_liberi_mb) + 250.0 + float(extra_reserve_mb)
        self.slots = []       # [gu_arr, gus_arr, dn_arr, dns_arr, le_key, last_tick]
        self.index = {}       # (l, e) -> slot_idx
        self.freq = np.zeros((self.nlayers, self.n_exp), dtype=np.uint16)
        self.tick = 0
        self.clock = 0
        self.admit_step = 0
        self.hits = 0
        self.misses = 0
        self.max_slots = 0

        if reservoir_mb == 0 or not self.exp_is_q4:
            return
        if self.exp_is_q4:
            ng_h = self.hid // 32
            ng_i = self.inter // 32
            self.gu_nbytes = 2 * self.inter * (ng_h * 16)
            self.dn_nbytes = self.hid * (ng_i * 16)
            self.gus_nbytes = 2 * self.inter * ng_h * 2
            self.dns_nbytes = self.hid * ng_i * 2
        else:
            self.gu_nbytes = 2 * self.inter * self.hid
            self.dn_nbytes = self.hid * self.inter
            self.gus_nbytes = 2 * self.inter * 4
            self.dns_nbytes = self.hid * 4
        self.exp_bytes = self.gu_nbytes + self.dn_nbytes + self.gus_nbytes + self.dns_nbytes
        exp_mb = self.exp_bytes / (1024.0 * 1024.0)
        _, avail_now = mem_info_mb()
        spare_mb = max(0.0, avail_now - self.safe_floor_mb)
        if reservoir_mb > 0:
            budget_mb = min(float(reservoir_mb), spare_mb)
        else:
            budget_mb = min(1280.0, spare_mb * 0.65)
        n_max = int(budget_mb // exp_mb)
        self.max_slots = n_max if n_max >= 8 else 0

    @property
    def active(self):
        return self.max_slots > 0

    def begin_token(self):
        if not self.active:
            return
        self.tick += 1
        if (self.tick & 127) == 0:
            self.freq >>= 1
        if (self.tick & 31) == 0 and len(self.slots) > 0:
            _, avail_now = mem_info_mb()
            if avail_now < self.min_liberi_mb + 60.0:
                self._trim_emergency()

    def _trim_emergency(self):
        drop = min(max(8, len(self.slots) // 4), len(self.slots))
        if drop <= 0:
            return
        # Rimuove gli slot con frequenza più bassa
        order = sorted(range(len(self.slots)), key=lambda si: (int(self.freq[self.slots[si][4][0], self.slots[si][4][1]]), self.slots[si][5]))
        keep_mask = [True] * len(self.slots)
        for si in order[:drop]:
            keep_mask[si] = False
        new_slots = []
        new_index = {}
        for si, sl in enumerate(self.slots):
            if keep_mask[si]:
                new_index[sl[4]] = len(new_slots)
                new_slots.append(sl)
        self.slots = new_slots
        self.index = new_index
        self.clock = 0
        self.max_slots = len(self.slots)

    def _alloc_slot(self, key):
        if (len(self.slots) & 15) == 0:
            _, avail_now = mem_info_mb()
            if avail_now < self.safe_floor_mb - 60.0:
                self.max_slots = len(self.slots)
                return -1
        if self.exp_is_q4:
            gu = np.empty(self.gu_nbytes, dtype=np.uint8)
            gus = np.empty(self.gus_nbytes // 2, dtype=np.uint16)
            dn = np.empty(self.dn_nbytes, dtype=np.uint8)
            dns = np.empty(self.dns_nbytes // 2, dtype=np.uint16)
        else:
            gu = np.empty(self.gu_nbytes, dtype=np.int8)
            gus = np.empty(self.gus_nbytes // 4, dtype=np.float32)
            dn = np.empty(self.dn_nbytes, dtype=np.int8)
            dns = np.empty(self.dns_nbytes // 4, dtype=np.float32)
        si = len(self.slots)
        self.slots.append([gu, gus, dn, dns, key, self.tick])
        self.index[key] = si
        return si

    def touch_and_split(self, l, exp_ids, weights):
        hits = []
        misses = []
        hit_slots = set()
        row_freq = self.freq[l]
        for k, ei in enumerate(exp_ids):
            e = int(ei)
            cur_f = int(row_freq[e])
            if cur_f < 65000:
                row_freq[e] = cur_f + 1
            key = (l, e)
            si = self.index.get(key)
            if si is not None:
                sl = self.slots[si]
                sl[5] = self.tick
                hit_slots.add(si)
                hits.append((sl, float(weights[k])))
                self.hits += 1
            else:
                misses.append((e, float(weights[k])))
                self.misses += 1
        return hits, misses, hit_slots

    def touch_batch(self, l, exp_ids):
        row_freq = self.freq[l]
        for ei in exp_ids:
            e = int(ei)
            cur_f = int(row_freq[e])
            if cur_f < 65000:
                row_freq[e] = cur_f + 1

    def get_slot(self, l, e):
        si = self.index.get((l, int(e)))
        if si is not None:
            sl = self.slots[si]
            sl[5] = self.tick
            return sl
        return None

    def claim_slot_for_miss(self, l, e, protected_slots):
        if not self.active:
            return None
        key = (l, e)
        si = self.index.get(key)
        if si is not None:
            protected_slots.add(si)
            self.slots[si][5] = self.tick
            return self.slots[si]
        if len(self.slots) < self.max_slots:
            nsi = self._alloc_slot(key)
            if nsi >= 0:
                protected_slots.add(nsi)
                return self.slots[nsi]
        n = len(self.slots)
        if n <= 0:
            return None
        self.admit_step += 1
        best_si = -1
        best_score = None
        tries = min(12, n)
        for _ in range(tries):
            cand = self.clock % n
            self.clock += 1
            if cand in protected_slots:
                continue
            cl, ce = self.slots[cand][4]
            sc = (int(self.freq[cl, ce]), self.slots[cand][5])
            if best_score is None or sc < best_score:
                best_score = sc
                best_si = cand
        if best_si < 0:
            return None
        mf = int(self.freq[l, e])
        if mf > best_score[0] or (self.admit_step & 7) == 0:
            old_key = self.slots[best_si][4]
            if old_key in self.index:
                del self.index[old_key]
            self.slots[best_si][4] = key
            self.slots[best_si][5] = self.tick
            self.index[key] = best_si
            protected_slots.add(best_si)
            return self.slots[best_si]
        return None

class Qwen4Engine:
    def __init__(self, model_dir, cpu_threads=5, io_threads=None, pin_layers="auto", min_liberi_mb=1800, diag=False, extra_reserve_mb=0, use_sdot=True, exp_scale_cache=False, exp_overlap=None, exp_row4=False, exp_lm_cauchy=False, exp_lm_pin=None, exp_no_fadvise=None, exp_topk=0, reservoir_mb=-1):
        self.model_dir = model_dir
        self.cpu_threads = cpu_threads
        io_req = int(io_threads) if (io_threads is not None and int(io_threads) > 0) else 0
        self.io_threads = io_req if io_req > 0 else 4
        self.min_liberi_mb = min_liberi_mb
        self.diag = diag

        self.kern = load_c_kernel()
        self.use_sdot = bool(use_sdot and self.kern.i8_has_sdot())
        self.last_prof = None
        self.store = SafetensorsStore(model_dir, self.kern, io_threads=self.io_threads)
        cfg_raw = json.load(open(os.path.join(model_dir, "config.json")))
        self.cfg_raw = cfg_raw
        self.tcfg = cfg_raw.get("text_config", cfg_raw)
        self.vcfg = cfg_raw.get("vision_config", {})
        self.nlayers = int(self.tcfg.get("num_hidden_layers", 40))
        self.hid = int(self.tcfg.get("hidden_size", 2048))
        self.hc = int(self.tcfg.get("hc_count", 4))
        self.eps = float(self.tcfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(self.tcfg.get("rope_theta", 10000000.0))
        self.rot_frac = float(self.tcfg.get("partial_rotary_factor", 0.25))
        self.full_interval = int(self.tcfg.get("full_attention_interval", 4))
        self.n_exp = int(self.tcfg.get("num_experts", 256))
        self.model_k_exp = int(self.tcfg.get("num_experts_per_tok", 8))
        self.exp_topk_override = int(exp_topk) if exp_topk and int(exp_topk) > 0 else 0
        self.k_exp = max(1, min(self.model_k_exp, self.exp_topk_override)) if self.exp_topk_override else self.model_k_exp
        self.inter = int(self.tcfg.get("moe_intermediate_size", 512))
        self.norm_topk_prob = bool(self.tcfg.get("norm_topk_prob", True))
        self.routed_scaling = float(self.tcfg.get("routed_scaling_factor", 1.0))
        self.output_gate_type = str(self.tcfg.get("output_gate_type", "silu")).lower()
        self.ngram_size = int(self.tcfg.get("ngram_size", 3))
        self.heads_per_ngram = int(self.tcfg.get("heads_per_ngram", 8))
        self.ple_ksize = int(self.tcfg.get("ple_conv_kernel_size", 4))
        self.ple_conv_len = (self.ple_ksize - 1) * self.ngram_size + 1

        rope_sc = self.tcfg.get("rope_scaling") or {}
        self.mrope_section = list(rope_sc.get("mrope_section", self.tcfg.get("mrope_section", [11, 11, 10])))
        self.mrope_interleaved = bool(rope_sc.get("mrope_interleaved", self.tcfg.get("mrope_interleaved", True)))

        self.vis_start_id = int(cfg_raw.get("vision_start_token_id", 248053))
        self.vis_end_id = int(cfg_raw.get("vision_end_token_id", 248054))
        self.image_pad_id = int(cfg_raw.get("image_token_id", 248056))
        self.video_pad_id = int(cfg_raw.get("video_token_id", 248057))

        self.vis_patch = int(self.vcfg.get("patch_size", 16))
        self.vis_tpatch = int(self.vcfg.get("temporal_patch_size", 2))
        self.vis_merge = int(self.vcfg.get("spatial_merge_size", 2))
        self.vis_act = str(self.vcfg.get("hidden_act", "gelu_pytorch_tanh")).lower()

        pp_path = os.path.join(model_dir, "preprocessor_config.json")
        ppcfg = json.load(open(pp_path)) if os.path.exists(pp_path) else {}
        self.vis_mean = np.array(ppcfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.vis_std = np.array(ppcfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)

        self.is_q4 = any(k.endswith(".q4") for k in self.store.tensors)
        self.is_q8 = any(k.endswith(".q8") for k in self.store.tensors)
        self.is_quant = self.is_q4 or self.is_q8
        if io_req <= 0:
            self.io_threads = 12 if self.is_quant else 4
            self.store.io_threads = self.io_threads
        self.exp_overlap = bool(self.is_quant if exp_overlap is None else exp_overlap)
        self.exp_lm_pin_req = bool(self.is_quant if exp_lm_pin is None else exp_lm_pin)
        self.exp_no_fadvise = bool(self.is_quant if exp_no_fadvise is None else exp_no_fadvise)
        self.io_dontneed = 0 if self.exp_no_fadvise else 1

        self.lm_prefix = self._find_prefix("embed_tokens.weight", exclude_pref="mtp.")
        self.vis_prefix = self._find_prefix("patch_embed.proj.weight", optional=True)
        self.mtp_prefix = self._find_prefix("fc_embedding.weight", optional=True)
        if "lm_head.weight.q4" in self.store.tensors:
            self.lm_head_name = "lm_head.weight.q4"
        elif "lm_head.weight.q8" in self.store.tensors:
            self.lm_head_name = "lm_head.weight.q8"
        elif "lm_head.weight" in self.store.tensors:
            self.lm_head_name = "lm_head.weight"
        else:
            lp = self._find_prefix("lm_head.weight", exclude_pref="mtp.")
            self.lm_head_name = self._res_base(lp + "lm_head.weight")
        self.lm_head_scale = None
        if self.lm_head_name.endswith(".q4"):
            self.lm_head_scale = self.store.read_array(self.lm_head_name[:-3] + ".scale", as_f32=False, dontneed=self.io_dontneed)
        elif self.lm_head_name.endswith(".q8"):
            self.lm_head_scale = self.store.read_array(self.lm_head_name[:-3] + ".scale", as_f32=True, dontneed=self.io_dontneed)
        self.embed_name = self._res_base(self.lm_prefix + "embed_tokens.weight")
        self.vocab_size = self.store.tensors[self.lm_head_name][4][0]

        self.layer_fixed = []
        max_fixed = 0
        for l in range(self.nlayers):
            pref = f"{self.lm_prefix}layers.{l}."
            names = []
            tot = 0
            for nm, meta in self.store.tensors.items():
                if not nm.startswith(pref):
                    continue
                if ".experts." in nm or "ngram_embedding" in nm:
                    continue
                names.append(nm)
                tot += (meta[2] + 63) & ~63
            names.sort()
            self.layer_fixed.append((names, tot))
            if tot > max_fixed:
                max_fixed = tot

        gu_name = self._res_base(f"{self.lm_prefix}layers.0.mlp.experts.gate_up_proj")
        dn_name = self._res_base(f"{self.lm_prefix}layers.0.mlp.experts.down_proj")
        self.exp_is_q4 = gu_name.endswith(".q4") and dn_name.endswith(".q4")
        self.exp_is_q8 = gu_name.endswith(".q8") and dn_name.endswith(".q8")
        if self.exp_is_q4:
            ng_h = self.hid // 32
            ng_i = self.inter // 32
            self.exp_gu_bytes = self.k_exp * 2 * self.inter * (ng_h * 16)
            self.exp_dn_bytes = self.k_exp * self.hid * (ng_i * 16)
            self.exp_gu_s_bytes = ((self.k_exp * 2 * self.inter * ng_h * 2) + 63) & ~63
            self.exp_dn_s_bytes = ((self.k_exp * self.hid * ng_i * 2) + 63) & ~63
        elif self.exp_is_q8:
            self.exp_gu_bytes = self.k_exp * 2 * self.inter * self.hid
            self.exp_dn_bytes = self.k_exp * self.hid * self.inter
            self.exp_gu_s_bytes = ((self.k_exp * 2 * self.inter * 4) + 63) & ~63
            self.exp_dn_s_bytes = ((self.k_exp * self.hid * 4) + 63) & ~63
        else:
            self.exp_gu_bytes = self.k_exp * 2 * self.inter * self.hid * 2
            self.exp_dn_bytes = self.k_exp * self.hid * self.inter * 2
            self.exp_gu_s_bytes = 0
            self.exp_dn_s_bytes = 0
        gu0_shp = self.store.tensors[gu_name][4]
        dn0_shp = self.store.tensors[dn_name][4]
        self.gu_t = 1 if gu0_shp[1] == self.hid else 0
        self.dn_t = 1 if dn0_shp[1] == self.inter else 0
        min_slot = (64 if (self.is_q4 and not self.is_q8) else (96 if self.is_quant else 224)) * 1024 * 1024
        slot_need = max_fixed + self.exp_gu_bytes + self.exp_dn_bytes + self.exp_gu_s_bytes + self.exp_dn_s_bytes + 256
        slot_cap = max(slot_need, min_slot)
        self.slots = [SlotBuffer(slot_cap) for _ in range(4)]

        self.mixer = self._load_mixer()
        self.ple_meta = self._load_ple_meta()

        _, avail = mem_info_mb()
        lm_need_mb = self.store.tensors[self.lm_head_name][2] / (1024.0 * 1024.0)
        if pin_layers == "auto":
            slots_mb = (4 * slot_cap) / (1024 * 1024)
            reserve_mb = (180.0 if (self.is_q4 and not self.is_q8) else (200.0 if self.is_quant else 360.0)) + (135.0 if (exp_scale_cache and self.exp_is_q8) else 0.0)
            raw_budget_mb = max(0.0, avail - self.min_liberi_mb - slots_mb - reserve_mb - extra_reserve_mb)
            lm_reserve_mb = lm_need_mb if (self.exp_lm_pin_req and raw_budget_mb >= lm_need_mb + 64.0) else 0.0
            budget_mb = max(0.0, raw_budget_mb - lm_reserve_mb)
            n_pin = 0
            acc_mb = 0.0
            for l in range(self.nlayers):
                mb = self.layer_fixed[l][1] / (1024 * 1024)
                if acc_mb + mb <= budget_mb:
                    acc_mb += mb
                    n_pin += 1
                else:
                    break
        else:
            n_pin = min(int(pin_layers), self.nlayers)
        self.pinned = {}
        min_headroom = 160 if self.is_quant else 250
        for l in range(n_pin):
            _, avail_now = mem_info_mb()
            if avail_now < self.min_liberi_mb + min_headroom:
                break
            self.pinned[l] = self._load_fixed_into_new(l)
        self.n_pinned = len(self.pinned)

        self.gdn_S = {}
        self.gdn_conv = {}
        self.kv_k = {}
        self.kv_v = {}
        self.kv_len = {}
        self.ple_conv = {}
        self.tok_hist = []
        self.next_rope_pos = 0
        self._pf_thread = None
        self._pf_slot = -1
        self._pf_err = None
        self.reset_state()

        self.tmp_moe_out = np.zeros(self.hid, dtype=np.float32)
        self.tmp_moe_scr = np.zeros(self.k_exp * (self.hid + 2 * self.inter), dtype=np.float32)
        self.extra_reserve_mb = int(extra_reserve_mb)
        self.tmp_logits = np.zeros(self.vocab_size, dtype=np.float32)
        self.tmp_inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))
        self.exp_scale_cache_on = bool(exp_scale_cache and self.exp_is_q8)
        self.exp_row4 = bool(exp_row4 and self.use_sdot)
        self.exp_lm_cauchy = bool(exp_lm_cauchy and self.is_q8 and self.lm_head_name.endswith(".q8") and self.lm_head_scale is not None)
        self.lm_head_pinned = None
        self.exp_scales = {}
        self.lm_block_rows = 2048
        self.lm_row_norms = None
        self.lm_block_max_norm = None
        self.last_x_final = None
        if self.exp_scale_cache_on:
            self._preload_exp_scales()
        if self.exp_lm_pin_req:
            self._pin_lm_head()
        if self.exp_lm_cauchy:
            self._build_lm_norms()
        self.reservoir = ExpertReservoir(
            self.nlayers, self.n_exp, self.exp_is_q4, self.exp_is_q8,
            self.hid, self.inter, self.min_liberi_mb,
            extra_reserve_mb=self.extra_reserve_mb,
            reservoir_mb=reservoir_mb,
        )

    def _pin_lm_head(self):
        fd, off, nbytes, dtype, shape = self.store.tensors[self.lm_head_name]
        need_mb = nbytes / (1024.0 * 1024.0)
        _, av_now = mem_info_mb()
        if av_now - need_mb < self.min_liberi_mb:
            print(f"[LM-PIN] Skip sicuro: Avail={av_now:.0f}MB non basta per {need_mb:.0f}MB mantenendo {self.min_liberi_mb}MB liberi", flush=True)
            return
        rows, cols = shape
        raw = np.empty(nbytes, dtype=np.uint8)
        ns = max(1, min(self.io_threads, nbytes // (1024 * 1024)))
        step = (nbytes // ns) & ~4095
        if ns <= 1 or step <= 0:
            self.store.batch_read_into([(fd, off, nbytes, raw.ctypes.data)], dontneed=self.io_dontneed)
        else:
            specs = []
            pos = 0
            for i in range(ns):
                ln = (nbytes - pos) if (i == ns - 1) else step
                specs.append((fd, off + pos, ln, raw.ctypes.data + pos))
                pos += ln
            self.store.batch_read_into(specs, dontneed=self.io_dontneed)
        if dtype == "U8" and self.lm_head_scale is not None:
            self.lm_head_pinned = raw.reshape(rows, cols)
        elif dtype == "I8" and self.lm_head_scale is not None:
            self.lm_head_pinned = raw.view(np.int8).reshape(rows, cols)
        else:
            self.lm_head_pinned = raw.view(np.uint16).reshape(rows, cols)

    def _preload_exp_scales(self):
        for l in range(self.nlayers):
            _, av_now = mem_info_mb()
            if av_now < self.min_liberi_mb + 64:
                break
            mp = f"{self.lm_prefix}layers.{l}.mlp."
            gu_q = self._res_base(mp + "experts.gate_up_proj")
            dn_q = self._res_base(mp + "experts.down_proj")
            gus = self.store.read_array(gu_q[:-3] + ".scale", as_f32=True, dontneed=1).reshape(self.n_exp, 2 * self.inter)
            dns = self.store.read_array(dn_q[:-3] + ".scale", as_f32=True, dontneed=1).reshape(self.n_exp, self.hid)
            self.exp_scales[l] = (np.ascontiguousarray(gus, dtype=np.float32), np.ascontiguousarray(dns, dtype=np.float32))

    def _build_lm_norms(self):
        fd, off, _, dtype, shape = self.store.tensors[self.lm_head_name]
        rows, cols = shape
        if dtype != "I8" or self.lm_head_scale is None:
            self.exp_lm_cauchy = False
            return
        norms = np.empty(rows, dtype=np.float32)
        chunk_rows = min(rows, self.slots[0].cap // cols)
        r0 = 0
        while r0 < rows:
            cnt = min(chunk_rows, rows - r0)
            tot_b = cnt * cols
            ns = max(1, min(self.io_threads, tot_b // (1024 * 1024)))
            step = (tot_b // ns) & ~4095 if ns > 1 else tot_b
            specs = []
            pos = 0
            dst_base = self.slots[0].buf.ctypes.data
            for i in range(ns if step > 0 else 1):
                ln = (tot_b - pos) if (i == ns - 1 or step <= 0) else step
                specs.append((fd, off + r0 * cols + pos, ln, dst_base + pos))
                pos += ln
            self.store.batch_read_into(specs, dontneed=1)
            w_ch = self.slots[0].buf[:tot_b].view(np.int8).reshape(cnt, cols)
            s_ch = self.lm_head_scale[r0:r0 + cnt]
            n_ch = norms[r0:r0 + cnt]
            self.kern.i8_row_norms(ptr_i8(w_ch), ptr_f32(s_ch), ptr_f32(n_ch), cnt, cols, self.cpu_threads)
            r0 += cnt
        self.slots[0].layer_id = -1
        self.lm_row_norms = norms
        br = self.lm_block_rows
        nb = (rows + br - 1) // br
        bmax = np.empty(nb, dtype=np.float32)
        for b in range(nb):
            bmax[b] = float(np.max(norms[b * br:min(rows, (b + 1) * br)]))
        self.lm_block_max_norm = bmax

    def _find_prefix(self, suffix, optional=False, exclude_pref=None):
        for k in sorted(self.store.tensors):
            if exclude_pref and k.startswith(exclude_pref):
                continue
            if k.endswith(suffix):
                return k[:-len(suffix)]
            if k.endswith(suffix + ".q4") or k.endswith(suffix + ".q8"):
                return k[:-(len(suffix) + 3)]
        if optional:
            return None
        raise KeyError(f"Tensore non trovato: *{suffix}")

    def _res_base(self, name):
        for cand in (name + ".q4", name + ".q8", name, name + ".weight.q4", name + ".weight.q8", name + ".weight"):
            if cand in self.store.tensors:
                return cand
        if name.endswith(".weight"):
            stem = name[:-7]
            for cand in (stem + ".q4", stem + ".q8", stem):
                if cand in self.store.tensors:
                    return cand
        raise KeyError(name)

    def _res(self, name):
        if name in self.store.tensors:
            return name
        if name + ".weight" in self.store.tensors:
            return name + ".weight"
        if name.endswith(".weight") and name[:-7] in self.store.tensors:
            return name[:-7]
        raise KeyError(name)

    def _read_weight(self, name):
        base = self._res_base(name)
        if base.endswith(".q4") or base.endswith(".q8"):
            return (
                self.store.read_array(base, as_f32=False, dontneed=1),
                self.store.read_array(base[:-3] + ".scale", as_f32=base.endswith(".q8"), dontneed=1),
            )
        return self.store.read_array(base, as_f32=False, dontneed=1)

    def _load_mixer(self):
        p = self.lm_prefix + "hyper_connection_mixer."
        return {
            "hc_norm": self.store.read_array(p + "hc_norm.weight", as_f32=True, dontneed=1),
            "down": self._read_weight(p + "input_mix_weight_down.weight"),
            "up": self._read_weight(p + "input_mix_weight_up.weight"),
        }

    def _load_ple_meta(self):
        ple_layers = sorted(set(
            int(m.group(1))
            for k in self.store.tensors
            for m in [re.search(r"layers\.(\d+)\.ple\.", k)] if m
        ))
        if not ple_layers:
            return None
        pl = ple_layers[0]
        p = f"{self.lm_prefix}layers.{pl}.ple.ple_embedding."
        shard_names = [
            k for k in self.store.tensors
            if k.startswith(p + "ngram_embedding") and not k.endswith(".scale")
        ]
        if not shard_names:
            return None
        def _sh_num(k):
            m = re.search(r"(\d+)(?:\.weight)?(?:\.q[48])?$", k)
            return int(m.group(1)) if m else 0
        shard_names.sort(key=_sh_num)
        is_q4 = shard_names[0].endswith(".q4")
        is_q8 = shard_names[0].endswith(".q8")
        offsets = self.store.read_array(self._res(p + "ngram_heads_offsets"), dontneed=1)
        vsizes = self.store.read_array(self._res(p + "ngram_heads_vocab_sizes"), dontneed=1)
        mult = self.store.read_array(self._res(p + "layer_multipliers"), dontneed=1)
        shards = [self.store.tensors[k] for k in shard_names]
        scale_shards = [self.store.tensors[k[:-3] + ".scale"] for k in shard_names] if (is_q4 or is_q8) else None
        if is_q4:
            emb_dim = int(shards[0][4][1]) * 2
            row_bytes = int(shards[0][4][1])
            scale_row_bytes = int(scale_shards[0][4][1]) * 2
        elif is_q8:
            emb_dim = int(shards[0][4][1])
            row_bytes = emb_dim
            scale_row_bytes = 4
        else:
            emb_dim = int(shards[0][4][1]) if len(shards[0][4]) >= 2 else 128
            row_bytes = emb_dim * 2
            scale_row_bytes = 0
        shard_starts = []
        tot_rows = 0
        for s in shards:
            shard_starts.append(tot_rows)
            tot_rows += int(s[4][0])
        return {
            "layer": pl, "ple_layers": ple_layers, "offsets": offsets, "vsizes": vsizes, "mult": mult,
            "is_q4": is_q4, "is_q8": is_q8, "emb_dim": emb_dim, "row_bytes": row_bytes,
            "scale_row_bytes": scale_row_bytes, "shard_starts": shard_starts,
            "tot_rows": int(tot_rows), "shards": shards, "scale_shards": scale_shards,
        }

    def _load_fixed_into_new(self, l):
        names, _ = self.layer_fixed[l]
        return {nm: self.store.read_array(nm, as_f32=False, dontneed=1) for nm in names}

    def _load_fixed_into_slot(self, l, slot_idx):
        sb = self.slots[slot_idx]
        if sb.layer_id == l and sb.views:
            return sb.views
        names, tot = self.layer_fixed[l]
        sb.ensure(tot + self.exp_gu_bytes + self.exp_dn_bytes + self.exp_gu_s_bytes + self.exp_dn_s_bytes + 256)
        specs = []
        views = {}
        cur = 0
        base_ptr = sb.buf.ctypes.data
        for nm in names:
            fd, off, nbytes, dtype, shape = self.store.tensors[nm]
            specs.append((fd, off, nbytes, base_ptr + cur))
            raw_view = sb.buf[cur:cur + nbytes]
            if dtype == "F32":
                views[nm] = raw_view.view(np.float32).reshape(shape)
            elif dtype == "I64":
                views[nm] = raw_view.view(np.int64).reshape(shape)
            elif dtype == "I8":
                views[nm] = raw_view.view(np.int8).reshape(shape)
            elif dtype == "U8":
                views[nm] = raw_view.view(np.uint8).reshape(shape)
            else:
                views[nm] = raw_view.view(np.uint16).reshape(shape)
            cur += (nbytes + 63) & ~63
        self.store.batch_read_into(specs, dontneed=1)
        sb.views = views
        sb.layer_id = l
        return views

    def start_prefetch(self, l):
        self.wait_prefetch()
        if l >= self.nlayers or l in self.pinned:
            return
        sidx = l % 4
        if self.slots[sidx].layer_id == l:
            return
        self._pf_slot = sidx
        self._pf_err = None
        def _run():
            try:
                self._load_fixed_into_slot(l, sidx)
            except Exception as e:
                self._pf_err = e
        self._pf_thread = threading.Thread(target=_run, daemon=True)
        self._pf_thread.start()

    def wait_prefetch(self):
        if self._pf_thread is not None:
            self._pf_thread.join()
            self._pf_thread = None
            if self._pf_err is not None:
                raise self._pf_err

    def reset_state(self):
        self.wait_prefetch()
        self.gdn_S.clear()
        self.gdn_conv.clear()
        self.kv_k.clear()
        self.kv_v.clear()
        self.kv_len.clear()
        self.tok_hist = []
        self.next_rope_pos = 0
        for l in range(self.nlayers):
            if (l % self.full_interval) != (self.full_interval - 1):
                self.gdn_S[l] = np.zeros((32, 128, 128), dtype=np.float32)
                self.gdn_conv[l] = np.zeros((8192, 4), dtype=np.float32)
            else:
                self.kv_k[l] = np.zeros((64, 2, 256), dtype=np.float32)
                self.kv_v[l] = np.zeros((64, 2, 256), dtype=np.float32)
                self.kv_len[l] = 0
        ple_ls = self.ple_meta["ple_layers"] if self.ple_meta else []
        self.ple_conv = {
            pl: np.zeros((self.hc * self.hid, self.ple_conv_len), dtype=np.float32)
            for pl in ple_ls
        }

    def scatta_foto(self, includi_kv=True):
        """Istantanea esatta dello stato ricorrente + KV di Qwen4 (~65 MB) per cache prompt di sistema."""
        self.wait_prefetch()
        return {
            "gdn_S": {k: v.copy() for k, v in self.gdn_S.items()},
            "gdn_conv": {k: v.copy() for k, v in self.gdn_conv.items()},
            "kv_k": {k: v[:self.kv_len[k]].copy() for k, v in self.kv_k.items()},
            "kv_v": {k: v[:self.kv_len[k]].copy() for k, v in self.kv_v.items()},
            "kv_len": dict(self.kv_len),
            "ple_conv": {k: v.copy() for k, v in self.ple_conv.items()},
            "tok_hist": list(self.tok_hist),
            "next_rope_pos": int(self.next_rope_pos),
        }

    def ripristina_foto(self, foto):
        """Ripristina istantaneamente una foto scattata con scatta_foto()."""
        self.wait_prefetch()
        self.gdn_S = {k: v.copy() for k, v in foto["gdn_S"].items()}
        self.gdn_conv = {k: v.copy() for k, v in foto["gdn_conv"].items()}
        self.kv_len = dict(foto["kv_len"])
        self.kv_k = {}
        self.kv_v = {}
        for l, kn in foto["kv_k"].items():
            vn = foto["kv_v"][l]
            cap = max(64, kn.shape[0])
            kb = np.zeros((cap, kn.shape[1], kn.shape[2]), dtype=np.float32)
            vb = np.zeros((cap, vn.shape[1], vn.shape[2]), dtype=np.float32)
            if kn.shape[0] > 0:
                kb[:kn.shape[0]] = kn
                vb[:vn.shape[0]] = vn
            self.kv_k[l] = kb
            self.kv_v[l] = vb
        self.ple_conv = {k: v.copy() for k, v in foto["ple_conv"].items()}
        self.tok_hist = list(foto["tok_hist"])
        self.next_rope_pos = int(foto["next_rope_pos"])

    @staticmethod
    def _weight_shape(w):
        if isinstance(w, tuple):
            wq, ws = w
            if wq.dtype == np.uint8 and ws.dtype == np.uint16:
                return (wq.shape[0], ws.shape[1] * 32)
            return wq.shape
        return w.shape

    def matvec(self, w, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if isinstance(w, tuple):
            wq, ws = w
            if wq.dtype == np.uint8 and ws.dtype == np.uint16:
                rows = wq.shape[0]
                cols = ws.shape[1] * 32
                if x.shape != (cols,):
                    raise ValueError(f"matvec q4 shape mismatch: w=({rows},{cols}) x={x.shape}")
                y = np.empty(rows, dtype=np.float32)
                self.kern.q4_matvec(ptr_u8(wq), ptr_u16(ws), ptr_f32(x), ptr_f32(y), rows, cols, self.cpu_threads, 1 if self.use_sdot else 0)
                return y
            rows, cols = wq.shape
            if x.shape != (cols,):
                raise ValueError(f"matvec shape mismatch: w={wq.shape} x={x.shape}")
            y = np.empty(rows, dtype=np.float32)
            if self.exp_row4:
                self.kern.i8_matvec_r4(ptr_i8(wq), ptr_f32(ws), ptr_f32(x), ptr_f32(y), rows, cols, self.cpu_threads, 1 if self.use_sdot else 0)
            else:
                self.kern.i8_matvec(ptr_i8(wq), ptr_f32(ws), ptr_f32(x), ptr_f32(y), rows, cols, self.cpu_threads, 1 if self.use_sdot else 0)
            return y
        rows, cols = w.shape
        if x.shape != (cols,):
            raise ValueError(f"matvec shape mismatch: w={w.shape} x={x.shape}")
        y = np.empty(rows, dtype=np.float32)
        if w.dtype == np.uint16:
            self.kern.bf16_matvec(ptr_u16(w), ptr_f32(x), ptr_f32(y), rows, cols, self.cpu_threads)
        else:
            np.matmul(w, x, out=y)
        return y

    def matmul(self, w, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        M = X.shape[0]
        if isinstance(w, tuple):
            wq, ws = w
            if wq.dtype == np.uint8 and ws.dtype == np.uint16:
                rows = wq.shape[0]
                cols = ws.shape[1] * 32
                if X.shape[1] != cols:
                    raise ValueError(f"matmul q4 shape mismatch: w=({rows},{cols}) X={X.shape}")
                Y = np.empty((M, rows), dtype=np.float32)
                self.kern.q4_matmul(ptr_u8(wq), ptr_u16(ws), ptr_f32(X), ptr_f32(Y), M, rows, cols, self.cpu_threads, 1 if self.use_sdot else 0)
                return Y
            rows, cols = wq.shape
            if X.shape[1] != cols:
                raise ValueError(f"matmul shape mismatch: w={wq.shape} X={X.shape}")
            Y = np.empty((M, rows), dtype=np.float32)
            self.kern.i8_matmul(ptr_i8(wq), ptr_f32(ws), ptr_f32(X), ptr_f32(Y), M, rows, cols, self.cpu_threads, 1 if self.use_sdot else 0)
            return Y
        rows, cols = w.shape
        if X.shape[1] != cols:
            raise ValueError(f"matmul shape mismatch: w={w.shape} X={X.shape}")
        Y = np.empty((M, rows), dtype=np.float32)
        if w.dtype == np.uint16:
            self.kern.bf16_matmul(ptr_u16(w), ptr_f32(X), ptr_f32(Y), M, rows, cols, self.cpu_threads)
        else:
            np.matmul(X, w.T, out=Y)
        return Y

    def _v(self, views, nm):
        if nm + ".q4" in views:
            return (views[nm + ".q4"], views[nm + ".scale"])
        if nm + ".q8" in views:
            return (views[nm + ".q8"], views[nm + ".scale"])
        if nm in views:
            return views[nm]
        if nm + ".weight.q4" in views:
            return (views[nm + ".weight.q4"], views[nm + ".weight.scale"])
        if nm + ".weight.q8" in views:
            return (views[nm + ".weight.q8"], views[nm + ".weight.scale"])
        if nm + ".weight" in views:
            return views[nm + ".weight"]
        if nm.endswith(".weight"):
            stem = nm[:-7]
            if stem + ".q4" in views:
                return (views[stem + ".q4"], views[stem + ".scale"])
            if stem + ".q8" in views:
                return (views[stem + ".q8"], views[stem + ".scale"])
            if stem in views:
                return views[stem]
        raise KeyError(nm)

    def _get_f32(self, views, nm):
        a = self._v(views, nm)
        if isinstance(a, tuple):
            wq, ws = a
            if wq.dtype == np.uint8 and ws.dtype == np.uint16:
                ng = ws.shape[-1]
                p = wq.reshape(*ws.shape[:-1], ng, 16)
                lo = (p & 0x0F).astype(np.int8) - 8
                hi = (p >> 4).astype(np.int8) - 8
                sc = bf16_to_f32(ws)[..., None]
                return (np.concatenate([lo, hi], axis=-1).astype(np.float32) * sc).reshape(*ws.shape[:-1], ng * 32)
            return wq.astype(np.float32) * ws[..., None]
        return a if a.dtype == np.float32 else bf16_to_f32(a)

    def _hc_in(self, h, views, sub):
        inv_hc = 1.0 / float(self.hc)
        hc_norm = self._get_f32(views, sub + "hc_norm.weight")
        hn = rmsnorm(h, hc_norm, self.eps, offset=1.0)
        hn_flat = hn.reshape(self.hc * self.hid)
        lr = silu(self.matvec(self._v(views, sub + "input_mix_weight_down.weight"), hn_flat) * inv_hc)
        mix_w = sigmoid(self.matvec(self._v(views, sub + "input_mix_weight_up.weight"), lr)).reshape(self.hc, self.hid)
        x_in = (mix_w * hn).mean(axis=0)
        return hn_flat, x_in

    def _hc_in_batch(self, h, views, sub):
        T = h.shape[0]
        inv_hc = 1.0 / float(self.hc)
        hc_norm = self._get_f32(views, sub + "hc_norm.weight")
        hn = rmsnorm(h, hc_norm, self.eps, offset=1.0)
        hn_flat = np.ascontiguousarray(hn.reshape(T, self.hc * self.hid))
        lr = silu(self.matmul(self._v(views, sub + "input_mix_weight_down.weight"), hn_flat) * inv_hc)
        mix_w = sigmoid(self.matmul(self._v(views, sub + "input_mix_weight_up.weight"), lr)).reshape(T, self.hc, self.hid)
        x_in = (mix_w * hn).mean(axis=1)
        return hn_flat, x_in

    def _hc_out(self, h, hn_flat, y, views, sub):
        inj = 2.0 * sigmoid(self.matvec(self._v(views, sub + "block_inject_weight.weight"), hn_flat) / float(self.hc))
        h += inj[:, None] * y[None, :]

    def _hc_out_batch(self, h, hn_flat, y, views, sub):
        inj = 2.0 * sigmoid(self.matmul(self._v(views, sub + "block_inject_weight.weight"), hn_flat) / float(self.hc))
        h += inj[:, :, None] * y[:, None, :]

    def _run_gdn(self, l, x_in, views, pref):
        lp = pref + "linear_attn."
        qkv_raw = self.matvec(self._v(views, lp + "in_proj_qkv.weight"), x_in)
        cw = np.ascontiguousarray(self._get_f32(views, lp + "conv1d.weight").reshape(8192, 4), dtype=np.float32)
        qkv = np.empty(8192, dtype=np.float32)
        self.kern.causal_conv_silu(ptr_f32(self.gdn_conv[l]), ptr_f32(cw), ptr_f32(qkv_raw), ptr_f32(qkv), 8192, 4)

        q = qkv[:2048].reshape(16, 128)
        k = qkv[2048:4096].reshape(16, 128)
        v = qkv[4096:].reshape(32, 128)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + self.eps) * (1.0 / math.sqrt(128.0))
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + self.eps)

        a = self.matvec(self._v(views, lp + "in_proj_a.weight"), x_in)
        b = self.matvec(self._v(views, lp + "in_proj_b.weight"), x_in)
        A_log = self._get_f32(views, lp + "A_log")
        dt_bias = self._get_f32(views, lp + "dt_bias")
        x_dt = a + dt_bias
        softplus = np.where(x_dt > 20.0, x_dt, np.log1p(np.exp(np.clip(x_dt, -40.0, 20.0))))
        decay = np.exp(-np.exp(A_log) * softplus).astype(np.float32)
        beta = sigmoid(b).astype(np.float32)

        gdn_out = np.empty((32, 128), dtype=np.float32)
        self.kern.gdn_step_mt(ptr_f32(self.gdn_S[l]), ptr_f32(q), ptr_f32(k), ptr_f32(v),
                              ptr_f32(decay), ptr_f32(beta), ptr_f32(gdn_out), 16, 32, 128, 128, self.cpu_threads)

        nw = self._get_f32(views, lp + "norm.weight")
        gdn_out = rmsnorm(gdn_out, nw, self.eps, offset=0.0)
        z = self.matvec(self._v(views, lp + "in_proj_z.weight"), x_in).reshape(32, 128)
        if self.output_gate_type == "sigmoid":
            gdn_out *= sigmoid(z)
        elif self.output_gate_type != "none":
            gdn_out *= silu(z)
        return self.matvec(self._v(views, lp + "out_proj.weight"), gdn_out.reshape(4096))

    def _run_gdn_batch(self, l, x_in, views, pref):
        T = x_in.shape[0]
        lp = pref + "linear_attn."
        qkv_raw = np.ascontiguousarray(self.matmul(self._v(views, lp + "in_proj_qkv.weight"), x_in), dtype=np.float32)
        cw = np.ascontiguousarray(self._get_f32(views, lp + "conv1d.weight").reshape(8192, 4), dtype=np.float32)
        qkv = np.empty((T, 8192), dtype=np.float32)
        self.kern.causal_conv_silu_seq(ptr_f32(self.gdn_conv[l]), ptr_f32(cw), ptr_f32(qkv_raw), ptr_f32(qkv), T, 8192, 4)

        q = qkv[:, :2048].reshape(T, 16, 128)
        k = qkv[:, 2048:4096].reshape(T, 16, 128)
        v = np.ascontiguousarray(qkv[:, 4096:].reshape(T, 32, 128), dtype=np.float32)
        q = np.ascontiguousarray(q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + self.eps) * (1.0 / math.sqrt(128.0)), dtype=np.float32)
        k = np.ascontiguousarray(k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + self.eps), dtype=np.float32)

        a = self.matmul(self._v(views, lp + "in_proj_a.weight"), x_in)
        b = self.matmul(self._v(views, lp + "in_proj_b.weight"), x_in)
        A_log = self._get_f32(views, lp + "A_log")[None, :]
        dt_bias = self._get_f32(views, lp + "dt_bias")[None, :]
        x_dt = a + dt_bias
        softplus = np.where(x_dt > 20.0, x_dt, np.log1p(np.exp(np.clip(x_dt, -40.0, 20.0))))
        decay = np.ascontiguousarray(np.exp(-np.exp(A_log) * softplus), dtype=np.float32)
        beta = np.ascontiguousarray(sigmoid(b), dtype=np.float32)

        gdn_out = np.empty((T, 32, 128), dtype=np.float32)
        self.kern.gdn_step_seq(ptr_f32(self.gdn_S[l]), ptr_f32(q), ptr_f32(k), ptr_f32(v),
                               ptr_f32(decay), ptr_f32(beta), ptr_f32(gdn_out), T, 16, 32, 128, 128)

        nw = self._get_f32(views, lp + "norm.weight")
        gdn_out = rmsnorm(gdn_out, nw, self.eps, offset=0.0)
        z = self.matmul(self._v(views, lp + "in_proj_z.weight"), x_in).reshape(T, 32, 128)
        if self.output_gate_type == "sigmoid":
            gdn_out *= sigmoid(z)
        elif self.output_gate_type != "none":
            gdn_out *= silu(z)
        return self.matmul(self._v(views, lp + "out_proj.weight"), gdn_out.reshape(T, 4096))

    def _apply_rope(self, x, pos):
        ang = np.float32(pos) * self.tmp_inv_freq
        cos = np.cos(ang)[None, :]
        sin = np.sin(ang)[None, :]
        x0 = x[:, :32].copy()
        x1 = x[:, 32:64].copy()
        x[:, :32] = x0 * cos - x1 * sin
        x[:, 32:64] = x1 * cos + x0 * sin

    def _apply_mrope_batch(self, x, pos_3d):
        # pos_3d: shape (3, T) -> applies interleaved or chunked mRoPE on dims 0..64
        ang3 = pos_3d[:, :, None].astype(np.float32) * self.tmp_inv_freq[None, None, :]
        freqs = ang3[0].copy()
        ms = self.mrope_section
        if self.mrope_interleaved and len(ms) == 3:
            freqs[:, 1:ms[1] * 3:3] = ang3[1, :, 1:ms[1] * 3:3]
            freqs[:, 2:ms[2] * 3:3] = ang3[2, :, 2:ms[2] * 3:3]
        elif len(ms) == 3 and sum(ms) == freqs.shape[1]:
            c1 = ms[0]
            c2 = ms[0] + ms[1]
            freqs[:, c1:c2] = ang3[1, :, c1:c2]
            freqs[:, c2:] = ang3[2, :, c2:]
        cos = np.cos(freqs)[:, None, :]
        sin = np.sin(freqs)[:, None, :]
        x0 = x[:, :, :32].copy()
        x1 = x[:, :, 32:64].copy()
        x[:, :, :32] = x0 * cos - x1 * sin
        x[:, :, 32:64] = x1 * cos + x0 * sin

    def _ensure_kv_cap(self, l, need):
        cap = self.kv_k[l].shape[0]
        if need <= cap:
            return
        while cap < need:
            cap *= 2
        nk_arr = np.zeros((cap, 2, 256), dtype=np.float32)
        nv_arr = np.zeros((cap, 2, 256), dtype=np.float32)
        pos = self.kv_len[l]
        if pos > 0:
            nk_arr[:pos] = self.kv_k[l][:pos]
            nv_arr[:pos] = self.kv_v[l][:pos]
        self.kv_k[l], self.kv_v[l] = nk_arr, nv_arr

    def _run_full_attn(self, l, x_in, views, pref):
        ap = pref + "self_attn."
        qg = self.matvec(self._v(views, ap + "q_proj.weight"), x_in).reshape(16, 512)
        q = qg[:, :256].copy()
        gate = qg[:, 256:]
        k = self.matvec(self._v(views, ap + "k_proj.weight"), x_in).reshape(2, 256)
        v = self.matvec(self._v(views, ap + "v_proj.weight"), x_in).reshape(2, 256)

        qn = self._get_f32(views, ap + "q_norm.weight")
        kn = self._get_f32(views, ap + "k_norm.weight")
        q = rmsnorm(q, qn, self.eps, offset=1.0)
        k = rmsnorm(k, kn, self.eps, offset=1.0)

        self._apply_rope(q, self.next_rope_pos)
        self._apply_rope(k, self.next_rope_pos)

        pos = self.kv_len[l]
        self._ensure_kv_cap(l, pos + 1)
        self.kv_k[l][pos] = k
        self.kv_v[l][pos] = v
        self.kv_len[l] = pos + 1

        k_all = np.repeat(self.kv_k[l][:pos + 1], 8, axis=1)
        v_all = np.repeat(self.kv_v[l][:pos + 1], 8, axis=1)
        scores = np.einsum("hd,thd->ht", q, k_all) * (1.0 / 16.0)
        probs = softmax(scores, axis=-1)
        attn_out = np.einsum("ht,thd->hd", probs, v_all)
        attn_out *= sigmoid(gate)
        return self.matvec(self._v(views, ap + "o_proj.weight"), attn_out.reshape(4096))

    def _run_full_attn_batch(self, l, x_in, views, pref, pos_3d):
        T = x_in.shape[0]
        ap = pref + "self_attn."
        qg = self.matmul(self._v(views, ap + "q_proj.weight"), x_in).reshape(T, 16, 512)
        q = qg[:, :, :256].copy()
        gate = qg[:, :, 256:]
        k = self.matmul(self._v(views, ap + "k_proj.weight"), x_in).reshape(T, 2, 256)
        v = self.matmul(self._v(views, ap + "v_proj.weight"), x_in).reshape(T, 2, 256)

        qn = self._get_f32(views, ap + "q_norm.weight")
        kn = self._get_f32(views, ap + "k_norm.weight")
        q = rmsnorm(q, qn, self.eps, offset=1.0)
        k = rmsnorm(k, kn, self.eps, offset=1.0)

        self._apply_mrope_batch(q, pos_3d)
        self._apply_mrope_batch(k, pos_3d)

        pos0 = self.kv_len[l]
        S = pos0 + T
        self._ensure_kv_cap(l, S)
        self.kv_k[l][pos0:S] = k
        self.kv_v[l][pos0:S] = v
        self.kv_len[l] = S

        k_all = np.repeat(self.kv_k[l][:S], 8, axis=1)
        v_all = np.repeat(self.kv_v[l][:S], 8, axis=1)
        scores = np.einsum("thd,shd->hts", q, k_all) * (1.0 / 16.0)
        mask = (np.arange(S)[None, :] > (pos0 + np.arange(T))[:, None])
        scores[:, mask] = -1e9
        probs = softmax(scores, axis=-1)
        attn_out = np.einsum("hts,shd->thd", probs, v_all)
        attn_out *= sigmoid(gate)
        return self.matmul(self._v(views, ap + "o_proj.weight"), attn_out.reshape(T, 4096))

    @staticmethod
    def _i64(x):
        x &= 0xFFFFFFFFFFFFFFFF
        return x - 0x10000000000000000 if (x & 0x8000000000000000) else x

    def _ple_specs_for_hist(self, hist_pos, dst_ptr, scale_ptr=None):
        t0 = int(self.tok_hist[hist_pos]) if hist_pos >= 0 else 0
        t1 = int(self.tok_hist[hist_pos - 1]) if hist_pos >= 1 else 0
        t2 = int(self.tok_hist[hist_pos - 2]) if hist_pos >= 2 else 0
        offsets = self.ple_meta["offsets"]
        vsizes = self.ple_meta["vsizes"]
        mult = self.ple_meta["mult"]
        m0, m1, m2 = int(mult[0]), int(mult[1]), int(mult[2])
        p0 = self._i64(t0 * m0)
        p1 = self._i64(t1 * m1)
        p2 = self._i64(t2 * m2)
        h_bi = self._i64(p0 ^ p1)
        h_tri = self._i64(p0 ^ p1 ^ p2)
        shards = self.ple_meta["shards"]
        s_shards = self.ple_meta["scale_shards"]
        starts = self.ple_meta["shard_starts"]
        rbytes = self.ple_meta["row_bytes"]
        s_rbytes = self.ple_meta["scale_row_bytes"]
        tot_rows = self.ple_meta["tot_rows"]
        n_shards = len(shards)
        specs = []
        for head in range(len(offsets)):
            hv = h_bi if head < self.heads_per_ngram else h_tri
            # Python % on signed int64 matches torch.remainder(mixed, vocab_size) in [0, vocab_size - 1]
            g_row = (int(offsets[head]) + (hv % int(vsizes[head]))) % tot_rows
            si = 0
            while si + 1 < n_shards and g_row >= starts[si + 1]:
                si += 1
            local_r = g_row - starts[si]
            fd, off, _, _, _ = shards[si]
            specs.append((fd, off + local_r * rbytes, rbytes, dst_ptr + head * rbytes))
            if s_shards is not None and scale_ptr is not None:
                fds, offs, _, _, _ = s_shards[si]
                specs.append((fds, offs + local_r * s_rbytes, s_rbytes, scale_ptr + head * s_rbytes))
        return specs

    def _run_ple(self, l, h, views, pref, prof=None):
        if self.ple_meta is None:
            return
        pp = pref + "ple."
        n_heads = len(self.ple_meta["offsets"])
        emb_dim = self.ple_meta["emb_dim"]
        t_io0 = time.perf_counter()
        if self.ple_meta["is_q4"]:
            ng_emb = emb_dim // 32
            raw_E = np.empty((n_heads, ng_emb, 16), dtype=np.uint8)
            raw_S = np.empty((n_heads, ng_emb), dtype=np.uint16)
            specs = self._ple_specs_for_hist(len(self.tok_hist) - 1, raw_E.ctypes.data, raw_S.ctypes.data)
            self.store.batch_read_into(specs, dontneed=1)
            lo = (raw_E & 0x0F).astype(np.int8) - 8
            hi = (raw_E >> 4).astype(np.int8) - 8
            E = (np.concatenate([lo, hi], axis=2).astype(np.float32) * bf16_to_f32(raw_S)[:, :, None]).reshape(n_heads * emb_dim)
        elif self.ple_meta["is_q8"]:
            raw_E = np.empty((n_heads, emb_dim), dtype=np.int8)
            raw_S = np.empty(n_heads, dtype=np.float32)
            specs = self._ple_specs_for_hist(len(self.tok_hist) - 1, raw_E.ctypes.data, raw_S.ctypes.data)
            self.store.batch_read_into(specs, dontneed=1)
            E = (raw_E.astype(np.float32) * raw_S[:, None]).reshape(n_heads * emb_dim)
        else:
            raw_E = np.empty(n_heads * emb_dim, dtype=np.uint16)
            specs = self._ple_specs_for_hist(len(self.tok_hist) - 1, raw_E.ctypes.data)
            self.store.batch_read_into(specs, dontneed=1)
            E = bf16_to_f32(raw_E)
        if prof is not None:
            prof["io_ple"] += time.perf_counter() - t_io0
        tc0 = time.perf_counter()

        key_raw = self.matvec(self._v(views, pp + "key_proj.weight"), E)
        key = key_raw.reshape(self.hc, self.hid) if key_raw.size == self.hc * self.hid else np.broadcast_to(key_raw, (self.hc, self.hid))
        val_raw = self.matvec(self._v(views, pp + "value_proj.weight"), E)
        val = val_raw.reshape(self.hc, self.hid) if val_raw.size == self.hc * self.hid else np.broadcast_to(val_raw[None, :], (self.hc, self.hid))

        nk = rmsnorm(key, self._get_f32(views, pp + "norm_key.weight"), self.eps, offset=1.0)
        nq = rmsnorm(h, self._get_f32(views, pp + "norm_query.weight"), self.eps, offset=1.0)
        d = np.sum(nk * nq, axis=1) / math.sqrt(self.hid)
        gate = sigmoid(np.sign(d) * np.sqrt(np.maximum(np.abs(d), 1e-6)))
        gv = (gate[:, None] * val).reshape(self.hc * self.hid)
        nv = np.ascontiguousarray(rmsnorm(gv.reshape(self.hc, self.hid), self._get_f32(views, pp + "norm_conv.weight"), self.eps, offset=1.0).reshape(self.hc * self.hid), dtype=np.float32)
        cw = np.ascontiguousarray(self._get_f32(views, pp + "conv1d.weight").reshape(self.hc * self.hid, self.ple_ksize), dtype=np.float32)
        cout = np.empty(self.hc * self.hid, dtype=np.float32)
        pbuf = self.ple_conv.setdefault(l, np.zeros((self.hc * self.hid, self.ple_conv_len), dtype=np.float32))
        self.kern.dilated_causal_conv_silu(
            ptr_f32(pbuf), ptr_f32(cw), ptr_f32(nv), ptr_f32(cout),
            self.hc * self.hid, self.ple_ksize, self.ngram_size, self.ple_conv_len
        )
        # Qwen4Exp PLE residual combines gated_value + silu(conv1d(norm_conv(gated_value)))
        h += (gv + cout).reshape(self.hc, self.hid)
        if prof is not None:
            prof["cpu_ple"] += time.perf_counter() - tc0

    def _run_ple_batch(self, l, h, views, pref, hist_start):
        if self.ple_meta is None:
            return
        T = h.shape[0]
        pp = pref + "ple."
        n_heads = len(self.ple_meta["offsets"])
        emb_dim = self.ple_meta["emb_dim"]
        row_bytes = n_heads * self.ple_meta["row_bytes"]
        if self.ple_meta["is_q4"]:
            ng_emb = emb_dim // 32
            raw_E = np.empty((T, n_heads, ng_emb, 16), dtype=np.uint8)
            raw_S = np.empty((T, n_heads, ng_emb), dtype=np.uint16)
            specs = []
            base_ptr = raw_E.ctypes.data
            s_base = raw_S.ctypes.data
            s_row_bytes = n_heads * self.ple_meta["scale_row_bytes"]
            for t in range(T):
                specs.extend(self._ple_specs_for_hist(hist_start + t, base_ptr + t * row_bytes, s_base + t * s_row_bytes))
            self.store.batch_read_into(specs, dontneed=1)
            lo = (raw_E & 0x0F).astype(np.int8) - 8
            hi = (raw_E >> 4).astype(np.int8) - 8
            E = (np.concatenate([lo, hi], axis=3).astype(np.float32) * bf16_to_f32(raw_S)[:, :, :, None]).reshape(T, n_heads * emb_dim)
        elif self.ple_meta["is_q8"]:
            raw_E = np.empty((T, n_heads, emb_dim), dtype=np.int8)
            raw_S = np.empty((T, n_heads), dtype=np.float32)
            specs = []
            base_ptr = raw_E.ctypes.data
            s_base = raw_S.ctypes.data
            s_row_bytes = n_heads * 4
            for t in range(T):
                specs.extend(self._ple_specs_for_hist(hist_start + t, base_ptr + t * row_bytes, s_base + t * s_row_bytes))
            self.store.batch_read_into(specs, dontneed=1)
            E = (raw_E.astype(np.float32) * raw_S[:, :, None]).reshape(T, n_heads * emb_dim)
        else:
            raw_E = np.empty((T, n_heads * emb_dim), dtype=np.uint16)
            specs = []
            base_ptr = raw_E.ctypes.data
            for t in range(T):
                specs.extend(self._ple_specs_for_hist(hist_start + t, base_ptr + t * row_bytes))
            self.store.batch_read_into(specs, dontneed=1)
            E = bf16_to_f32(raw_E)

        key_raw = self.matmul(self._v(views, pp + "key_proj.weight"), E)
        key = key_raw.reshape(T, self.hc, self.hid) if key_raw.shape[1] == self.hc * self.hid else np.broadcast_to(key_raw[:, None, :], (T, self.hc, self.hid))
        val_raw = self.matmul(self._v(views, pp + "value_proj.weight"), E)
        val = val_raw.reshape(T, self.hc, self.hid) if val_raw.shape[1] == self.hc * self.hid else np.broadcast_to(val_raw[:, None, :], (T, self.hc, self.hid))

        nw_k = self._get_f32(views, pp + "norm_key.weight")
        nw_q = self._get_f32(views, pp + "norm_query.weight")
        nk = rmsnorm(key, nw_k, self.eps, offset=1.0)
        nq = rmsnorm(h, nw_q, self.eps, offset=1.0)
        d = np.sum(nk * nq, axis=2) / math.sqrt(self.hid)
        gate = sigmoid(np.sign(d) * np.sqrt(np.maximum(np.abs(d), 1e-6)))
        gv = (gate[:, :, None] * val)
        nw_c = self._get_f32(views, pp + "norm_conv.weight")
        nv = np.ascontiguousarray(rmsnorm(gv, nw_c, self.eps, offset=1.0).reshape(T, self.hc * self.hid), dtype=np.float32)
        cw = np.ascontiguousarray(self._get_f32(views, pp + "conv1d.weight").reshape(self.hc * self.hid, self.ple_ksize), dtype=np.float32)
        cout = np.empty(self.hc * self.hid, dtype=np.float32)
        pbuf = self.ple_conv.setdefault(l, np.zeros((self.hc * self.hid, self.ple_conv_len), dtype=np.float32))
        for t in range(T):
            self.kern.dilated_causal_conv_silu(
                ptr_f32(pbuf), ptr_f32(cw), ptr_f32(nv[t]), ptr_f32(cout),
                self.hc * self.hid, self.ple_ksize, self.ngram_size, self.ple_conv_len
            )
            h[t] += gv[t] + cout.reshape(self.hc, self.hid)

    def _run_moe(self, l, x_in, views, pref, prof=None):
        tc0 = time.perf_counter()
        mp = pref + "mlp."
        logits = self.matvec(self._v(views, mp + "gate.weight"), x_in)
        probs = softmax(logits)
        top_idx = np.argpartition(probs, -self.k_exp)[-self.k_exp:]
        top_idx = np.sort(top_idx)
        w_sel = probs[top_idx]
        if self.norm_topk_prob:
            w_sel = w_sel / np.sum(w_sel)
        w8 = (w_sel * self.routed_scaling).astype(np.float32)

        sb = self.slots[l % 4]
        if l in self.pinned:
            sb.layer_id = -1
            tail_off = 0
        else:
            tail_off = self.layer_fixed[l][1]
        if prof is not None:
            prof["cpu_moe"] += time.perf_counter() - tc0
        if self.exp_is_q4:
            ng_h = self.hid // 32
            ng_i = self.inter // 32
            gu_nbytes = 2 * self.inter * (ng_h * 16)
            dn_nbytes = self.hid * (ng_i * 16)
            gu_s_nbytes = 2 * self.inter * ng_h * 2
            dn_s_nbytes = self.hid * ng_i * 2
            gu_q_name = self._res_base(mp + "experts.gate_up_proj")
            dn_q_name = self._res_base(mp + "experts.down_proj")
            fd_gu, off_gu, _, _, _ = self.store.tensors[gu_q_name]
            fd_dn, off_dn, _, _, _ = self.store.tensors[dn_q_name]
            fd_gus, off_gus, _, _, _ = self.store.tensors[gu_q_name[:-3] + ".scale"]
            fd_dns, off_dns, _, _, _ = self.store.tensors[dn_q_name[:-3] + ".scale"]

            p0 = tail_off
            gu_buf = sb.buf[p0:p0 + self.exp_gu_bytes].view(np.uint8)
            p1 = (p0 + self.exp_gu_bytes + 63) & ~63
            dn_buf = sb.buf[p1:p1 + self.exp_dn_bytes].view(np.uint8)
            p2 = (p1 + self.exp_dn_bytes + 63) & ~63
            gus_buf = sb.buf[p2:p2 + self.k_exp * gu_s_nbytes].view(np.uint16)
            p3 = (p2 + self.k_exp * gu_s_nbytes + 63) & ~63
            dns_buf = sb.buf[p3:p3 + self.k_exp * dn_s_nbytes].view(np.uint16)

            if self.reservoir.active:
                hits, misses, prot = self.reservoir.touch_and_split(l, top_idx, w8)
                specs = []
                miss_gu_p, miss_gus_p, miss_dn_p, miss_dns_p, miss_w = [], [], [], [], []
                sc_i = 0
                for e, wv in misses:
                    sl = self.reservoir.claim_slot_for_miss(l, e, prot)
                    if sl is not None:
                        p_gu = sl[0].ctypes.data
                        p_gus = sl[1].ctypes.data
                        p_dn = sl[2].ctypes.data
                        p_dns = sl[3].ctypes.data
                    else:
                        p_gu = gu_buf.ctypes.data + sc_i * gu_nbytes
                        p_dn = dn_buf.ctypes.data + sc_i * dn_nbytes
                        p_gus = gus_buf.ctypes.data + sc_i * gu_s_nbytes
                        p_dns = dns_buf.ctypes.data + sc_i * dn_s_nbytes
                        sc_i += 1
                    specs.append((fd_gu, off_gu + e * gu_nbytes, gu_nbytes, p_gu))
                    specs.append((fd_dn, off_dn + e * dn_nbytes, dn_nbytes, p_dn))
                    specs.append((fd_gus, off_gus + e * gu_s_nbytes, gu_s_nbytes, p_gus))
                    specs.append((fd_dns, off_dns + e * dn_s_nbytes, dn_s_nbytes, p_dns))
                    miss_gu_p.append(p_gu); miss_gus_p.append(p_gus)
                    miss_dn_p.append(p_dn); miss_dns_p.append(p_dns)
                    miss_w.append(wv)

                use_sd = 1 if self.use_sdot else 0
                if specs and self.exp_overlap:
                    io_err = [None]
                    def _io_bg():
                        try:
                            self.store.batch_read_into(specs, dontneed=self.io_dontneed)
                        except Exception as ex:
                            io_err[0] = ex
                    th = threading.Thread(target=_io_bg, daemon=True)
                    th.start()
                    tc_cpu0 = time.perf_counter()
                    sp = mp + "shared_expert."
                    sg = self.matvec(self._v(views, sp + "gate_proj.weight"), x_in)
                    su = self.matvec(self._v(views, sp + "up_proj.weight"), x_in)
                    sh_out = self.matvec(self._v(views, sp + "down_proj.weight"), silu(sg) * su)
                    sh_scale = sigmoid(float(self.matvec(self._v(views, mp + "shared_expert_gate.weight"), x_in)[0]))
                    has_hits = len(hits) > 0
                    if has_hits:
                        nh = len(hits)
                        h_gu = (ctypes.c_void_p * nh)(*[h_it[0][0].ctypes.data for h_it in hits])
                        h_gus = (ctypes.c_void_p * nh)(*[h_it[0][1].ctypes.data for h_it in hits])
                        h_dn = (ctypes.c_void_p * nh)(*[h_it[0][2].ctypes.data for h_it in hits])
                        h_dns = (ctypes.c_void_p * nh)(*[h_it[0][3].ctypes.data for h_it in hits])
                        hw = np.array([h_it[1] for h_it in hits], dtype=np.float32)
                        self.kern.q4_moe_experts_ptrs(
                            h_gu, h_gus, h_dn, h_dns, ptr_f32(x_in), ptr_f32(hw),
                            ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                            nh, self.hid, self.inter, self.cpu_threads, use_sd, 0
                        )
                    tc_cpu1 = time.perf_counter()
                    tw0 = time.perf_counter()
                    th.join()
                    tw1 = time.perf_counter()
                    if io_err[0] is not None:
                        raise io_err[0]
                    if prof is not None:
                        prof["io_exp"] += tw1 - tw0
                        prof["cpu_moe"] += tc_cpu1 - tc_cpu0
                    tc_m0 = time.perf_counter()
                    nm = len(miss_w)
                    m_gu = (ctypes.c_void_p * nm)(*miss_gu_p)
                    m_gus = (ctypes.c_void_p * nm)(*miss_gus_p)
                    m_dn = (ctypes.c_void_p * nm)(*miss_dn_p)
                    m_dns = (ctypes.c_void_p * nm)(*miss_dns_p)
                    mw = np.array(miss_w, dtype=np.float32)
                    self.kern.q4_moe_experts_ptrs(
                        m_gu, m_gus, m_dn, m_dns, ptr_f32(x_in), ptr_f32(mw),
                        ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                        nm, self.hid, self.inter, self.cpu_threads, use_sd, 1 if has_hits else 0
                    )
                    out = self.tmp_moe_out + sh_scale * sh_out
                    if prof is not None:
                        prof["cpu_moe"] += time.perf_counter() - tc_m0
                    return out
                else:
                    if specs:
                        t_io0 = time.perf_counter()
                        self.store.batch_read_into(specs, dontneed=self.io_dontneed)
                        if prof is not None:
                            prof["io_exp"] += time.perf_counter() - t_io0
                    tc_m0 = time.perf_counter()
                    all_gu_p = [h_it[0][0].ctypes.data for h_it in hits] + miss_gu_p
                    all_gus_p = [h_it[0][1].ctypes.data for h_it in hits] + miss_gus_p
                    all_dn_p = [h_it[0][2].ctypes.data for h_it in hits] + miss_dn_p
                    all_dns_p = [h_it[0][3].ctypes.data for h_it in hits] + miss_dns_p
                    all_w = np.array([h_it[1] for h_it in hits] + miss_w, dtype=np.float32)
                    ntot = len(all_w)
                    a_gu = (ctypes.c_void_p * ntot)(*all_gu_p)
                    a_gus = (ctypes.c_void_p * ntot)(*all_gus_p)
                    a_dn = (ctypes.c_void_p * ntot)(*all_dn_p)
                    a_dns = (ctypes.c_void_p * ntot)(*all_dns_p)
                    self.kern.q4_moe_experts_ptrs(
                        a_gu, a_gus, a_dn, a_dns, ptr_f32(x_in), ptr_f32(all_w),
                        ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                        ntot, self.hid, self.inter, self.cpu_threads, use_sd, 0
                    )
                    sp = mp + "shared_expert."
                    sg = self.matvec(self._v(views, sp + "gate_proj.weight"), x_in)
                    su = self.matvec(self._v(views, sp + "up_proj.weight"), x_in)
                    sh_out = self.matvec(self._v(views, sp + "down_proj.weight"), silu(sg) * su)
                    sh_scale = sigmoid(float(self.matvec(self._v(views, mp + "shared_expert_gate.weight"), x_in)[0]))
                    out = self.tmp_moe_out + sh_scale * sh_out
                    if prof is not None:
                        prof["cpu_moe"] += time.perf_counter() - tc_m0
                    return out

            specs = []
            for k, ei in enumerate(top_idx):
                e = int(ei)
                specs.append((fd_gu, off_gu + e * gu_nbytes, gu_nbytes, gu_buf.ctypes.data + k * gu_nbytes))
                specs.append((fd_dn, off_dn + e * dn_nbytes, dn_nbytes, dn_buf.ctypes.data + k * dn_nbytes))
                specs.append((fd_gus, off_gus + e * gu_s_nbytes, gu_s_nbytes, gus_buf.ctypes.data + k * gu_s_nbytes))
                specs.append((fd_dns, off_dns + e * dn_s_nbytes, dn_s_nbytes, dns_buf.ctypes.data + k * dn_s_nbytes))

            if self.exp_overlap:
                io_err = [None]
                def _io_bg():
                    try:
                        self.store.batch_read_into(specs, dontneed=self.io_dontneed)
                    except Exception as ex:
                        io_err[0] = ex
                th = threading.Thread(target=_io_bg, daemon=True)
                th.start()
                tc_sh0 = time.perf_counter()
                sp = mp + "shared_expert."
                sg = self.matvec(self._v(views, sp + "gate_proj.weight"), x_in)
                su = self.matvec(self._v(views, sp + "up_proj.weight"), x_in)
                sh_out = self.matvec(self._v(views, sp + "down_proj.weight"), silu(sg) * su)
                sh_scale = sigmoid(float(self.matvec(self._v(views, mp + "shared_expert_gate.weight"), x_in)[0]))
                tc_sh1 = time.perf_counter()
                tw0 = time.perf_counter()
                th.join()
                tw1 = time.perf_counter()
                if io_err[0] is not None:
                    raise io_err[0]
                if prof is not None:
                    prof["io_exp"] += tw1 - tw0
                    prof["cpu_moe"] += tc_sh1 - tc_sh0
                tc_m0 = time.perf_counter()
                self.kern.q4_moe_experts(
                    ptr_u8(gu_buf), ptr_u16(gus_buf), ptr_u8(dn_buf), ptr_u16(dns_buf),
                    ptr_f32(x_in), ptr_f32(w8), ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                    self.k_exp, self.hid, self.inter, self.cpu_threads, 1 if self.use_sdot else 0
                )
                out = self.tmp_moe_out + sh_scale * sh_out
                if prof is not None:
                    prof["cpu_moe"] += time.perf_counter() - tc_m0
                return out

            t_io0 = time.perf_counter()
            self.store.batch_read_into(specs, dontneed=self.io_dontneed)
            t_io1 = time.perf_counter()
            if prof is not None:
                prof["io_exp"] += t_io1 - t_io0
            self.kern.q4_moe_experts(
                ptr_u8(gu_buf), ptr_u16(gus_buf), ptr_u8(dn_buf), ptr_u16(dns_buf),
                ptr_f32(x_in), ptr_f32(w8), ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                self.k_exp, self.hid, self.inter, self.cpu_threads, 1 if self.use_sdot else 0
            )
            tc1 = time.perf_counter()
        elif self.exp_is_q8:
            gu_nbytes = 2 * self.inter * self.hid
            dn_nbytes = self.hid * self.inter
            gu_s_nbytes = 2 * self.inter * 4
            dn_s_nbytes = self.hid * 4
            gu_q_name = self._res_base(mp + "experts.gate_up_proj")
            dn_q_name = self._res_base(mp + "experts.down_proj")
            fd_gu, off_gu, _, _, _ = self.store.tensors[gu_q_name]
            fd_dn, off_dn, _, _, _ = self.store.tensors[dn_q_name]
            fd_gus, off_gus, _, _, _ = self.store.tensors[gu_q_name[:-3] + ".scale"]
            fd_dns, off_dns, _, _, _ = self.store.tensors[dn_q_name[:-3] + ".scale"]

            p0 = tail_off
            gu_buf = sb.buf[p0:p0 + self.exp_gu_bytes].view(np.int8)
            p1 = (p0 + self.exp_gu_bytes + 63) & ~63
            dn_buf = sb.buf[p1:p1 + self.exp_dn_bytes].view(np.int8)
            p2 = (p1 + self.exp_dn_bytes + 63) & ~63
            gus_buf = sb.buf[p2:p2 + self.k_exp * gu_s_nbytes].view(np.float32)
            p3 = (p2 + self.k_exp * gu_s_nbytes + 63) & ~63
            dns_buf = sb.buf[p3:p3 + self.k_exp * dn_s_nbytes].view(np.float32)

            cached_sc = self.exp_scales.get(l)
            specs = []
            for k, ei in enumerate(top_idx):
                e = int(ei)
                specs.append((fd_gu, off_gu + e * gu_nbytes, gu_nbytes, gu_buf.ctypes.data + k * gu_nbytes))
                specs.append((fd_dn, off_dn + e * dn_nbytes, dn_nbytes, dn_buf.ctypes.data + k * dn_nbytes))
                if cached_sc is None:
                    specs.append((fd_gus, off_gus + e * gu_s_nbytes, gu_s_nbytes, gus_buf.ctypes.data + k * gu_s_nbytes))
                    specs.append((fd_dns, off_dns + e * dn_s_nbytes, dn_s_nbytes, dns_buf.ctypes.data + k * dn_s_nbytes))
            if cached_sc is not None:
                c_gus, c_dns = cached_sc
                gus_m = gus_buf.reshape(self.k_exp, 2 * self.inter)
                dns_m = dns_buf.reshape(self.k_exp, self.hid)
                np.take(c_gus, top_idx, axis=0, out=gus_m)
                np.take(c_dns, top_idx, axis=0, out=dns_m)

            if self.exp_overlap:
                io_err = [None]
                io_dt = [0.0]
                def _io_bg():
                    ti0 = time.perf_counter()
                    try:
                        self.store.batch_read_into(specs, dontneed=self.io_dontneed)
                    except Exception as ex:
                        io_err[0] = ex
                    io_dt[0] = time.perf_counter() - ti0
                th = threading.Thread(target=_io_bg, daemon=True)
                th.start()
                tc_sh0 = time.perf_counter()
                sp = mp + "shared_expert."
                sg = self.matvec(self._v(views, sp + "gate_proj.weight"), x_in)
                su = self.matvec(self._v(views, sp + "up_proj.weight"), x_in)
                sh_out = self.matvec(self._v(views, sp + "down_proj.weight"), silu(sg) * su)
                sh_scale = sigmoid(float(self.matvec(self._v(views, mp + "shared_expert_gate.weight"), x_in)[0]))
                tc_sh1 = time.perf_counter()
                tw0 = time.perf_counter()
                th.join()
                tw1 = time.perf_counter()
                if io_err[0] is not None:
                    raise io_err[0]
                if prof is not None:
                    prof["io_exp"] += tw1 - tw0
                    prof["cpu_moe"] += tc_sh1 - tc_sh0
                tc_m0 = time.perf_counter()
                self.kern.i8_moe_experts(
                    ptr_i8(gu_buf), ptr_f32(gus_buf), ptr_i8(dn_buf), ptr_f32(dns_buf),
                    ptr_f32(x_in), ptr_f32(w8), ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                    self.k_exp, self.hid, self.inter, self.cpu_threads, 1 if self.use_sdot else 0
                )
                out = self.tmp_moe_out + sh_scale * sh_out
                if prof is not None:
                    prof["cpu_moe"] += time.perf_counter() - tc_m0
                return out

            t_io0 = time.perf_counter()
            self.store.batch_read_into(specs, dontneed=self.io_dontneed)
            t_io1 = time.perf_counter()
            if prof is not None:
                prof["io_exp"] += t_io1 - t_io0
            self.kern.i8_moe_experts(
                ptr_i8(gu_buf), ptr_f32(gus_buf), ptr_i8(dn_buf), ptr_f32(dns_buf),
                ptr_f32(x_in), ptr_f32(w8), ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                self.k_exp, self.hid, self.inter, self.cpu_threads, 1 if self.use_sdot else 0
            )
            tc1 = time.perf_counter()
        else:
            gu_nbytes = 2 * self.inter * self.hid * 2
            dn_nbytes = self.hid * self.inter * 2
            fd_gu, off_gu, _, _, _ = self.store.tensors[self._res(mp + "experts.gate_up_proj")]
            fd_dn, off_dn, _, _, _ = self.store.tensors[self._res(mp + "experts.down_proj")]

            gu_buf = sb.buf[tail_off:tail_off + self.exp_gu_bytes].view(np.uint16)
            dn_buf = sb.buf[tail_off + self.exp_gu_bytes:tail_off + self.exp_gu_bytes + self.exp_dn_bytes].view(np.uint16)
            gu_ptr = gu_buf.ctypes.data
            dn_ptr = dn_buf.ctypes.data
            specs = []
            for k, ei in enumerate(top_idx):
                e = int(ei)
                specs.append((fd_gu, off_gu + e * gu_nbytes, gu_nbytes, gu_ptr + k * gu_nbytes))
                specs.append((fd_dn, off_dn + e * dn_nbytes, dn_nbytes, dn_ptr + k * dn_nbytes))
            t_io0 = time.perf_counter()
            self.store.batch_read_into(specs, dontneed=1)
            t_io1 = time.perf_counter()
            if prof is not None:
                prof["io_exp"] += t_io1 - t_io0

            self.kern.bf16_moe_experts(
                ptr_u16(gu_buf), ptr_u16(dn_buf), ptr_f32(x_in), ptr_f32(w8),
                ptr_f32(self.tmp_moe_out), ptr_f32(self.tmp_moe_scr),
                self.k_exp, self.hid, self.inter, self.cpu_threads, self.gu_t, self.dn_t
            )
            tc1 = time.perf_counter()

        sp = mp + "shared_expert."
        sg = self.matvec(self._v(views, sp + "gate_proj.weight"), x_in)
        su = self.matvec(self._v(views, sp + "up_proj.weight"), x_in)
        sh_out = self.matvec(self._v(views, sp + "down_proj.weight"), silu(sg) * su)
        sh_scale = sigmoid(float(self.matvec(self._v(views, mp + "shared_expert_gate.weight"), x_in)[0]))
        out = self.tmp_moe_out + sh_scale * sh_out
        if prof is not None:
            prof["cpu_moe"] += time.perf_counter() - tc1
        return out

    def _run_moe_batch(self, l, x_in, views, pref):
        T = x_in.shape[0]
        mp = pref + "mlp."
        logits = self.matmul(self._v(views, mp + "gate.weight"), x_in)
        probs = softmax(logits, axis=-1)
        top_idx = np.argpartition(probs, -self.k_exp, axis=-1)[:, -self.k_exp:]
        rows_ar = np.arange(T)[:, None]
        w_sel = probs[rows_ar, top_idx]
        if self.norm_topk_prob:
            w_sel = w_sel / np.sum(w_sel, axis=-1, keepdims=True)
        w8 = (w_sel * self.routed_scaling).astype(np.float32)

        by_exp = {}
        for t in range(T):
            for k in range(self.k_exp):
                e = int(top_idx[t, k])
                by_exp.setdefault(e, []).append((t, float(w8[t, k])))
        uniq_exp = sorted(by_exp.keys())

        sb = self.slots[l % 4]
        if l in self.pinned:
            sb.layer_id = -1
            tail_off = 0
        else:
            tail_off = self.layer_fixed[l][1]

        moe_out = np.zeros((T, self.hid), dtype=np.float32)
        scr_need = min(self.cpu_threads, 9) * (T * self.hid + T * self.inter + self.hid + 2 * self.inter)
        scr = np.empty(scr_need, dtype=np.float32)
        X_c = np.ascontiguousarray(x_in, dtype=np.float32)

        if self.exp_is_q4:
            ng_h = self.hid // 32
            ng_i = self.inter // 32
            gu_nbytes = 2 * self.inter * (ng_h * 16)
            dn_nbytes = self.hid * (ng_i * 16)
            gu_s_nbytes = 2 * self.inter * ng_h * 2
            dn_s_nbytes = self.hid * ng_i * 2
            exp_bytes = gu_nbytes + dn_nbytes + gu_s_nbytes + dn_s_nbytes + 256
            max_chunk = max(1, (sb.cap - tail_off - 256) // exp_bytes)
            gu_q_name = self._res_base(mp + "experts.gate_up_proj")
            dn_q_name = self._res_base(mp + "experts.down_proj")
            fd_gu, off_gu, _, _, _ = self.store.tensors[gu_q_name]
            fd_dn, off_dn, _, _, _ = self.store.tensors[dn_q_name]
            fd_gus, off_gus, _, _, _ = self.store.tensors[gu_q_name[:-3] + ".scale"]
            fd_dns, off_dns, _, _, _ = self.store.tensors[dn_q_name[:-3] + ".scale"]

            for c0 in range(0, len(uniq_exp), max_chunk):
                chunk = uniq_exp[c0:c0 + max_chunk]
                nc = len(chunk)
                gu_tot = nc * gu_nbytes
                dn_tot = nc * dn_nbytes
                p0 = tail_off
                gu_buf = sb.buf[p0:p0 + gu_tot].view(np.uint8)
                p1 = (p0 + gu_tot + 63) & ~63
                dn_buf = sb.buf[p1:p1 + dn_tot].view(np.uint8)
                p2 = (p1 + dn_tot + 63) & ~63
                gus_buf = sb.buf[p2:p2 + nc * gu_s_nbytes].view(np.uint16)
                p3 = (p2 + nc * gu_s_nbytes + 63) & ~63
                dns_buf = sb.buf[p3:p3 + nc * dn_s_nbytes].view(np.uint16)
                specs = []
                exp_off_list = [0]
                tok_idx_list = []
                tok_w_list = []
                if self.reservoir.active:
                    self.reservoir.touch_batch(l, chunk)
                for k, e in enumerate(chunk):
                    sl = self.reservoir.get_slot(l, e) if self.reservoir.active else None
                    if sl is not None:
                        gu_buf[k * gu_nbytes:(k + 1) * gu_nbytes] = sl[0]
                        dn_buf[k * dn_nbytes:(k + 1) * dn_nbytes] = sl[2]
                        gus_buf[k * (gu_s_nbytes // 2):(k + 1) * (gu_s_nbytes // 2)] = sl[1]
                        dns_buf[k * (dn_s_nbytes // 2):(k + 1) * (dn_s_nbytes // 2)] = sl[3]
                    else:
                        specs.append((fd_gu, off_gu + e * gu_nbytes, gu_nbytes, gu_buf.ctypes.data + k * gu_nbytes))
                        specs.append((fd_dn, off_dn + e * dn_nbytes, dn_nbytes, dn_buf.ctypes.data + k * dn_nbytes))
                        specs.append((fd_gus, off_gus + e * gu_s_nbytes, gu_s_nbytes, gus_buf.ctypes.data + k * gu_s_nbytes))
                        specs.append((fd_dns, off_dns + e * dn_s_nbytes, dn_s_nbytes, dns_buf.ctypes.data + k * dn_s_nbytes))
                    for ti, wv in by_exp[e]:
                        tok_idx_list.append(ti)
                        tok_w_list.append(wv)
                    exp_off_list.append(len(tok_idx_list))
                if specs:
                    self.store.batch_read_into(specs, dontneed=1)
                arr_off = np.array(exp_off_list, dtype=np.int32)
                arr_tok = np.array(tok_idx_list, dtype=np.int32)
                arr_w = np.array(tok_w_list, dtype=np.float32)
                self.kern.q4_moe_batch(
                    ptr_u8(gu_buf), ptr_u16(gus_buf), ptr_u8(dn_buf), ptr_u16(dns_buf),
                    ptr_f32(X_c), ptr_i32(arr_off), ptr_i32(arr_tok), ptr_f32(arr_w),
                    ptr_f32(moe_out), ptr_f32(scr),
                    nc, T, self.hid, self.inter, self.cpu_threads, 1 if self.use_sdot else 0
                )
        elif self.exp_is_q8:
            gu_nbytes = 2 * self.inter * self.hid
            dn_nbytes = self.hid * self.inter
            gu_s_nbytes = 2 * self.inter * 4
            dn_s_nbytes = self.hid * 4
            exp_bytes = gu_nbytes + dn_nbytes + gu_s_nbytes + dn_s_nbytes + 128
            max_chunk = max(1, (sb.cap - tail_off - 256) // exp_bytes)
            gu_q_name = self._res_base(mp + "experts.gate_up_proj")
            dn_q_name = self._res_base(mp + "experts.down_proj")
            fd_gu, off_gu, _, _, _ = self.store.tensors[gu_q_name]
            fd_dn, off_dn, _, _, _ = self.store.tensors[dn_q_name]
            fd_gus, off_gus, _, _, _ = self.store.tensors[gu_q_name[:-3] + ".scale"]
            fd_dns, off_dns, _, _, _ = self.store.tensors[dn_q_name[:-3] + ".scale"]

            for c0 in range(0, len(uniq_exp), max_chunk):
                chunk = uniq_exp[c0:c0 + max_chunk]
                nc = len(chunk)
                gu_tot = nc * gu_nbytes
                dn_tot = nc * dn_nbytes
                p0 = tail_off
                gu_buf = sb.buf[p0:p0 + gu_tot].view(np.int8)
                p1 = (p0 + gu_tot + 63) & ~63
                dn_buf = sb.buf[p1:p1 + dn_tot].view(np.int8)
                p2 = (p1 + dn_tot + 63) & ~63
                gus_buf = sb.buf[p2:p2 + nc * gu_s_nbytes].view(np.float32)
                p3 = (p2 + nc * gu_s_nbytes + 63) & ~63
                dns_buf = sb.buf[p3:p3 + nc * dn_s_nbytes].view(np.float32)
                cached_sc = self.exp_scales.get(l)
                specs = []
                exp_off_list = [0]
                tok_idx_list = []
                tok_w_list = []
                for k, e in enumerate(chunk):
                    specs.append((fd_gu, off_gu + e * gu_nbytes, gu_nbytes, gu_buf.ctypes.data + k * gu_nbytes))
                    specs.append((fd_dn, off_dn + e * dn_nbytes, dn_nbytes, dn_buf.ctypes.data + k * dn_nbytes))
                    if cached_sc is None:
                        specs.append((fd_gus, off_gus + e * gu_s_nbytes, gu_s_nbytes, gus_buf.ctypes.data + k * gu_s_nbytes))
                        specs.append((fd_dns, off_dns + e * dn_s_nbytes, dn_s_nbytes, dns_buf.ctypes.data + k * dn_s_nbytes))
                    for ti, wv in by_exp[e]:
                        tok_idx_list.append(ti)
                        tok_w_list.append(wv)
                    exp_off_list.append(len(tok_idx_list))
                if cached_sc is not None:
                    c_gus, c_dns = cached_sc
                    ch_arr = np.array(chunk, dtype=np.int32)
                    np.take(c_gus, ch_arr, axis=0, out=gus_buf.reshape(nc, 2 * self.inter))
                    np.take(c_dns, ch_arr, axis=0, out=dns_buf.reshape(nc, self.hid))
                self.store.batch_read_into(specs, dontneed=1)
                arr_off = np.array(exp_off_list, dtype=np.int32)
                arr_tok = np.array(tok_idx_list, dtype=np.int32)
                arr_w = np.array(tok_w_list, dtype=np.float32)
                self.kern.i8_moe_batch(
                    ptr_i8(gu_buf), ptr_f32(gus_buf), ptr_i8(dn_buf), ptr_f32(dns_buf),
                    ptr_f32(X_c), ptr_i32(arr_off), ptr_i32(arr_tok), ptr_f32(arr_w),
                    ptr_f32(moe_out), ptr_f32(scr),
                    nc, T, self.hid, self.inter, self.cpu_threads, 1 if self.use_sdot else 0
                )
        else:
            gu_nbytes = 2 * self.inter * self.hid * 2
            dn_nbytes = self.hid * self.inter * 2
            exp_bytes = gu_nbytes + dn_nbytes
            max_chunk = max(1, (sb.cap - tail_off) // exp_bytes)
            fd_gu, off_gu, _, _, _ = self.store.tensors[self._res(mp + "experts.gate_up_proj")]
            fd_dn, off_dn, _, _, _ = self.store.tensors[self._res(mp + "experts.down_proj")]

            for c0 in range(0, len(uniq_exp), max_chunk):
                chunk = uniq_exp[c0:c0 + max_chunk]
                nc = len(chunk)
                gu_tot = nc * gu_nbytes
                dn_tot = nc * dn_nbytes
                gu_buf = sb.buf[tail_off:tail_off + gu_tot].view(np.uint16)
                dn_buf = sb.buf[tail_off + gu_tot:tail_off + gu_tot + dn_tot].view(np.uint16)
                specs = []
                exp_off_list = [0]
                tok_idx_list = []
                tok_w_list = []
                for k, e in enumerate(chunk):
                    specs.append((fd_gu, off_gu + e * gu_nbytes, gu_nbytes, gu_buf.ctypes.data + k * gu_nbytes))
                    specs.append((fd_dn, off_dn + e * dn_nbytes, dn_nbytes, dn_buf.ctypes.data + k * dn_nbytes))
                    pairs = by_exp[e]
                    for ti, wv in pairs:
                        tok_idx_list.append(ti)
                        tok_w_list.append(wv)
                    exp_off_list.append(len(tok_idx_list))
                self.store.batch_read_into(specs, dontneed=1)

                arr_off = np.array(exp_off_list, dtype=np.int32)
                arr_tok = np.array(tok_idx_list, dtype=np.int32)
                arr_w = np.array(tok_w_list, dtype=np.float32)
                self.kern.bf16_moe_batch(
                    ptr_u16(gu_buf), ptr_u16(dn_buf), ptr_f32(X_c),
                    ptr_i32(arr_off), ptr_i32(arr_tok), ptr_f32(arr_w),
                    ptr_f32(moe_out), ptr_f32(scr),
                    nc, T, self.hid, self.inter, self.cpu_threads, self.gu_t, self.dn_t
                )

        sp = mp + "shared_expert."
        sg = self.matmul(self._v(views, sp + "gate_proj.weight"), X_c)
        su = self.matmul(self._v(views, sp + "up_proj.weight"), X_c)
        sh_out = self.matmul(self._v(views, sp + "down_proj.weight"), silu(sg) * su)
        sh_scale = sigmoid(self.matmul(self._v(views, mp + "shared_expert_gate.weight"), X_c)[:, 0])
        return moe_out + sh_scale[:, None] * sh_out

    def _stream_lm_head(self, x_final, prof=None):
        fd, off, _, dtype, shape = self.store.tensors[self.lm_head_name]
        rows, raw_cols = shape
        is_q4 = (dtype == "U8") and (self.lm_head_scale is not None)
        is_q8 = (dtype == "I8") and (self.lm_head_scale is not None)
        logical_cols = (self.lm_head_scale.shape[1] * 32) if is_q4 else raw_cols
        use_sdot = 1 if self.use_sdot else 0
        if self.lm_head_pinned is not None:
            tc0 = time.perf_counter()
            if is_q4:
                self.kern.q4_matvec(ptr_u8(self.lm_head_pinned), ptr_u16(self.lm_head_scale), ptr_f32(x_final), ptr_f32(self.tmp_logits), rows, logical_cols, self.cpu_threads, use_sdot)
            elif is_q8:
                if self.exp_row4:
                    self.kern.i8_matvec_r4(ptr_i8(self.lm_head_pinned), ptr_f32(self.lm_head_scale), ptr_f32(x_final), ptr_f32(self.tmp_logits), rows, logical_cols, self.cpu_threads, use_sdot)
                else:
                    self.kern.i8_matvec(ptr_i8(self.lm_head_pinned), ptr_f32(self.lm_head_scale), ptr_f32(x_final), ptr_f32(self.tmp_logits), rows, logical_cols, self.cpu_threads, use_sdot)
            else:
                self.kern.bf16_matvec(ptr_u16(self.lm_head_pinned), ptr_f32(x_final), ptr_f32(self.tmp_logits), rows, logical_cols, self.cpu_threads)
            if prof is not None:
                prof["cpu_lm"] += time.perf_counter() - tc0
            return self.tmp_logits
        row_bytes = raw_cols if (is_q4 or is_q8) else (raw_cols * 2)
        chunk_rows = min(rows, self.slots[0].cap // row_bytes)
        r0 = 0
        s_idx = 0
        cur_rows = min(chunk_rows, rows - r0)
        def _read_striped(r_start, r_cnt, dst_ptr):
            tot_b = r_cnt * row_bytes
            base_off = off + r_start * row_bytes
            ns = max(1, min(self.io_threads, tot_b // (1024 * 1024)))
            if ns <= 1:
                self.store.batch_read_into([(fd, base_off, tot_b, dst_ptr)], dontneed=self.io_dontneed)
                return
            step = (tot_b // ns) & ~4095
            if step <= 0:
                self.store.batch_read_into([(fd, base_off, tot_b, dst_ptr)], dontneed=self.io_dontneed)
                return
            specs = []
            pos = 0
            for i in range(ns):
                ln = (tot_b - pos) if (i == ns - 1) else step
                specs.append((fd, base_off + pos, ln, dst_ptr + pos))
                pos += ln
            self.store.batch_read_into(specs, dontneed=self.io_dontneed)

        t0 = time.perf_counter()
        _read_striped(0, cur_rows, self.slots[0].buf.ctypes.data)
        if prof is not None:
            prof["io_lm"] += time.perf_counter() - t0
        while r0 < rows:
            nxt_r0 = r0 + cur_rows
            pf_thread = None
            nxt_s = 1 - s_idx
            nxt_rows = min(chunk_rows, rows - nxt_r0) if nxt_r0 < rows else 0
            if nxt_rows > 0:
                def _pf(r_start=nxt_r0, r_cnt=nxt_rows, dst=self.slots[nxt_s].buf.ctypes.data):
                    _read_striped(r_start, r_cnt, dst)
                pf_thread = threading.Thread(target=_pf, daemon=True)
                pf_thread.start()
            tc0 = time.perf_counter()
            y_ptr = self.tmp_logits[r0:r0 + cur_rows]
            if is_q4:
                w_chunk = self.slots[s_idx].buf[:cur_rows * row_bytes].view(np.uint8).reshape(cur_rows, raw_cols)
                s_chunk = self.lm_head_scale[r0:r0 + cur_rows]
                self.kern.q4_matvec(ptr_u8(w_chunk), ptr_u16(s_chunk), ptr_f32(x_final), ptr_f32(y_ptr), cur_rows, logical_cols, self.cpu_threads, use_sdot)
            elif is_q8:
                w_chunk = self.slots[s_idx].buf[:cur_rows * row_bytes].view(np.int8).reshape(cur_rows, raw_cols)
                s_chunk = self.lm_head_scale[r0:r0 + cur_rows]
                if self.exp_row4:
                    self.kern.i8_matvec_r4(ptr_i8(w_chunk), ptr_f32(s_chunk), ptr_f32(x_final), ptr_f32(y_ptr), cur_rows, logical_cols, self.cpu_threads, use_sdot)
                else:
                    self.kern.i8_matvec(ptr_i8(w_chunk), ptr_f32(s_chunk), ptr_f32(x_final), ptr_f32(y_ptr), cur_rows, logical_cols, self.cpu_threads, use_sdot)
            else:
                w_chunk = self.slots[s_idx].buf[:cur_rows * row_bytes].view(np.uint16).reshape(cur_rows, raw_cols)
                self.kern.bf16_matvec(ptr_u16(w_chunk), ptr_f32(x_final), ptr_f32(y_ptr), cur_rows, logical_cols, self.cpu_threads)
            if prof is not None:
                prof["cpu_lm"] += time.perf_counter() - tc0
            self.slots[s_idx].layer_id = -1
            if pf_thread is not None:
                tw0 = time.perf_counter()
                pf_thread.join()
                if prof is not None:
                    prof["io_lm"] += time.perf_counter() - tw0
            r0 = nxt_r0
            cur_rows = nxt_rows
            s_idx = nxt_s
        return self.tmp_logits

    def _cauchy_lm_head_argmax(self, x_final, champion_id=0):
        fd, off, _, dtype, shape = self.store.tensors[self.lm_head_name]
        rows, cols = shape
        use_sdot = 1 if self.use_sdot else 0
        x_c = np.ascontiguousarray(x_final, dtype=np.float32)
        t_tot0 = time.perf_counter()
        # 1. Evaluate Warm-Start Champion row first (single 2 KB read)
        champ = int(champion_id) % rows
        row_buf = np.empty(cols, dtype=np.int8)
        t_io = 0.0
        t_cpu = 0.0
        ti0 = time.perf_counter()
        self.store.batch_read_into([(fd, off + champ * cols, cols, row_buf.ctypes.data)], dontneed=1)
        t_io += time.perf_counter() - ti0
        tc0 = time.perf_counter()
        sc_arr = np.array([self.lm_head_scale[champ]], dtype=np.float32)
        y1 = np.empty(1, dtype=np.float32)
        self.kern.i8_matvec(ptr_i8(row_buf), ptr_f32(sc_arr), ptr_f32(x_c), ptr_f32(y1), 1, cols, 1, use_sdot)
        best_val = float(y1[0])
        best_id = champ
        x_norm = float(self.kern.i8_quant_x_norm(ptr_f32(x_c), cols, use_sdot))
        br = self.lm_block_rows
        nb = len(self.lm_block_max_norm)
        kept = []
        skipped = 0
        for b in range(nb):
            ub = float(self.lm_block_max_norm[b]) * x_norm * 1.0001
            if ub < best_val:
                skipped += 1
            else:
                kept.append(b)
        t_cpu += time.perf_counter() - tc0
        # Read & evaluate only surviving blocks in slot buffer batches
        slot_max_b = max(1, self.slots[0].cap // (br * cols))
        for k0 in range(0, len(kept), slot_max_b):
            grp = kept[k0:k0 + slot_max_b]
            specs = []
            dst_base = self.slots[0].buf.ctypes.data
            row_offs = []
            cur_off = 0
            for b in grp:
                r0 = b * br
                cnt = min(br, rows - r0)
                ln = cnt * cols
                specs.append((fd, off + r0 * cols, ln, dst_base + cur_off))
                row_offs.append((r0, cnt, cur_off))
                cur_off += ln
            ti0 = time.perf_counter()
            self.store.batch_read_into(specs, dontneed=1)
            t_io += time.perf_counter() - ti0
            tc0 = time.perf_counter()
            for r0, cnt, boff in row_offs:
                w_b = self.slots[0].buf[boff:boff + cnt * cols].view(np.int8).reshape(cnt, cols)
                s_b = self.lm_head_scale[r0:r0 + cnt]
                y_b = self.tmp_logits[r0:r0 + cnt]
                fn = self.kern.i8_matvec_r4 if self.exp_row4 else self.kern.i8_matvec
                fn(ptr_i8(w_b), ptr_f32(s_b), ptr_f32(x_c), ptr_f32(y_b), cnt, cols, self.cpu_threads, use_sdot)
                li = int(np.argmax(y_b))
                lv = float(y_b[li])
                if lv > best_val:
                    best_val = lv
                    best_id = r0 + li
            t_cpu += time.perf_counter() - tc0
        self.slots[0].layer_id = -1
        return best_id, best_val, skipped, nb, t_io * 1000.0, t_cpu * 1000.0, (time.perf_counter() - t_tot0) * 1000.0

    def _compute_logits(self, h_last, prof=None):
        hn = rmsnorm(h_last, self.mixer["hc_norm"], self.eps, offset=1.0)
        lr = silu(self.matvec(self.mixer["down"], hn.reshape(self.hc * self.hid)) / float(self.hc))
        mix_w = sigmoid(self.matvec(self.mixer["up"], lr)).reshape(self.hc, self.hid)
        x_final = (mix_w * hn).mean(axis=0).astype(np.float32)
        if self.exp_lm_cauchy:
            self.last_x_final = x_final.copy()
        return self._stream_lm_head(x_final, prof=prof)

    def encode_vision(self, frames_u8, progress_cb=None):
        if not self.vis_prefix:
            raise RuntimeError("Questo checkpoint non contiene pesi visual.*")
        if frames_u8.ndim == 3:
            frames_u8 = frames_u8[None, ...]
        F, H, W, C = frames_u8.shape
        if C != 3:
            raise ValueError(f"Attesi 3 canali RGB, trovati {C}")
        m = self.vis_merge
        p = self.vis_patch
        tp = self.vis_tpatch
        mult = m * p
        if H % mult != 0 or W % mult != 0:
            nh = max(mult, (H // mult) * mult)
            nw = max(mult, (W // mult) * mult)
            frames_u8 = np.stack([resize_rgb_bilinear(frames_u8[i], nh, nw) for i in range(F)], axis=0)
            H, W = nh, nw
        if F == 1 or (F % tp) != 0:
            pad_n = (tp - (F % tp)) if F > 1 else (tp - 1)
            frames_u8 = np.concatenate([frames_u8] + [frames_u8[-1:]] * pad_n, axis=0)
            F = frames_u8.shape[0]

        grid_t = F // tp
        grid_h = H // p
        grid_w = W // p

        if progress_cb:
            progress_cb("Carico Vision Encoder (0,89 GB)...")
        vis_names = [k for k in self.store.tensors if k.startswith(self.vis_prefix)]
        vis_w = {k[len(self.vis_prefix):]: self.store.read_array(k, as_f32=False, dontneed=1) for k in vis_names}

        try:
            x = (frames_u8.astype(np.float32) / 255.0 - self.vis_mean[None, None, None, :]) / self.vis_std[None, None, None, :]
            x = x.transpose(0, 3, 1, 2)  # (F, 3, H, W)
            patches = x.reshape(grid_t, tp, 3, grid_h // m, m, p, grid_w // m, m, p)
            patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
            n_tok = grid_t * grid_h * grid_w
            patches = np.ascontiguousarray(patches.reshape(n_tok, 3 * tp * p * p), dtype=np.float32)

            pw_raw = vis_w["patch_embed.proj.weight"]
            v_hid = pw_raw.shape[0]
            in_dim = int(pw_raw.size // v_hid)
            pw = pw_raw.reshape(v_hid, in_dim)
            pb = bf16_to_f32(vis_w["patch_embed.proj.bias"]) if "patch_embed.proj.bias" in vis_w else None
            toks = self.matmul(pw, patches)
            if pb is not None:
                toks += pb[None, :]

            if "pos_embed.weight" in vis_w:
                pe_w = bf16_to_f32(vis_w["pos_embed.weight"])
                side = int(round(math.sqrt(pe_w.shape[0])))
                pe_grid = pe_w.reshape(side, side, v_hid)
                hi = np.linspace(0, side - 1, grid_h, dtype=np.float32)
                wi = np.linspace(0, side - 1, grid_w, dtype=np.float32)
                h0 = np.floor(hi).astype(np.int32)
                w0 = np.floor(wi).astype(np.int32)
                h1 = np.minimum(h0 + 1, side - 1)
                w1 = np.minimum(w0 + 1, side - 1)
                dh = (hi - h0)[:, None, None]
                dw = (wi - w0)[None, :, None]
                pe_hw = (
                    pe_grid[h0[:, None], w0[None, :]] * (1.0 - dh) * (1.0 - dw)
                    + pe_grid[h0[:, None], w1[None, :]] * (1.0 - dh) * dw
                    + pe_grid[h1[:, None], w0[None, :]] * dh * (1.0 - dw)
                    + pe_grid[h1[:, None], w1[None, :]] * dh * dw
                )
                pe_hw = pe_hw.reshape(grid_h // m, m, grid_w // m, m, v_hid).transpose(0, 2, 1, 3, 4).reshape(grid_h * grid_w, v_hid)
                toks += np.tile(pe_hw, (grid_t, 1))

            n_heads = int(self.vcfg.get("num_attention_heads", 16 if v_hid % 16 == 0 else max(1, v_hid // 72)))
            h_dim = v_hid // n_heads
            half_hd = h_dim // 2
            qdim = half_hd // 2
            inv_freq_v = 1.0 / (10000.0 ** (np.arange(0, half_hd, 2, dtype=np.float32) / float(half_hd)))
            bh = np.arange(grid_h // m, dtype=np.int32)[:, None, None, None]
            bw = np.arange(grid_w // m, dtype=np.int32)[None, :, None, None]
            mh = np.arange(m, dtype=np.int32)[None, None, :, None]
            mw = np.arange(m, dtype=np.int32)[None, None, None, :]
            hc_1 = np.broadcast_to(bh * m + mh, (grid_h // m, grid_w // m, m, m)).reshape(-1)
            wc_1 = np.broadcast_to(bw * m + mw, (grid_h // m, grid_w // m, m, m)).reshape(-1)
            hc = np.tile(hc_1, grid_t).astype(np.float32)
            wc = np.tile(wc_1, grid_t).astype(np.float32)
            freqs_v = np.concatenate([hc[:, None] * inv_freq_v[None, :qdim], wc[:, None] * inv_freq_v[None, :qdim]], axis=-1)
            cos_v = np.cos(freqs_v)[:, None, :]
            sin_v = np.sin(freqs_v)[:, None, :]

            blk_ids = sorted(set(int(mt.group(1)) for k in vis_w for mt in [re.match(r"blocks\.(\d+)\.norm1\.weight$", k)] if mt))
            for idx_b, b in enumerate(blk_ids):
                if progress_cb and (idx_b % 9 == 0 or idx_b + 1 == len(blk_ids)):
                    progress_cb(f"Vision Encoder {idx_b + 1}/{len(blk_ids)}...")
                bp = f"blocks.{b}."
                nw1 = bf16_to_f32(vis_w[bp + "norm1.weight"])
                nb1 = bf16_to_f32(vis_w[bp + "norm1.bias"]) if (bp + "norm1.bias") in vis_w else None
                n1 = layernorm(toks, nw1, nb1, 1e-6)
                qb = bf16_to_f32(vis_w[bp + "attn.qkv.bias"]) if (bp + "attn.qkv.bias") in vis_w else 0.0
                qkv = self.matmul(vis_w[bp + "attn.qkv.weight"], n1) + qb
                q, k, v = np.split(qkv.reshape(n_tok, 3, n_heads, h_dim), 3, axis=1)
                q, k, v = q[:, 0].copy(), k[:, 0].copy(), v[:, 0]
                q0, q1 = q[:, :, :half_hd].copy(), q[:, :, half_hd:].copy()
                q[:, :, :half_hd] = q0 * cos_v - q1 * sin_v
                q[:, :, half_hd:] = q1 * cos_v + q0 * sin_v
                k0, k1 = k[:, :, :half_hd].copy(), k[:, :, half_hd:].copy()
                k[:, :, :half_hd] = k0 * cos_v - k1 * sin_v
                k[:, :, half_hd:] = k1 * cos_v + k0 * sin_v

                sc = np.einsum("thd,shd->hts", q, k) / math.sqrt(h_dim)
                at = np.einsum("hts,shd->thd", softmax(sc, -1), v).reshape(n_tok, v_hid)
                pbj = bf16_to_f32(vis_w[bp + "attn.proj.bias"]) if (bp + "attn.proj.bias") in vis_w else 0.0
                toks += self.matmul(vis_w[bp + "attn.proj.weight"], at) + pbj

                nw2 = bf16_to_f32(vis_w[bp + "norm2.weight"])
                nb2 = bf16_to_f32(vis_w[bp + "norm2.bias"]) if (bp + "norm2.bias") in vis_w else None
                n2 = layernorm(toks, nw2, nb2, 1e-6)
                b1 = bf16_to_f32(vis_w[bp + "mlp.linear_fc1.bias"]) if (bp + "mlp.linear_fc1.bias") in vis_w else 0.0
                pre_mlp = self.matmul(vis_w[bp + "mlp.linear_fc1.weight"], n2) + b1
                if "silu" in self.vis_act:
                    f1 = silu(pre_mlp)
                elif "tanh" in self.vis_act or "quick" in self.vis_act:
                    f1 = gelu_tanh(pre_mlp)
                else:
                    f1 = gelu_exact(pre_mlp)
                b2 = bf16_to_f32(vis_w[bp + "mlp.linear_fc2.bias"]) if (bp + "mlp.linear_fc2.bias") in vis_w else 0.0
                toks += self.matmul(vis_w[bp + "mlp.linear_fc2.weight"], f1) + b2

            fc1_in = vis_w["merger.linear_fc1.weight"].shape[1]
            n_vis = n_tok // (m * m)
            mn_w = bf16_to_f32(vis_w["merger.norm.weight"])
            mn_b = bf16_to_f32(vis_w["merger.norm.bias"]) if "merger.norm.bias" in vis_w else None
            if mn_w.size == v_hid:
                mn = layernorm(toks, mn_w, mn_b, 1e-6).reshape(n_vis, fc1_in)
            else:
                mn = layernorm(toks.reshape(n_vis, fc1_in), mn_w, mn_b, 1e-6)
            m1_b = bf16_to_f32(vis_w["merger.linear_fc1.bias"]) if "merger.linear_fc1.bias" in vis_w else 0.0
            m2_b = bf16_to_f32(vis_w["merger.linear_fc2.bias"]) if "merger.linear_fc2.bias" in vis_w else 0.0
            m1 = gelu_exact(self.matmul(vis_w["merger.linear_fc1.weight"], mn) + m1_b)
            m_out = self.matmul(vis_w["merger.linear_fc2.weight"], m1) + m2_b
            return np.ascontiguousarray(m_out, dtype=np.float32), (grid_t, grid_h // m, grid_w // m)
        finally:
            del vis_w
            gc.collect()

    def _build_mrope_positions(self, ids, vision_items=None):
        T = len(ids)
        pos_3d = np.empty((3, T), dtype=np.int32)
        cur = int(self.next_rope_pos)
        if not vision_items:
            ar = np.arange(cur, cur + T, dtype=np.int32)
            pos_3d[:] = ar[None, :]
            return pos_3d, cur + T

        pad_set = {self.image_pad_id, self.video_pad_id}
        vi = 0
        i = 0
        while i < T:
            tid = int(ids[i])
            if tid in pad_set and vi < len(vision_items):
                embeds, (gt, gh, gw) = vision_items[vi]
                vi += 1
                expected = int(gt * gh * gw)
                j = i
                while j < T and int(ids[j]) in pad_set and (j - i) < expected:
                    off = j - i
                    ti = off // (gh * gw)
                    rem = off % (gh * gw)
                    hi = rem // gw
                    wi = rem % gw
                    pos_3d[0, j] = cur + ti
                    pos_3d[1, j] = cur + hi
                    pos_3d[2, j] = cur + wi
                    j += 1
                cur += max(gt, gh, gw)
                i = j
            else:
                pos_3d[0, i] = cur
                pos_3d[1, i] = cur
                pos_3d[2, i] = cur
                cur += 1
                i += 1
        return pos_3d, cur

    def prefill_tokens(self, ids, use_ple=True, vision_items=None, progress_cb=None, stop_cb=None):
        T = len(ids)
        if T <= 1 and not vision_items:
            return self.forward_token(ids[0], want_logits=True, use_ple=use_ple)
        hist_start = len(self.tok_hist)
        pos_3d, next_pos = self._build_mrope_positions(ids, vision_items=vision_items)

        h = np.empty((T, self.hc, self.hid), dtype=np.float32)
        pad_set = {self.image_pad_id, self.video_pad_id} if vision_items else set()
        vi = 0
        v_off = 0
        for t, tid in enumerate(ids):
            itid = int(tid)
            self.tok_hist.append(itid)
            if vision_items and itid in pad_set and vi < len(vision_items):
                emb_mat, _ = vision_items[vi]
                h[t] = emb_mat[v_off][None, :]
                v_off += 1
                if v_off >= emb_mat.shape[0]:
                    vi += 1
                    v_off = 0
            else:
                emb = self.store.read_row_f32(self.embed_name, itid)
                h[t] = emb[None, :]

        if 0 not in self.pinned:
            self.start_prefetch(0)
        for l in range(self.nlayers):
            if stop_cb and stop_cb():
                return None, None
            if progress_cb:
                progress_cb(l + 1, self.nlayers)
            pref = f"{self.lm_prefix}layers.{l}."
            if l in self.pinned:
                views = self.pinned[l]
            else:
                self.wait_prefetch()
                views = self._load_fixed_into_slot(l, l % 4)
            if l + 1 < self.nlayers and (l + 1) not in self.pinned:
                self.start_prefetch(l + 1)

            hn_flat, x_in = self._hc_in_batch(h, views, pref + "attn_hyper_connection.")
            if (l % self.full_interval) != (self.full_interval - 1):
                y_att = self._run_gdn_batch(l, x_in, views, pref)
            else:
                y_att = self._run_full_attn_batch(l, x_in, views, pref, pos_3d)
            self._hc_out_batch(h, hn_flat, y_att, views, pref + "attn_hyper_connection.")

            hn_flat, x_in = self._hc_in_batch(h, views, pref + "mlp_hyper_connection.")
            y_mlp = self._run_moe_batch(l, x_in, views, pref)
            self._hc_out_batch(h, hn_flat, y_mlp, views, pref + "mlp_hyper_connection.")

            if use_ple and any(".ple." in k for k in views):
                self._run_ple_batch(l, h, views, pref, hist_start)

        self.next_rope_pos = next_pos
        h_last = h[-1]
        return self._compute_logits(h_last), h_last

    def forward_token(self, tok_id, want_logits=True, use_ple=True):
        t_tot0 = time.perf_counter()
        self.reservoir.begin_token()
        res_h0, res_m0 = self.reservoir.hits, self.reservoir.misses
        prof = {"io_fix": 0.0, "io_exp": 0.0, "io_ple": 0.0, "io_lm": 0.0,
                "cpu_att": 0.0, "cpu_moe": 0.0, "cpu_ple": 0.0, "cpu_lm": 0.0}
        self.tok_hist.append(int(tok_id))
        emb = self.store.read_row_f32(self.embed_name, int(tok_id))
        h = np.tile(emb, (self.hc, 1)).astype(np.float32)

        if 0 not in self.pinned:
            self.start_prefetch(0)
        for l in range(self.nlayers):
            pref = f"{self.lm_prefix}layers.{l}."
            if l in self.pinned:
                views = self.pinned[l]
            else:
                t_f0 = time.perf_counter()
                self.wait_prefetch()
                views = self._load_fixed_into_slot(l, l % 4)
                prof["io_fix"] += time.perf_counter() - t_f0
            if l + 1 < self.nlayers and (l + 1) not in self.pinned:
                self.start_prefetch(l + 1)

            ta0 = time.perf_counter()
            hn_flat, x_in = self._hc_in(h, views, pref + "attn_hyper_connection.")
            if (l % self.full_interval) != (self.full_interval - 1):
                y_att = self._run_gdn(l, x_in, views, pref)
            else:
                y_att = self._run_full_attn(l, x_in, views, pref)
            self._hc_out(h, hn_flat, y_att, views, pref + "attn_hyper_connection.")
            prof["cpu_att"] += time.perf_counter() - ta0

            tm0 = time.perf_counter()
            hn_flat, x_in = self._hc_in(h, views, pref + "mlp_hyper_connection.")
            prof["cpu_moe"] += time.perf_counter() - tm0
            y_mlp = self._run_moe(l, x_in, views, pref, prof=prof)
            tm1 = time.perf_counter()
            self._hc_out(h, hn_flat, y_mlp, views, pref + "mlp_hyper_connection.")
            prof["cpu_moe"] += time.perf_counter() - tm1

            if use_ple and any(".ple." in k for k in views):
                self._run_ple(l, h, views, pref, prof=prof)

            if self.diag and l in (0, 1, 3, 39):
                print(f"  [DIAG L{l:02d}] h_rms={np.sqrt(np.mean(h*h)):.4f} max={np.max(np.abs(h)):.3f}")

        self.next_rope_pos += 1
        out_lg = self._compute_logits(h, prof=prof) if want_logits else None
        prof["total"] = time.perf_counter() - t_tot0
        prof["res_hits"] = self.reservoir.hits - res_h0
        prof["res_tot"] = (self.reservoir.hits - res_h0) + (self.reservoir.misses - res_m0)
        prof["res_slots"] = len(self.reservoir.slots)
        prof["res_cap"] = self.reservoir.max_slots
        self.last_prof = prof
        return out_lg, h

    @staticmethod
    def fmt_prof(prof):
        if not prof:
            return ""
        ms = lambda k: prof.get(k, 0.0) * 1000.0
        io_tot = ms("io_fix") + ms("io_exp") + ms("io_ple") + ms("io_lm")
        cpu_tot = ms("cpu_att") + ms("cpu_moe") + ms("cpu_ple") + ms("cpu_lm")
        rh = int(prof.get("res_hits", 0))
        rt = int(prof.get("res_tot", 0))
        res_s = f" | res={rh}/{rt}({100*rh//max(rt,1)}%,{int(prof.get('res_slots',0))}/{int(prof.get('res_cap',0))})" if prof.get("res_cap", 0) > 0 else ""
        return (
            f"[PROF tok ] tot={ms('total'):.0f}ms (io={io_tot:.0f}ms cpu={cpu_tot:.0f}ms) | "
            f"io(fix={ms('io_fix'):.0f} exp={ms('io_exp'):.0f} ple={ms('io_ple'):.0f} lm={ms('io_lm'):.0f}) | "
            f"cpu(att={ms('cpu_att'):.0f} moe={ms('cpu_moe'):.0f} ple={ms('cpu_ple'):.0f} lm={ms('cpu_lm'):.0f}){res_s}"
        )

    def run_vision_test(self):
        if not self.vis_prefix:
            print("[VIS] Prefisso visual non trovato!")
            return
        rss0, _ = mem_info_mb()
        t0 = time.time()
        img = np.full((1, 64, 64, 3), 140, dtype=np.uint8)
        emb, thw = self.encode_vision(img)
        dt = (time.time() - t0) * 1000
        rss1, av1 = mem_info_mb()
        print(f"[VIS OK] thw={thw} tokens={emb.shape[0]}x{emb.shape[1]} | tot={dt:.0f}ms out_rms={np.sqrt(np.mean(emb*emb)):.4f} | RSS {rss0:.0f}->{rss1:.0f}MB Avail={av1:.0f}MB")

    def run_mtp_test(self, tok_id, h_last):
        if not self.mtp_prefix:
            print("[MTP] Prefisso mtp non trovato!")
            return
        rss0, _ = mem_info_mb()
        t0 = time.time()
        mp = self.mtp_prefix
        emb = self.store.read_row_f32(self.embed_name, int(tok_id))
        ne = rmsnorm(emb, self.store.read_array(self._res(mp + "pre_fc_norm_embedding.weight"), True), self.eps, 1.0)
        nh = rmsnorm(h_last, self.store.read_array(self._res(mp + "pre_fc_norm_hidden.weight"), True), self.eps, 1.0)
        fc_emb_w = self._read_weight(mp + "fc_embedding.weight")
        fc_hid_w = self._read_weight(mp + "fc_hidden.weight")
        eh_shp = self._weight_shape(fc_hid_w)
        ee_shp = self._weight_shape(fc_emb_w)
        hn_in = nh.reshape(-1) if eh_shp[1] == nh.size else nh[0]
        ne_in = ne.reshape(-1) if ee_shp[1] == ne.size else ne[:ee_shp[1]]
        fc_in = self.matvec(fc_emb_w, ne_in) + self.matvec(fc_hid_w, hn_in)
        t_ms = (time.time() - t0) * 1000
        rss1, av1 = mem_info_mb()
        print(f"[MTP OK] fc_proj({eh_shp[0]}x{eh_shp[1]})={t_ms:.0f}ms fc_rms={np.sqrt(np.mean(fc_in*fc_in)):.4f} | RSS {rss0:.0f}->{rss1:.0f}MB Avail={av1:.0f}MB")

    def run_check(self, tok):
        pl = self.ple_meta["ple_layers"] if self.ple_meta else []
        print(
            f"[CFG] hc={self.hc} eps={self.eps} gate={self.output_gate_type} "
            f"exp={self.n_exp}/{self.k_exp} norm_topk={self.norm_topk_prob} "
            f"rscale={self.routed_scaling} ple={pl} gu_t={self.gu_t} dn_t={self.dn_t}",
            flush=True,
        )
        c_math = safe_encode_chat(tok, "Quanto fa 2+2? Rispondi solo con il numero.", think=False)
        c_it = safe_encode_chat(tok, "Qual è la capitale d'Italia? Rispondi solo con il nome.", think=False)
        for label, ids, gen_n, use_p in [
            ("2+2_noPLE", c_math, 4, False),
            ("2+2_PLE", c_math, 4, True),
            ("Roma_PLE", c_it, 4, True),
        ]:
            t0 = time.time()
            self.reset_state()
            logits, _ = self.prefill_tokens(ids, use_ple=use_p)
            t_pf = time.time() - t0
            pr = softmax(logits.astype(np.float32))
            t3 = np.argpartition(pr, -3)[-3:]; t3 = t3[np.argsort(-pr[t3])]
            t3s = " ".join(f"{tok.decode([int(x)])!r}({pr[x]*100:.1f}%)" for x in t3)
            gids = []
            td0 = time.time()
            clg = logits
            eos_set = {248044, 248046}
            for s in range(gen_n):
                nx = int(np.argmax(clg))
                if nx in eos_set:
                    break
                gids.append(nx)
                if s + 1 == gen_n:
                    break
                clg, _ = self.forward_token(nx, want_logits=True, use_ple=use_p)
            t_dec = time.time() - td0
            print(f"[{label:11s}] pf={t_pf:4.1f}s ({len(ids)/max(t_pf,1e-6):.2f}t/s) dec={t_dec:4.1f}s | {t3s} | gen={tok.decode(gids)!r}", flush=True)
        if self.last_prof:
            print(self.fmt_prof(self.last_prof), flush=True)
        if self.exp_lm_cauchy and self.last_x_final is not None:
            tf0 = time.perf_counter()
            lg_full = self._stream_lm_head(self.last_x_final)
            t_full_ms = (time.perf_counter() - tf0) * 1000.0
            full_id = int(np.argmax(lg_full))
            for lbl, cid in [("warm", full_id), ("cold", 0)]:
                bid, bval, sk, nb, io_ms, cpu_ms, tot_ms = self._cauchy_lm_head_argmax(self.last_x_final, champion_id=cid)
                pct = 100.0 * sk / max(nb, 1)
                print(f"[CAUCHY {lbl:4s}] exact={bid==full_id} top1={bid}/{full_id} skip={sk}/{nb} ({pct:.1f}%) tot={tot_ms:.0f}ms (io={io_ms:.0f} cpu={cpu_ms:.0f}) vs full={t_full_ms:.0f}ms", flush=True)
        # Parity check: batch prefill vs sequential token-by-token on 4 tokens
        probe = c_it[-4:]
        self.reset_state()
        lg_b, _ = self.prefill_tokens(probe, use_ple=True)
        lg_b = lg_b.astype(np.float32).copy()
        self.reset_state()
        lg_s = None
        for i, tid in enumerate(probe):
            lg_s, _ = self.forward_token(tid, want_logits=(i == len(probe) - 1), use_ple=True)
        lg_s = lg_s.astype(np.float32)
        diff = float(np.max(np.abs(lg_b - lg_s)))
        cos = float(np.dot(lg_b, lg_s) / (np.linalg.norm(lg_b) * np.linalg.norm(lg_s) + 1e-12))
        print(f"[PARITY 4t ] max_diff={diff:.4f} cos={cos:.6f} top1_b={int(np.argmax(lg_b))} top1_s={int(np.argmax(lg_s))}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="La capitale d'Italia è")
    ap.add_argument("-m", "--model", default=MODEL_DIR_DEFAULT)
    ap.add_argument("-n", "--max-tokens", type=int, default=32)
    ap.add_argument("--pin", default="auto", help="Strati fissi in RAM o 'auto'")
    ap.add_argument("--min-liberi", type=int, default=1800)
    ap.add_argument("--cpu", type=int, default=5)
    ap.add_argument("--io", type=int, default=0, help="Thread I/O paralleli (0=auto: 12 su INT4/INT8, 4 su BF16)")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--no-sdot", action="store_true", help="Disabilita ARM SDOT (confronto FP32)")
    ap.add_argument("--exp-scale-cache", action="store_true", help="[TEST] Cache scale expert in RAM (~120 MB)")
    ap.add_argument("--exp-overlap", action="store_true", help="Forza overlap shared_expert durante io_exp (default ON su quantizzati)")
    ap.add_argument("--no-overlap", action="store_true", help="Disattiva overlap shared_expert")
    ap.add_argument("--exp-row4", action="store_true", help="[TEST] Kernel SDOT 4-righe in registri")
    ap.add_argument("--exp-lm-cauchy", action="store_true", help="[TEST] Cauchy-Schwarz + Warm-Start su lm_head")
    ap.add_argument("--exp-lm-pin", action="store_true", help="Forza lm_head in RAM (default ON su quantizzati)")
    ap.add_argument("--no-lm-pin", action="store_true", help="Non tenere lm_head in RAM")
    ap.add_argument("--exp-no-fadvise", action="store_true", help="Salta posix_fadvise(DONTNEED) (default ON su quantizzati)")
    ap.add_argument("--fadvise", action="store_true", help="Riattiva posix_fadvise(DONTNEED) dopo ogni lettura")
    ap.add_argument("--exp-topk", type=int, default=0, help="[TEST LOSSY] Limita expert MoE attivi (es. 6 o 4 invece di 8)")
    ap.add_argument("--reservoir-mb", type=int, default=-1, help="RAM max per Hot-Expert Reservoir MB (-1=auto sicuro, 0=OFF)")
    ap.add_argument("--no-reservoir", action="store_true", help="Disattiva Hot-Expert Reservoir")
    ap.add_argument("--no-ple", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--image", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--vision-test", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    t_boot = time.time()
    tok = load_tok(args.model)
    extra_res = 950 if args.vision_test else 0
    ovl_opt = False if args.no_overlap else (True if args.exp_overlap else None)
    lmp_opt = False if args.no_lm_pin else (True if args.exp_lm_pin else None)
    nf_opt = False if args.fadvise else (True if args.exp_no_fadvise else None)
    eng = Qwen4Engine(
        args.model, args.cpu, args.io if args.io > 0 else None, args.pin, args.min_liberi, args.diag, extra_res,
        use_sdot=not args.no_sdot,
        exp_scale_cache=args.exp_scale_cache,
        exp_overlap=ovl_opt,
        exp_row4=args.exp_row4,
        exp_lm_cauchy=args.exp_lm_cauchy,
        exp_lm_pin=lmp_opt,
        exp_no_fadvise=nf_opt,
        exp_topk=args.exp_topk,
        reservoir_mb=0 if args.no_reservoir else args.reservoir_mb,
    )
    rss, av = mem_info_mb()
    if eng.is_q4 and eng.is_q8:
        fmt_lbl = "INT4+INT8+SDOT" if eng.use_sdot else "INT4+INT8"
    elif eng.is_q4:
        fmt_lbl = "INT4+SDOT" if eng.use_sdot else "INT4"
    elif eng.is_q8:
        fmt_lbl = "INT8+SDOT" if eng.use_sdot else "INT8"
    else:
        fmt_lbl = "BF16"
    exp_tags = [f"io={eng.io_threads}"]
    if eng.exp_overlap: exp_tags.append("ovl")
    if eng.lm_head_pinned is not None: exp_tags.append("lm_pin")
    if eng.exp_no_fadvise: exp_tags.append("nofadv")
    if eng.exp_scale_cache_on: exp_tags.append(f"sc={len(eng.exp_scales)}")
    if eng.exp_row4: exp_tags.append("r4")
    if eng.exp_lm_cauchy: exp_tags.append("cauchy")
    if eng.exp_topk_override: exp_tags.append(f"topk={eng.k_exp}(LOSSY)")
    if eng.reservoir.active: exp_tags.append(f"res={eng.reservoir.max_slots}")
    exp_s = f" | MODE={','.join(exp_tags)}"
    print(f"DNL Qwen4 {fmt_lbl} | Pin={eng.n_pinned}/{eng.nlayers} | Gate={eng.output_gate_type} | Slot=4x{eng.slots[0].cap//(1024*1024)}MB{exp_s} | RSS={rss:.0f}MB Avail={av:.0f}MB | Boot={time.time()-t_boot:.2f}s")

    if args.check:
        eng.run_check(tok)
        eng.store.close()
        return

    if args.vision_test:
        eng.run_vision_test()

    vision_items = []
    vision_specs = []
    if args.image:
        frames = load_media_frames_cli(args.image, "image", 1, 384)
        tv0 = time.time()
        vemb, thw = eng.encode_vision(frames)
        print(f"Vision Image: shape={frames.shape} -> thw={thw} ({vemb.shape[0]} tok) in {time.time()-tv0:.2f}s")
        vision_items.append((vemb, thw))
        vision_specs.append(("image", vemb.shape[0], thw))
    if args.video:
        frames = load_media_frames_cli(args.video, "video", args.frames, 256)
        tv0 = time.time()
        vemb, thw = eng.encode_vision(frames)
        print(f"Vision Video: shape={frames.shape} -> thw={thw} ({vemb.shape[0]} tok) in {time.time()-tv0:.2f}s")
        vision_items.append((vemb, thw))
        vision_specs.append(("video", vemb.shape[0], thw))

    if vision_specs:
        q_txt = args.prompt if args.prompt != "La capitale d'Italia è" else "Descrivi dettagliatamente ciò che vedi in italiano."
        ids = build_multimodal_user_tokens(tok, q_txt, vision_specs, think=args.think,
                                           vis_start=eng.vis_start_id, vis_end=eng.vis_end_id,
                                           img_pad=eng.image_pad_id, vid_pad=eng.video_pad_id)
    elif args.chat and hasattr(tok, "encode_chat"):
        ids = safe_encode_chat(tok, args.prompt, think=args.think)
    else:
        ids = tok.encode(args.prompt)
    print(f"Prompt ({len(ids)} tok): {args.prompt!r}")

    tp0 = time.time()
    logits, h_last = eng.prefill_tokens(ids, use_ple=not args.no_ple, vision_items=vision_items or None)
    prefill_s = time.time() - tp0
    print(f"Prefill: {prefill_s:.2f}s ({len(ids)/max(prefill_s,1e-6):.2f} tok/s)")

    if args.mtp and h_last is not None:
        top1 = int(np.argmax(logits))
        eng.run_mtp_test(top1, h_last)

    gen = []
    eos_set = {getattr(tok, "eos_token_id", 248044), find_special_id(tok, "<|im_end|>", 248046)}
    td0 = time.time()
    for step in range(args.max_tokens):
        probs = softmax(logits.astype(np.float32))
        top3 = np.argpartition(probs, -3)[-3:]
        top3 = top3[np.argsort(-probs[top3])]
        if step == 0 or args.diag:
            t3s = " | ".join(f"{tok.decode([int(x)])!r}({probs[x]*100:.1f}%)" for x in top3)
            print(f"Top3[step={step}]: {t3s}")
        nxt = int(top3[0])
        if nxt in eos_set:
            break
        gen.append(nxt)
        sys.stdout.write(tok.decode([nxt]))
        sys.stdout.flush()
        if step + 1 == args.max_tokens:
            break
        t_tok = time.time()
        logits, h_last = eng.forward_token(nxt, want_logits=True, use_ple=not args.no_ple)
        if args.diag:
            rss, av = mem_info_mb()
            print(f"\n  [tok {step+1}: {time.time()-t_tok:.2f}s | RSS={rss:.0f}MB Avail={av:.0f}MB | {eng.fmt_prof(eng.last_prof)}]")
    dec_s = time.time() - td0
    dec_gen = max(0, len(gen) - 1)
    rss, av = mem_info_mb()
    print(f"\nDecode: {len(gen)} tok in {dec_s:.2f}s ({(dec_gen/dec_s if dec_gen and dec_s>0 else 0):.2f} tok/s) | RSS={rss:.0f}MB Avail={av:.0f}MB")
    eng.store.close()

if __name__ == "__main__":
    main()
