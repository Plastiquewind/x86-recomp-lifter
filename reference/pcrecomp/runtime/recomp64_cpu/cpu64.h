/*
 * cpu64.h: the machine model the x86-64 lifter (tools/lift/lift64_cpu.py, generate64.py) emits against.
 *
 * Portable C, so the same header serves difftest64.py on the host (x86-64, compared against the real CPU) and the
 * ARM64 build of a port. Guest addresses are 64-bit values; a memory access turns one into a host pointer through
 * recomp_guest_base, which the host sets once. GVA(a) is a guest address written as a constant.
 *
 * Helpers the emitted code calls: the register and flag rules of x86-64 (32-bit writes zero-extend, 8/16-bit writes
 * keep the rest, flags as in the SDM), the SSE lane operations and the guest stack and calls. Calls are modelled as
 * the hardware does them: push the return address, then dispatch(c, target) runs the lifted body at target.
 */
#ifndef CPU64_H
#define CPU64_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#if defined(_MSC_VER)
#define CPU64_ALIGN16 __declspec(align(16))
#else
#define CPU64_ALIGN16 __attribute__((aligned(16)))
#endif

typedef CPU64_ALIGN16 union {
    float f32[4];
    double f64[2];
    int8_t i8[16];
    uint8_t u8[16];
    int16_t i16[8];
    uint16_t u16[8];
    int32_t i32[4];
    uint32_t u32[4];
    int64_t i64[2];
    uint64_t u64[2];
} XMM;

typedef struct CPU {
    uint64_t rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi;
    uint64_t r8, r9, r10, r11, r12, r13, r14, r15;
    uint64_t rip;
    uint8_t cf, pf, af, zf, sf, of, df;
    uint32_t mxcsr;
    /* xmm[16] is scratch: the VEX three-operand forms compute into it, so the destination can alias a source. */
    XMM xmm[17];
} CPU;

/* Set by the host: the host address of guest address 0, and the TEB of the running thread (gs:). */
extern uint8_t *recomp_guest_base;
extern uint8_t *recomp_gs_base;

/* The global dispatcher: runs the lifted body at a guest address. Provided by the generated dispatch table. */
void dispatch(CPU *c, uint64_t target);
/* The same, for an indirect jump (no return address was pushed). */
void dispatch_jmp(CPU *c, uint64_t target);
/* An instruction the lifter could not translate. Never returns. */
void recomp_todo(uint64_t address, const char *what);
#define RECOMP_TODO(address, what) recomp_todo((address), (what))

#define GVA(a) ((uint64_t)(a))

static inline uint8_t *recomp_host(uint64_t a) { return recomp_guest_base + a; }

static inline uint8_t rd8(uint64_t a) { uint8_t v; memcpy(&v, recomp_host(a), 1); return v; }
static inline uint16_t rd16(uint64_t a) { uint16_t v; memcpy(&v, recomp_host(a), 2); return v; }
static inline uint32_t rd32(uint64_t a) { uint32_t v; memcpy(&v, recomp_host(a), 4); return v; }
static inline uint64_t rd64(uint64_t a) { uint64_t v; memcpy(&v, recomp_host(a), 8); return v; }
static inline float rdss(uint64_t a) { float v; memcpy(&v, recomp_host(a), 4); return v; }
static inline double rdsd(uint64_t a) { double v; memcpy(&v, recomp_host(a), 8); return v; }
static inline XMM rdxm(uint64_t a) { XMM v; memcpy(&v, recomp_host(a), 16); return v; }

static inline void wr8(uint64_t a, uint8_t v) { memcpy(recomp_host(a), &v, 1); }
static inline void wr16(uint64_t a, uint16_t v) { memcpy(recomp_host(a), &v, 2); }
static inline void wr32(uint64_t a, uint32_t v) { memcpy(recomp_host(a), &v, 4); }
static inline void wr64(uint64_t a, uint64_t v) { memcpy(recomp_host(a), &v, 8); }
static inline void wrxm(uint64_t a, XMM v) { memcpy(recomp_host(a), &v, 16); }
static inline void wrss(uint64_t a, float v) { memcpy(recomp_host(a), &v, 4); }
static inline void wrsd(uint64_t a, double v) { memcpy(recomp_host(a), &v, 8); }

/* TEB-relative (gs:) accesses. */
static inline uint32_t rd_gs32(uint64_t off) { uint32_t v; memcpy(&v, recomp_gs_base + off, 4); return v; }
static inline uint64_t rd_gs64(uint64_t off) { uint64_t v; memcpy(&v, recomp_gs_base + off, 8); return v; }
static inline void wr_gs32(uint64_t off, uint32_t v) { memcpy(recomp_gs_base + off, &v, 4); }
static inline void wr_gs64(uint64_t off, uint64_t v) { memcpy(recomp_gs_base + off, &v, 8); }

/* Register views. A 32-bit write zero-extends; 8- and 16-bit writes keep the rest of the register. */
static inline uint8_t R8L(uint64_t x) { return (uint8_t)x; }
static inline uint8_t R8H(uint64_t x) { return (uint8_t)(x >> 8); }
static inline uint16_t R16(uint64_t x) { return (uint16_t)x; }
static inline uint32_t R32(uint64_t x) { return (uint32_t)x; }
#define SET64(dst, v) ((dst) = (uint64_t)(v))
#define SET32(dst, v) ((dst) = (uint64_t)(uint32_t)(v))
#define SET16(dst, v) ((dst) = ((dst) & ~(uint64_t)0xFFFFu) | (uint16_t)(v))
#define SET8L(dst, v) ((dst) = ((dst) & ~(uint64_t)0xFFu) | (uint8_t)(v))
#define SET8H(dst, v) ((dst) = ((dst) & ~(uint64_t)0xFF00u) | ((uint64_t)(uint8_t)(v) << 8))

/* The guest stack. */
static inline void push64(CPU *c, uint64_t v) { c->rsp -= 8; wr64(c->rsp, v); }
static inline uint64_t pop64(CPU *c) { uint64_t v = rd64(c->rsp); c->rsp += 8; return v; }

/* RFLAGS as the PUSHF / POPF instructions see them. Bit 1 is always set. */
static inline uint64_t eflags_pack(const CPU *c)
{
    return 0x2u | (uint64_t)c->cf | ((uint64_t)c->pf << 2) | ((uint64_t)c->af << 4) | ((uint64_t)c->zf << 6)
         | ((uint64_t)c->sf << 7) | ((uint64_t)c->df << 10) | ((uint64_t)c->of << 11);
}
static inline void eflags_unpack(CPU *c, uint64_t v)
{
    c->cf = (v >> 0) & 1; c->pf = (v >> 2) & 1; c->af = (v >> 4) & 1; c->zf = (v >> 6) & 1;
    c->sf = (v >> 7) & 1; c->df = (v >> 10) & 1; c->of = (v >> 11) & 1;
}

/* Integer flags. Each takes operands of width sz (1, 2, 4 or 8 bytes), masks them to it, and returns the result
 * masked to it. */
static inline uint64_t size_mask(int sz) { return sz == 8 ? ~(uint64_t)0 : (((uint64_t)1 << (8 * sz)) - 1); }
static inline uint64_t sign_bit(int sz) { return (uint64_t)1 << (8 * sz - 1); }

static inline void flags_szp(CPU *c, uint64_t r, int sz)
{
    uint8_t low = (uint8_t)r, p = 1;
    for (int i = 0; i < 8; i++) p ^= (low >> i) & 1;
    c->pf = p;
    c->zf = r == 0;
    c->sf = (r & sign_bit(sz)) != 0;
}

static inline uint64_t flags_add(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, r = (x + y) & m;
    c->cf = r < x;
    c->of = ((x ^ r) & (y ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_adc(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, ci = c->cf ? 1 : 0;
    uint64_t r = (x + y + ci) & m;
    c->cf = ci ? (r <= x) : (r < x);
    c->of = ((x ^ r) & (y ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_sub(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, r = (x - y) & m;
    c->cf = x < y;
    c->of = ((x ^ y) & (x ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_sbb(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, bi = c->cf ? 1 : 0;
    uint64_t r = (x - y - bi) & m;
    c->cf = bi ? (x <= y) : (x < y);
    c->of = ((x ^ y) & (x ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

/* AND, OR, XOR, TEST: CF and OF clear, AF undefined (cleared here). */
static inline uint64_t flags_logicz(CPU *c, uint64_t v, int sz)
{
    uint64_t r = v & size_mask(sz);
    c->cf = 0; c->of = 0; c->af = 0;
    flags_szp(c, r, sz);
    return r;
}

/* INC and DEC leave CF alone. */
static inline uint64_t flags_incs(CPU *c, uint64_t x, int sz)
{
    uint64_t m = size_mask(sz), v = x & m, r = (v + 1) & m;
    c->of = v == (sign_bit(sz) - 1);
    c->af = ((v ^ 1 ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_decs(CPU *c, uint64_t x, int sz)
{
    uint64_t m = size_mask(sz), v = x & m, r = (v - 1) & m;
    c->of = v == sign_bit(sz);
    c->af = ((v ^ 1 ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

/* Shifts and rotates. The count is masked to 6 bits (5 below 64-bit); a zero count leaves the value and the flags. */
static inline unsigned count_mask(uint64_t cnt, int sz) { return (unsigned)(cnt & (sz == 8 ? 63u : 31u)); }

static inline uint64_t op_shl(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    int bits = 8 * sz;
    if (!n) return x;
    uint64_t r = (x << n) & m;
    c->cf = n <= (unsigned)bits ? (x >> (bits - n)) & 1 : 0;
    if (n == 1) c->of = ((r & sign_bit(sz)) != 0) ^ c->cf;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t op_shr(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    if (!n) return x;
    uint64_t r = x >> n;
    c->cf = (x >> (n - 1)) & 1;
    if (n == 1) c->of = (x & sign_bit(sz)) != 0;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t op_sar(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    int sh = 64 - 8 * sz;
    if (!n) return x;
    int64_t s = (int64_t)(x << sh) >> sh;
    uint64_t r = (uint64_t)(s >> n) & m;
    c->cf = (uint64_t)(s >> (n - 1)) & 1;
    if (n == 1) c->of = 0;
    flags_szp(c, r, sz);
    return r;
}

/* RCL and RCR: rotate through CF. The count is masked as for the other shifts, then taken modulo width + 1. */
static inline uint64_t op_rcl(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n0 = count_mask(cnt, sz), bits = 8 * sz, n = n0 % (bits + 1);
    for (unsigned i = 0; i < n; i++) {
        uint64_t top = (x >> (bits - 1)) & 1;
        x = ((x << 1) | (c->cf ? 1u : 0u)) & m;
        c->cf = (uint8_t)top;
    }
    if (n0 == 1) c->of = ((x & sign_bit(sz)) != 0) ^ c->cf;
    return x;
}

static inline uint64_t op_rcr(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n0 = count_mask(cnt, sz), bits = 8 * sz, n = n0 % (bits + 1);
    for (unsigned i = 0; i < n; i++) {
        uint64_t low = x & 1;
        x = (x >> 1) | ((c->cf ? (uint64_t)1 : 0u) << (bits - 1));
        c->cf = (uint8_t)low;
    }
    if (n0 == 1) c->of = (((x >> (bits - 1)) ^ (x >> (bits - 2))) & 1) != 0;
    return x;
}

static inline uint64_t op_rol(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    unsigned bits = 8 * sz, k = n % bits;
    if (!n) return x;
    uint64_t r = k ? ((x << k) | (x >> (bits - k))) & m : x;
    c->cf = (uint8_t)(r & 1);
    if (n == 1) c->of = ((r & sign_bit(sz)) != 0) ^ c->cf;
    return r;
}

static inline uint64_t op_ror(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    unsigned bits = 8 * sz, k = n % bits;
    if (!n) return x;
    uint64_t r = k ? ((x >> k) | (x << (bits - k))) & m : x;
    c->cf = (uint8_t)((r >> (bits - 1)) & 1);
    if (n == 1) c->of = (((r >> (bits - 1)) ^ (r >> (bits - 2))) & 1) != 0;
    return r;
}

static inline uint64_t op_shld(CPU *c, uint64_t d, uint64_t s, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = d & m, y = s & m;
    unsigned n = count_mask(cnt, sz), bits = 8 * sz;
    if (!n) return x;
    uint64_t r = (((x << n) | (y >> (bits - n))) & m);
    c->cf = (x >> (bits - n)) & 1;
    if (n == 1) c->of = ((r ^ x) & sign_bit(sz)) != 0;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t op_shrd(CPU *c, uint64_t d, uint64_t s, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = d & m, y = s & m;
    unsigned n = count_mask(cnt, sz), bits = 8 * sz;
    if (!n) return x;
    uint64_t r = (((x >> n) | (y << (bits - n))) & m);
    c->cf = (x >> (n - 1)) & 1;
    if (n == 1) c->of = ((r ^ x) & sign_bit(sz)) != 0;
    flags_szp(c, r, sz);
    return r;
}

/* BT, BTS, BTR, BTC: the bit index is taken modulo the operand width. */
static inline void op_bt(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    c->cf = (v >> (idx & (8 * sz - 1))) & 1;
}
static inline uint64_t op_bts(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v | b) & size_mask(sz);
}
static inline uint64_t op_btr(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v & ~b) & size_mask(sz);
}
static inline uint64_t op_btc(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v ^ b) & size_mask(sz);
}

/* BSF and BSR: the index of the lowest or highest set bit; the caller handles a zero source. */
static inline uint64_t op_bsf(CPU *c, uint64_t dst, uint64_t s, int sz)
{
    uint64_t x = s & size_mask(sz);
    unsigned i = 0;
    (void)dst;
    while (!((x >> i) & 1)) i++;
    c->zf = 0;
    return i;
}
static inline uint64_t op_bsr(CPU *c, uint64_t dst, uint64_t s, int sz)
{
    uint64_t x = s & size_mask(sz);
    unsigned i = 8 * sz - 1;
    (void)dst;
    while (!((x >> i) & 1)) i--;
    c->zf = 0;
    return i;
}

/* Flags the hardware leaves undefined after a zero-source BSF or BSR. */
static inline void bitscan_undef_flags(CPU *c)
{
    c->cf = 0; c->of = 0; c->sf = 0; c->af = 0; c->pf = 0;
}

/* Interlocked operations on a guest address: the LOCK prefix of XADD and CMPXCHG. */
#if defined(_MSC_VER)
#include <intrin.h>
static inline uint32_t atomic_xadd32(uint64_t a, uint32_t v)
{
    return (uint32_t)_InterlockedExchangeAdd((volatile long *)recomp_host(a), (long)v);
}
static inline uint64_t atomic_xadd64(uint64_t a, uint64_t v)
{
    return (uint64_t)_InterlockedExchangeAdd64((volatile __int64 *)recomp_host(a), (__int64)v);
}
static inline uint32_t atomic_cmpxchg32(uint64_t a, uint32_t expected, uint32_t desired)
{
    return (uint32_t)_InterlockedCompareExchange((volatile long *)recomp_host(a), (long)desired, (long)expected);
}
static inline uint64_t atomic_cmpxchg64(uint64_t a, uint64_t expected, uint64_t desired)
{
    return (uint64_t)_InterlockedCompareExchange64((volatile __int64 *)recomp_host(a), (__int64)desired,
                                                   (__int64)expected);
}
#else
static inline uint32_t atomic_xadd32(uint64_t a, uint32_t v)
{
    return __atomic_fetch_add((uint32_t *)recomp_host(a), v, __ATOMIC_SEQ_CST);
}
static inline uint64_t atomic_xadd64(uint64_t a, uint64_t v)
{
    return __atomic_fetch_add((uint64_t *)recomp_host(a), v, __ATOMIC_SEQ_CST);
}
static inline uint32_t atomic_cmpxchg32(uint64_t a, uint32_t expected, uint32_t desired)
{
    uint32_t old = expected;
    __atomic_compare_exchange_n((uint32_t *)recomp_host(a), &old, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return old;
}
static inline uint64_t atomic_cmpxchg64(uint64_t a, uint64_t expected, uint64_t desired)
{
    uint64_t old = expected;
    __atomic_compare_exchange_n((uint64_t *)recomp_host(a), &old, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return old;
}
#endif

/* BSWAP. */
static inline uint16_t bswap16(uint64_t x) { return (uint16_t)(((x & 0xFF) << 8) | ((x >> 8) & 0xFF)); }
#if defined(_MSC_VER)
static inline uint32_t bswap32(uint64_t x) { return _byteswap_ulong((unsigned long)x); }
static inline uint64_t bswap64(uint64_t x) { return _byteswap_uint64(x); }
#else
static inline uint32_t bswap32(uint64_t x) { return __builtin_bswap32((uint32_t)x); }
static inline uint64_t bswap64(uint64_t x) { return __builtin_bswap64(x); }
#endif

/* LFENCE, SFENCE, MFENCE: a full barrier, since the lifted code runs on a weaker memory model than x86's. */
#if defined(_MSC_VER)
static inline void recomp_fence(void) { _ReadWriteBarrier(); __faststorefence(); }
#else
static inline void recomp_fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
#endif

/* MUL and IMUL with a 64-bit operand: the low half is returned, the high half is written through hi. */
#if defined(_MSC_VER)
static inline uint64_t mulu64_128(uint64_t a, uint64_t b, uint64_t *hi) { return _umul128(a, b, hi); }
static inline uint64_t muls64_128(int64_t a, int64_t b, uint64_t *hi) { return (uint64_t)_mul128(a, b, (__int64 *)hi); }
#else
static inline uint64_t mulu64_128(uint64_t a, uint64_t b, uint64_t *hi)
{
    unsigned __int128 p = (unsigned __int128)a * b;
    *hi = (uint64_t)(p >> 64);
    return (uint64_t)p;
}
static inline uint64_t muls64_128(int64_t a, int64_t b, uint64_t *hi)
{
    __int128 p = (__int128)a * b;
    *hi = (uint64_t)((unsigned __int128)p >> 64);
    return (uint64_t)p;
}
#endif

/* SSE scalar and packed lane operations. The lane type picks the overload where C has no overloading. */
static inline float sse_minf(float a, float b) { return a < b ? a : b; }
static inline float sse_maxf(float a, float b) { return a > b ? a : b; }
static inline double sse_mind(double a, double b) { return a < b ? a : b; }
static inline double sse_maxd(double a, double b) { return a > b ? a : b; }
static inline float sse_rcp(float a) { return 1.0f / a; }
static inline float sse_rsqrt(float a) { return 1.0f / sqrtf(a); }

/* Conversions with truncation. Out of range and NaN give x86's "integer indefinite" (the most negative value). */
static inline int32_t sse_cvtt_i32_d(double v)
{
    if (!(v > -2147483649.0 && v < 2147483648.0)) return INT32_MIN;
    return (int32_t)v;
}
static inline int64_t sse_cvtt_i64_d(double v)
{
    if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0)) return INT64_MIN;
    return (int64_t)v;
}
static inline int32_t sse_cvtt_i32_f(float v) { return sse_cvtt_i32_d((double)v); }
static inline int64_t sse_cvtt_i64_f(float v) { return sse_cvtt_i64_d((double)v); }
#define sse_cvtt_i32(v) _Generic((v), float: sse_cvtt_i32_f, double: sse_cvtt_i32_d)(v)
#define sse_cvtt_i64(v) _Generic((v), float: sse_cvtt_i64_f, double: sse_cvtt_i64_d)(v)

/* MOVSS / MOVSD loaded from memory: the low lane is set and the rest of the register is cleared. */
static inline void sse_load_ss(XMM *d, float v) { d->u64[0] = 0; d->u64[1] = 0; d->f32[0] = v; }
static inline void sse_load_sd(XMM *d, double v) { d->u64[0] = 0; d->u64[1] = 0; d->f64[0] = v; }

/* MOVMSKPS / MOVMSKPD: the sign bit of each lane, one bit per lane. */
static inline int sse_movmskps(const XMM *x)
{
    int m = 0;
    for (int i = 0; i < 4; i++) m |= (int)((x->u32[i] >> 31) & 1) << i;
    return m;
}
static inline int sse_movmskpd(const XMM *x)
{
    return (int)((x->u64[0] >> 63) & 1) | (int)((x->u64[1] >> 63) & 1) << 1;
}

/* UCOMISS / COMISS / UCOMISD / COMISD: ZF, PF, CF as the hardware sets them; OF, SF, AF cleared. */
static inline void sse_compare_impl(CPU *c, int unordered, int equal, int less)
{
    c->of = 0; c->sf = 0; c->af = 0;
    if (unordered) { c->zf = 1; c->pf = 1; c->cf = 1; return; }
    c->pf = 0;
    c->zf = equal;
    c->cf = less;
}
static inline void sse_compare_fs(CPU *c, float a, float b)
{
    sse_compare_impl(c, a != a || b != b, a == b, a < b);
}
static inline void sse_compare_ds(CPU *c, double a, double b)
{
    sse_compare_impl(c, a != a || b != b, a == b, a < b);
}
#define sse_compare(c, a, b) _Generic((a), float: sse_compare_fs, double: sse_compare_ds)((c), (a), (b))

/* CPUID and XGETBV answer for the same feature set: x87 and SSE state enabled, no AVX state. */
#define RECOMP_XCR0 0x3ull

/* C++ EH frame tracking for a function with handlers. The 64-bit EH runtime is not modelled yet: the host has to
 * provide these, so a function with handlers cannot be linked until it does. */
void recomp_eh_enter(uint64_t func);
void recomp_eh_leave(void);
#define ES3_EH_ENTER(f) recomp_eh_enter(f)
#define ES3_EH_LEAVE() recomp_eh_leave()

/* CPUID with a fixed answer: the leaves the game reads, not the host CPU. Leaf 1 reports SSE, SSE2 and SSE3. */
void do_cpuid(CPU *c);

#endif
