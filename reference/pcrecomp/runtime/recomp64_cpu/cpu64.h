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

/* The six status flags. A lifted body may keep them in a local of this type instead of in its CPU (lift64_cpu.py,
 * flags in locals): the compiler then holds them in host registers, or drops the ones nothing reads, where a store to
 * the CPU must stay because the CPU outlives the body. The flag helpers take either one (RECOMP64_FL). */
/* may_alias: a helper writes a CPU's flags through &c->fl while the body reads c->zf, so both must be seen as the
 * same bytes whatever type-based alias analysis makes of the two paths. */
#if defined(__GNUC__) || defined(__clang__)
typedef struct __attribute__((__may_alias__)) RECOMP64_FLAGS { uint8_t cf, pf, af, zf, sf, of; } RECOMP64_FLAGS;
#else
typedef struct RECOMP64_FLAGS { uint8_t cf, pf, af, zf, sf, of; } RECOMP64_FLAGS;
#endif

typedef struct CPU {
    uint64_t rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi;
    uint64_t r8, r9, r10, r11, r12, r13, r14, r15;
    uint64_t rip;
    /* The status flags, as one RECOMP64_FLAGS too (&c->fl) for the flag helpers below. */
    union {
        struct { uint8_t cf, pf, af, zf, sf, of; };
        RECOMP64_FLAGS fl;
    };
    uint8_t df;
    uint32_t mxcsr;
    /* xmm[16] is scratch: the VEX three-operand forms compute into it, so the destination can alias a source. */
    XMM xmm[17];
    /* The upper 128 bits of ymm0-15, kept in a parallel array so every existing 128-bit path keeps working
     * unchanged. The rules that make this correct are the ones the ISA states: a VEX.128 instruction ZEROES the
     * destination's upper half, a legacy SSE instruction leaves it alone, and a 256-bit operation reads and writes
     * both halves. Miss the first rule and a 256-bit read sees data from an earlier, unrelated 128-bit value. */
    XMM ymm_hi[17];
    /* x87. Win64 code contains almost none, but it does contain the CRT's inlined `fmod`, which is
     * `fld / fprem / fnstsw ax`; trapping it would abort the game. The registers are doubles, the same model the
     * 32-bit host uses (android-win32-d3d9-host/runtime/recomp_types.h). TOP lives in the status word exactly where
     * the hardware keeps it, so FNSTSW is a plain read and every push and pop updates the field a later FNSTSW sees. */
    double st[8];
    uint16_t fpu_sw;
    uint16_t fpu_cw;
    uint8_t fpu_tag[8];
    /* The runtime's own per-thread data (the host's dispatch cache), reached from the CPU it is handed without a
     * thread-local lookup. Lifted code never touches it. */
    void *host;
} CPU;

/* Set by the host: the host address of guest address 0, and the TEB of the running thread (gs:). */
#ifdef RECOMP64_CONST_GUEST_BASE
/* Opt-in for the lifted sources of a host that sets the base once, before any lifted code runs: declared const, the
 * compiler loads it once per function instead of after every guest store. The host's own sources, which set it,
 * leave the define out. */
extern uint8_t *const recomp_guest_base;
#else
extern uint8_t *recomp_guest_base;
#endif

/* Lifted bodies take their CPU as `CPU *RECOMP64_RESTRICT c`: the CPU never lives in guest memory, so a guest store
 * cannot change a register, and the compiler may keep c->rsp and the rest in host registers across guest stores
 * instead of reloading them. Calls still see c, so a callee's changes are not lost. A host that puts the CPU inside
 * guest memory defines RECOMP64_RESTRICT empty. With Clang, a large body uses c more often than LLVM's capture
 * tracking looks by default (100 uses), and the qualifier is then ignored; build the lifted sources with
 * -mllvm -capture-tracking-max-uses-to-explore=100000 to keep it. */
#ifndef RECOMP64_RESTRICT
#define RECOMP64_RESTRICT __restrict
#endif
/* A host with several guest threads builds with -DRECOMP_TLS=_Thread_local, so gs: is per thread. */
#ifndef RECOMP_TLS
#define RECOMP_TLS
#endif
extern RECOMP_TLS uint8_t *recomp_gs_base;

/* The global dispatcher: runs the lifted body at a guest address. Provided by the generated dispatch table. */
void dispatch(CPU *c, uint64_t target);
/* The same, for an indirect jump (no return address was pushed). */
void dispatch_jmp(CPU *c, uint64_t target);

/* Call-site caches for indirect calls (opt-in: -DRECOMP64_SITE_CACHE on the lifted sources, GCC/Clang only).
 * Each dispatch(c, t) in lifted code gets its own static word, a pointer to an immutable {va, fn} pair the host
 * resolved for that site last time: the host's dispatch table entry of a lifted body, or an entry the host made once
 * for an import that forwards to a lifted export. A hit is one load and one compare, then a direct call of the body;
 * a miss (or a target the host does not cache: shims, sentinels) goes to recomp64_dispatch_miss, which runs the
 * target as dispatch() would and may fill the word. One pointer is stored and loaded as a whole and what it points to
 * never changes, so threads racing on a site only ever see a complete pair. The host's own sources leave the define
 * out and call the dispatch() function itself. */
typedef struct recomp64_site { uint64_t va; void (*fn)(CPU *c); } recomp64_site_t;
void recomp64_dispatch_miss(CPU *c, uint64_t target, const recomp64_site_t **site);
#if defined(RECOMP64_SITE_CACHE) && (defined(__GNUC__) || defined(__clang__))
static inline void recomp64_dispatch_site(CPU *c, uint64_t target, const recomp64_site_t **site)
{
    const recomp64_site_t *e = __atomic_load_n(site, __ATOMIC_RELAXED);
    if (__builtin_expect(e != NULL && e->va == target, 1)) { e->fn(c); return; }
    recomp64_dispatch_miss(c, target, site);
}
#define RECOMP64_SITE_ ({ static const recomp64_site_t *recomp64_site_word_; &recomp64_site_word_; })
#define dispatch(c, target) recomp64_dispatch_site((c), (target), RECOMP64_SITE_)
#define dispatch_jmp(c, target) recomp64_dispatch_site((c), (target), RECOMP64_SITE_)
#endif
/* An instruction the lifter could not translate. Never returns. */
void recomp_todo(uint64_t address, const char *what);
#define RECOMP_TODO(address, what) recomp_todo((address), (what))

/* The guest PC at each block leader of a lifted body, for the fault handler to name: a fault in lifted code reports
 * a host address, with no way back to the guest instruction. A body also stores its own address at its entry, and
 * the return address after each call, whatever this macro does. A build that can do without the block address, and
 * the stores to it at every branch target, defines RECOMP64_NO_BLOCK_PC: a fault is then placed within the function
 * and after the last call it made. */
#ifdef RECOMP64_NO_BLOCK_PC
#define RECOMP64_BLOCK_PC(pc) ((void)0)
#else
#define RECOMP64_BLOCK_PC(pc) (c->rip = (pc))
#endif

#define GVA(a) ((uint64_t)(a))

static inline uint8_t *recomp_host(uint64_t a) { return recomp_guest_base + a; }

static inline uint8_t rd8(uint64_t a) { uint8_t v; memcpy(&v, recomp_host(a), 1); return v; }
static inline uint16_t rd16(uint64_t a) { uint16_t v; memcpy(&v, recomp_host(a), 2); return v; }
static inline uint32_t rd32(uint64_t a) { uint32_t v; memcpy(&v, recomp_host(a), 4); return v; }
static inline uint64_t rd64(uint64_t a) { uint64_t v; memcpy(&v, recomp_host(a), 8); return v; }
static inline float rdf32(uint64_t a) { float v; memcpy(&v, recomp_host(a), 4); return v; }
static inline float rdss(uint64_t a) { float v; memcpy(&v, recomp_host(a), 4); return v; }
static inline double rdsd(uint64_t a) { double v; memcpy(&v, recomp_host(a), 8); return v; }
static inline XMM rdxm(uint64_t a) { XMM v; memcpy(&v, recomp_host(a), 16); return v; }
/* A 256-bit access is two 16-byte ones: the low half into the low register, the high half into ymm_hi. */
static inline void rdymm(uint64_t a, XMM *lo, XMM *hi)
{
    memcpy(lo, recomp_host(a), 16);
    memcpy(hi, recomp_host(a) + 16, 16);
}

static inline void wr8(uint64_t a, uint8_t v) { memcpy(recomp_host(a), &v, 1); }
static inline void wr16(uint64_t a, uint16_t v) { memcpy(recomp_host(a), &v, 2); }
static inline void wr32(uint64_t a, uint32_t v) { memcpy(recomp_host(a), &v, 4); }
static inline void wr64(uint64_t a, uint64_t v) { memcpy(recomp_host(a), &v, 8); }
static inline void wrxm(uint64_t a, XMM v) { memcpy(recomp_host(a), &v, 16); }
static inline void wrymm(uint64_t a, XMM lo, XMM hi)
{
    memcpy(recomp_host(a), &lo, 16);
    memcpy(recomp_host(a) + 16, &hi, 16);
}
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

/* ---- x87 ----
 * Status word layout, the hardware one: IE DE ZE OE UE PE SF ES C0 C1 C2 TOP2 TOP1 TOP0 C3 B. TOP is part of it
 * because FNSTSW returns the whole word; keeping a second copy would be one more thing that can drift.
 *
 * A zeroed CPU is a valid x87 state: TOP = 0 and an empty stack with the default control word added by the host. The
 * only consumers in a Win64 binary are the compiler's inlined transcendental/remainder helpers, which empty and
 * reload the registers they use rather than relying on what was there.
 */
#define FPU_C0       0x0100u
#define FPU_C1       0x0200u
#define FPU_C2       0x0400u
#define FPU_C3       0x4000u
#define FPU_TOP_MASK 0x3800u
#define FPU_EXC_MASK 0x80FFu          /* IE..ES and B: the bits FNCLEX clears */

static inline int fpu_top(const CPU *c) { return (int)((c->fpu_sw & FPU_TOP_MASK) >> 11); }
static inline void fpu_set_top(CPU *c, int t)
{
    c->fpu_sw = (uint16_t)((c->fpu_sw & ~FPU_TOP_MASK) | ((unsigned)(t & 7) << 11));
}
static inline int fpu_phys(const CPU *c, int i) { return (fpu_top(c) + i) & 7; }
/* Reading an empty register does not return the stale value; the hardware stores the indefinite QNaN (this is what
 * an FST from an FFREE'd slot writes, and the differential harness checks it). */
static inline double fpu_indefinite(void)
{
    uint64_t ind = 0xFFF8000000000000ull;
    double v;
    memcpy(&v, &ind, sizeof v);
    return v;
}
static inline double fpu_st(const CPU *c, int i)
{
    int p = fpu_phys(c, i);
    return c->fpu_tag[p] ? c->st[p] : fpu_indefinite();
}
static inline void fpu_st_set(CPU *c, int i, double v)
{
    int p = fpu_phys(c, i);
    c->st[p] = v;
    c->fpu_tag[p] = 1;
}

static inline void fpu_push(CPU *c, double v)
{
    int t = (fpu_top(c) - 1) & 7;
    fpu_set_top(c, t);
    c->st[t] = v;
    c->fpu_tag[t] = 1;
}

static inline double fpu_pop(CPU *c)
{
    int t = fpu_top(c);
    double v = c->st[t];
    c->fpu_tag[t] = 0;
    fpu_set_top(c, (t + 1) & 7);
    return v;
}

/* FFREE marks a register empty without moving TOP. The value is left in place, as the hardware leaves it; the tag
 * only matters to a later FXAM/FNSTENV, which this runtime does not translate. */
static inline void fpu_free(CPU *c, int i) { c->fpu_tag[fpu_phys(c, i)] = 0; }

static inline void fpu_clear_exceptions(CPU *c) { c->fpu_sw &= (uint16_t)~FPU_EXC_MASK; }

/* FXSAVE / FXRSTOR: the 512-byte image of the x87, MXCSR and XMM state. Code saves it around work that changes
 * the rounding or flush-to-zero bits (an audio mixer's thread) and restores it after; the registers are doubles here,
 * so ST(i) goes through the 80-bit layout the image has. */
static inline void fpu_ext80_store(uint64_t a, double v)
{
    uint64_t b; memcpy(&b, &v, 8);
    uint16_t sign = (uint16_t)((b >> 48) & 0x8000u), e = (uint16_t)((b >> 52) & 0x7FF);
    uint64_t f = b & 0xFFFFFFFFFFFFFull, mant;
    uint16_t ex;
    if (e == 0 && f == 0) { mant = 0; ex = 0; }
    else if (e == 0x7FF) { mant = 0x8000000000000000ull | (f << 11); ex = 0x7FFF; }
    else if (e == 0) {                                   /* a double denormal is a normal extended number */
        int sh = 0; while (!(f & (1ull << 52))) { f <<= 1; sh++; }
        mant = f << 11; ex = (uint16_t)(15360 + 1 - sh);
    } else { mant = 0x8000000000000000ull | (f << 11); ex = (uint16_t)(e - 1023 + 16383); }
    wr64(a, mant); wr16(a + 8, (uint16_t)(sign | ex));
}
static inline double fpu_ext80_load(uint64_t a)
{
    uint64_t mant = rd64(a); uint16_t se = rd16(a + 8);
    int ex = se & 0x7FFF;
    double v;
    if (ex == 0x7FFF) { uint64_t b = 0x7FF0000000000000ull | ((mant << 1) >> 12); memcpy(&v, &b, 8); }
    else v = ldexp((double)mant, ex - 16383 - 63);
    return (se & 0x8000) ? -v : v;
}
static inline void cpu_fxsave(CPU *c, uint64_t a)
{
    memset(recomp_host(a), 0, 512);
    wr16(a, c->fpu_cw ? c->fpu_cw : 0x027F);
    wr16(a + 2, c->fpu_sw);
    uint8_t tags = 0;
    for (int p = 0; p < 8; p++) if (c->fpu_tag[p]) tags |= (uint8_t)(1u << p);
    memcpy(recomp_host(a + 4), &tags, 1);
    wr32(a + 24, c->mxcsr ? c->mxcsr : 0x1F80);
    wr32(a + 28, 0xFFFF);                                /* MXCSR_MASK */
    for (int i = 0; i < 8; i++) fpu_ext80_store(a + 32 + 16ull * (uint64_t)i, c->st[(fpu_top(c) + i) & 7]);
    for (int i = 0; i < 16; i++) memcpy(recomp_host(a + 160 + 16ull * (uint64_t)i), &c->xmm[i], 16);
}
static inline void cpu_fxrstor(CPU *c, uint64_t a)
{
    c->fpu_cw = rd16(a);
    c->fpu_sw = rd16(a + 2);
    uint8_t tags; memcpy(&tags, recomp_host(a + 4), 1);
    for (int p = 0; p < 8; p++) c->fpu_tag[p] = (uint8_t)((tags >> p) & 1);
    c->mxcsr = rd32(a + 24);
    for (int i = 0; i < 8; i++) c->st[(fpu_top(c) + i) & 7] = fpu_ext80_load(a + 32 + 16ull * (uint64_t)i);
    for (int i = 0; i < 16; i++) memcpy(&c->xmm[i], recomp_host(a + 160 + 16ull * (uint64_t)i), 16);
}
static inline void fpu_init(CPU *c)
{
    memset(c->st, 0, sizeof c->st);
    memset(c->fpu_tag, 0, sizeof c->fpu_tag);
    c->fpu_sw = 0;
    c->fpu_cw = 0x027F;
}

/* FPREM/FPREM1.
 *
 * The hardware may need several passes and reports C2 = 1 (incomplete) between them; every caller loops until C2
 * clears, and the value the loop finally lands on is the exact IEEE remainder of the two doubles. Computing that
 * remainder directly and leaving C2 = 0 lands the same value on the first pass, so the caller's loop still
 * terminates and what it observes is identical. The low three quotient bits (C0 C3 C1 = Q2 Q1 Q0) come from the
 * exact remainder modulo 8|y|; that identity, and the invalid/empty cases below, are the ones the 32-bit runtime
 * checks against hardware (host/core.c void_fpu_remainder). */
static inline int fpu_is_snan(double v)
{
    uint64_t b;
    memcpy(&b, &v, sizeof b);
    return ((b >> 52) & 0x7FF) == 0x7FF && (b & 0x000FFFFFFFFFFFFFull) != 0 &&
           (b & 0x0008000000000000ull) == 0;
}

static inline void fpu_remainder(CPU *c, int nearest)
{
    double x = fpu_st(c, 0), y = fpu_st(c, 1);
    c->fpu_sw &= (uint16_t)~(FPU_C0 | FPU_C1 | FPU_C2 | FPU_C3);

    /* A NaN operand is propagated as itself (quieted if it was signaling), not replaced by the indefinite. That is
     * the IEEE rule and what the hardware does; only an invalid operation with no NaN input produces the indefinite
     * constant. With two NaNs the one carrying the larger significand wins (sign taken from it too), and a tie in
     * significand resolves to the positive one - measured, not guessed: it is the only way to reproduce all of
     * `fff8..02 / 7ff8..01` and `fff8..02 / 7ff8..02` against the real FPU. */
    if (isnan(x) || isnan(y)) {
        double n = x;
        if (isnan(x) && isnan(y)) {
            uint64_t bx, by;
            memcpy(&bx, &x, sizeof bx);
            memcpy(&by, &y, sizeof by);
            uint64_t sx = bx & 0x000FFFFFFFFFFFFFull, sy = by & 0x000FFFFFFFFFFFFFull;
            n = (sy > sx || (sy == sx && !(by >> 63))) ? y : x;
        } else if (isnan(y)) {
            n = y;
        }
        if (fpu_is_snan(n)) {
            uint64_t b;
            memcpy(&b, &n, sizeof b);
            b |= 0x0008000000000000ull;
            memcpy(&n, &b, sizeof n);
        }
        fpu_st_set(c, 0, n);
        return;
    }
    if (isinf(x) || y == 0.0) {
        /* Masked invalid operation stores the x87 "real indefinite" and leaves C2 clear, so the caller's loop ends. */
        fpu_st_set(c, 0, fpu_indefinite());
        return;
    }
    if (isinf(y) || x == 0.0) return;          /* remainder is x, quotient 0 */

    double rt = fmod(x, y);
    double r8 = fmod(x, 8.0 * y);
    if (isinf(8.0 * y)) r8 = x;                /* |y| near DBL_MAX: |q| < 8 already */
    unsigned q = (unsigned)nearbyint(fabs((r8 - rt) / y)) & 7u;
    double r = rt;
    if (nearest) {
        double rn = remainder(x, y);
        if (rn != rt) q = (q + 1u) & 7u;        /* quotient rounded away from zero */
        r = rn;
    }
    if (q & 1u) c->fpu_sw |= FPU_C1;
    if (q & 2u) c->fpu_sw |= FPU_C3;
    if (q & 4u) c->fpu_sw |= FPU_C0;
    fpu_st_set(c, 0, r);
}

/* The flags a flag helper works on: those of a CPU, or a body's own RECOMP64_FLAGS. Each helper below is also a macro
 * of the same name that takes either; inside the macro the name is the function. */
#define RECOMP64_FL(x) _Generic((x), CPU *: &((CPU *)(x))->fl, default: (x))

/* A body that keeps its flags in a local copies them to and from its CPU where another body may read them, only the
 * flags in `live` (RF_* bits). */
static inline void flags_to_cpu(CPU *c, const RECOMP64_FLAGS *f, unsigned live);
static inline void flags_from_cpu(RECOMP64_FLAGS *f, const CPU *c, unsigned live);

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

/* Masked forms. The lifter knows, per instruction, which of the status flags a later instruction can read before
 * they are written again (lift64_cpu.py, dead-flag elimination); it passes them as `live`, a constant with the EFLAGS
 * bits below, and the helper stores only those. The result is the same for any mask. The unmasked names store all
 * six, for code that does not know. */
#define RF_CF 0x001u
#define RF_PF 0x004u
#define RF_AF 0x010u
#define RF_ZF 0x040u
#define RF_SF 0x080u
#define RF_OF 0x800u
#define RF_ALL (RF_CF | RF_PF | RF_AF | RF_ZF | RF_SF | RF_OF)

static inline void flags_to_cpu(CPU *c, const RECOMP64_FLAGS *f, unsigned live)
{
    if (live & RF_CF) c->cf = f->cf;
    if (live & RF_PF) c->pf = f->pf;
    if (live & RF_AF) c->af = f->af;
    if (live & RF_ZF) c->zf = f->zf;
    if (live & RF_SF) c->sf = f->sf;
    if (live & RF_OF) c->of = f->of;
}
static inline void flags_from_cpu(RECOMP64_FLAGS *f, const CPU *c, unsigned live)
{
    if (live & RF_CF) f->cf = c->cf;
    if (live & RF_PF) f->pf = c->pf;
    if (live & RF_AF) f->af = c->af;
    if (live & RF_ZF) f->zf = c->zf;
    if (live & RF_SF) f->sf = c->sf;
    if (live & RF_OF) f->of = c->of;
}

static inline void flags_szp_m(RECOMP64_FLAGS *c, unsigned live, uint64_t r, int sz)
{
    if (live & RF_PF) {
        uint8_t low = (uint8_t)r, p = 1;
        for (int i = 0; i < 8; i++) p ^= (low >> i) & 1;
        c->pf = p;
    }
    if (live & RF_ZF) c->zf = r == 0;
    if (live & RF_SF) c->sf = (r & sign_bit(sz)) != 0;
}
#define flags_szp_m(c, ...) flags_szp_m(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t flags_add_m(RECOMP64_FLAGS *c, unsigned live, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, r = (x + y) & m;
    if (live & RF_CF) c->cf = r < x;
    if (live & RF_OF) c->of = ((x ^ r) & (y ^ r) & sign_bit(sz)) != 0;
    if (live & RF_AF) c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp_m(c, live, r, sz);
    return r;
}
#define flags_add_m(c, ...) flags_add_m(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t flags_adc_m(RECOMP64_FLAGS *c, unsigned live, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, ci = c->cf ? 1 : 0;
    uint64_t r = (x + y + ci) & m;
    if (live & RF_CF) c->cf = ci ? (r <= x) : (r < x);
    if (live & RF_OF) c->of = ((x ^ r) & (y ^ r) & sign_bit(sz)) != 0;
    if (live & RF_AF) c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp_m(c, live, r, sz);
    return r;
}
#define flags_adc_m(c, ...) flags_adc_m(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t flags_sub_m(RECOMP64_FLAGS *c, unsigned live, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, r = (x - y) & m;
    if (live & RF_CF) c->cf = x < y;
    if (live & RF_OF) c->of = ((x ^ y) & (x ^ r) & sign_bit(sz)) != 0;
    if (live & RF_AF) c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp_m(c, live, r, sz);
    return r;
}
#define flags_sub_m(c, ...) flags_sub_m(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t flags_sbb_m(RECOMP64_FLAGS *c, unsigned live, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, bi = c->cf ? 1 : 0;
    uint64_t r = (x - y - bi) & m;
    if (live & RF_CF) c->cf = bi ? (x <= y) : (x < y);
    if (live & RF_OF) c->of = ((x ^ y) & (x ^ r) & sign_bit(sz)) != 0;
    if (live & RF_AF) c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp_m(c, live, r, sz);
    return r;
}
#define flags_sbb_m(c, ...) flags_sbb_m(RECOMP64_FL(c), __VA_ARGS__)

/* AND, OR, XOR, TEST: CF and OF clear, AF undefined (cleared here). */
static inline uint64_t flags_logicz_m(RECOMP64_FLAGS *c, unsigned live, uint64_t v, int sz)
{
    uint64_t r = v & size_mask(sz);
    if (live & RF_CF) c->cf = 0;
    if (live & RF_OF) c->of = 0;
    if (live & RF_AF) c->af = 0;
    flags_szp_m(c, live, r, sz);
    return r;
}
#define flags_logicz_m(c, ...) flags_logicz_m(RECOMP64_FL(c), __VA_ARGS__)

/* INC and DEC leave CF alone. */
static inline uint64_t flags_incs_m(RECOMP64_FLAGS *c, unsigned live, uint64_t x, int sz)
{
    uint64_t m = size_mask(sz), v = x & m, r = (v + 1) & m;
    if (live & RF_OF) c->of = v == (sign_bit(sz) - 1);
    if (live & RF_AF) c->af = ((v ^ 1 ^ r) >> 4) & 1;
    flags_szp_m(c, live, r, sz);
    return r;
}
#define flags_incs_m(c, ...) flags_incs_m(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t flags_decs_m(RECOMP64_FLAGS *c, unsigned live, uint64_t x, int sz)
{
    uint64_t m = size_mask(sz), v = x & m, r = (v - 1) & m;
    if (live & RF_OF) c->of = v == sign_bit(sz);
    if (live & RF_AF) c->af = ((v ^ 1 ^ r) >> 4) & 1;
    flags_szp_m(c, live, r, sz);
    return r;
}
#define flags_decs_m(c, ...) flags_decs_m(RECOMP64_FL(c), __VA_ARGS__)

static inline void flags_szp(RECOMP64_FLAGS *c, uint64_t r, int sz) { flags_szp_m(c, RF_ALL, r, sz); }
#define flags_szp(c, ...) flags_szp(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t flags_add(RECOMP64_FLAGS *c, uint64_t a, uint64_t b, int sz) { return flags_add_m(c, RF_ALL, a, b, sz); }
#define flags_add(c, ...) flags_add(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t flags_adc(RECOMP64_FLAGS *c, uint64_t a, uint64_t b, int sz) { return flags_adc_m(c, RF_ALL, a, b, sz); }
#define flags_adc(c, ...) flags_adc(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t flags_sub(RECOMP64_FLAGS *c, uint64_t a, uint64_t b, int sz) { return flags_sub_m(c, RF_ALL, a, b, sz); }
#define flags_sub(c, ...) flags_sub(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t flags_sbb(RECOMP64_FLAGS *c, uint64_t a, uint64_t b, int sz) { return flags_sbb_m(c, RF_ALL, a, b, sz); }
#define flags_sbb(c, ...) flags_sbb(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t flags_logicz(RECOMP64_FLAGS *c, uint64_t v, int sz) { return flags_logicz_m(c, RF_ALL, v, sz); }
#define flags_logicz(c, ...) flags_logicz(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t flags_incs(RECOMP64_FLAGS *c, uint64_t x, int sz) { return flags_incs_m(c, RF_ALL, x, sz); }
#define flags_incs(c, ...) flags_incs(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t flags_decs(RECOMP64_FLAGS *c, uint64_t x, int sz) { return flags_decs_m(c, RF_ALL, x, sz); }
#define flags_decs(c, ...) flags_decs(RECOMP64_FL(c), __VA_ARGS__)

/* Shifts and rotates. The count is masked to 6 bits (5 below 64-bit); a zero count leaves the value and the flags. */
static inline unsigned count_mask(uint64_t cnt, int sz) { return (unsigned)(cnt & (sz == 8 ? 63u : 31u)); }

static inline uint64_t op_shl(RECOMP64_FLAGS *c, uint64_t v, uint64_t cnt, int sz)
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
#define op_shl(c, ...) op_shl(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t op_shr(RECOMP64_FLAGS *c, uint64_t v, uint64_t cnt, int sz)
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
#define op_shr(c, ...) op_shr(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t op_sar(RECOMP64_FLAGS *c, uint64_t v, uint64_t cnt, int sz)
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
#define op_sar(c, ...) op_sar(RECOMP64_FL(c), __VA_ARGS__)

/* RCL and RCR: rotate through CF. The count is masked as for the other shifts, then taken modulo width + 1. */
static inline uint64_t op_rcl(RECOMP64_FLAGS *c, uint64_t v, uint64_t cnt, int sz)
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
#define op_rcl(c, ...) op_rcl(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t op_rcr(RECOMP64_FLAGS *c, uint64_t v, uint64_t cnt, int sz)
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
#define op_rcr(c, ...) op_rcr(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t op_rol(RECOMP64_FLAGS *c, uint64_t v, uint64_t cnt, int sz)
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
#define op_rol(c, ...) op_rol(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t op_ror(RECOMP64_FLAGS *c, uint64_t v, uint64_t cnt, int sz)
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
#define op_ror(c, ...) op_ror(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t op_shld(RECOMP64_FLAGS *c, uint64_t d, uint64_t s, uint64_t cnt, int sz)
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
#define op_shld(c, ...) op_shld(RECOMP64_FL(c), __VA_ARGS__)

static inline uint64_t op_shrd(RECOMP64_FLAGS *c, uint64_t d, uint64_t s, uint64_t cnt, int sz)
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
#define op_shrd(c, ...) op_shrd(RECOMP64_FL(c), __VA_ARGS__)

/* BT, BTS, BTR, BTC: the bit index is taken modulo the operand width. */
static inline void op_bt(RECOMP64_FLAGS *c, uint64_t v, uint64_t idx, int sz)
{
    c->cf = (v >> (idx & (8 * sz - 1))) & 1;
}
#define op_bt(c, ...) op_bt(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t op_bts(RECOMP64_FLAGS *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v | b) & size_mask(sz);
}
#define op_bts(c, ...) op_bts(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t op_btr(RECOMP64_FLAGS *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v & ~b) & size_mask(sz);
}
#define op_btr(c, ...) op_btr(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t op_btc(RECOMP64_FLAGS *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v ^ b) & size_mask(sz);
}
#define op_btc(c, ...) op_btc(RECOMP64_FL(c), __VA_ARGS__)

/* BSF and BSR: the index of the lowest or highest set bit; the caller handles a zero source. */
static inline uint64_t op_bsf(RECOMP64_FLAGS *c, uint64_t dst, uint64_t s, int sz)
{
    uint64_t x = s & size_mask(sz);
    unsigned i = 0;
    (void)dst;
    while (!((x >> i) & 1)) i++;
    c->zf = 0;
    return i;
}
#define op_bsf(c, ...) op_bsf(RECOMP64_FL(c), __VA_ARGS__)
static inline uint64_t op_bsr(RECOMP64_FLAGS *c, uint64_t dst, uint64_t s, int sz)
{
    uint64_t x = s & size_mask(sz);
    unsigned i = 8 * sz - 1;
    (void)dst;
    while (!((x >> i) & 1)) i--;
    c->zf = 0;
    return i;
}
#define op_bsr(c, ...) op_bsr(RECOMP64_FL(c), __VA_ARGS__)

/* Flags the hardware leaves undefined after a zero-source BSF or BSR. */
static inline void bitscan_undef_flags(RECOMP64_FLAGS *c)
{
    c->cf = 0; c->of = 0; c->sf = 0; c->af = 0; c->pf = 0;
}
#define bitscan_undef_flags(c) bitscan_undef_flags(RECOMP64_FL(c))

/* Interlocked operations on a guest address: the LOCK prefix of XADD and CMPXCHG.
 *
 * A CMPXCHG that fails found a value another thread has not changed yet. A runtime that runs one guest thread at a
 * time defines RECOMP_CONTENDED as the name of a function that lets the others run: a spin loop on CMPXCHG then
 * makes progress instead of holding the CPU for ever. */
#ifdef RECOMP_CONTENDED
void RECOMP_CONTENDED(void);
#define recomp_contended() RECOMP_CONTENDED()
#else
#define recomp_contended() ((void)0)
#endif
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
    uint32_t old = (uint32_t)_InterlockedCompareExchange((volatile long *)recomp_host(a), (long)desired, (long)expected);
    if (old != expected) recomp_contended();
    return old;
}
static inline uint64_t atomic_cmpxchg64(uint64_t a, uint64_t expected, uint64_t desired)
{
    uint64_t old = (uint64_t)_InterlockedCompareExchange64((volatile __int64 *)recomp_host(a), (__int64)desired,
                                                           (__int64)expected);
    if (old != expected) recomp_contended();
    return old;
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
    if (!__atomic_compare_exchange_n((uint32_t *)recomp_host(a), &old, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
        recomp_contended();
    return old;
}
static inline uint64_t atomic_cmpxchg64(uint64_t a, uint64_t expected, uint64_t desired)
{
    uint64_t old = expected;
    if (!__atomic_compare_exchange_n((uint64_t *)recomp_host(a), &old, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
        recomp_contended();
    return old;
}
#endif

/* The other LOCK-prefixed read-modify-writes (lift64_cpu.py, _locked_rmw) become a loop: read, compute, and
 * compare-and-swap until no other thread wrote in between. XCHG with memory is always locked. */
#if defined(_MSC_VER)
static inline uint8_t atomic_ld8(uint64_t a) { return *(volatile uint8_t *)recomp_host(a); }
static inline uint16_t atomic_ld16(uint64_t a) { return *(volatile uint16_t *)recomp_host(a); }
static inline uint32_t atomic_ld32(uint64_t a) { return *(volatile uint32_t *)recomp_host(a); }
static inline uint64_t atomic_ld64(uint64_t a) { return *(volatile uint64_t *)recomp_host(a); }
static inline int atomic_cas8(uint64_t a, uint8_t expected, uint8_t desired)
{
    return (uint8_t)_InterlockedCompareExchange8((volatile char *)recomp_host(a), (char)desired, (char)expected) == expected;
}
static inline int atomic_cas16(uint64_t a, uint16_t expected, uint16_t desired)
{
    return (uint16_t)_InterlockedCompareExchange16((volatile short *)recomp_host(a), (short)desired, (short)expected) == expected;
}
static inline int atomic_cas32(uint64_t a, uint32_t expected, uint32_t desired)
{
    return (uint32_t)_InterlockedCompareExchange((volatile long *)recomp_host(a), (long)desired, (long)expected) == expected;
}
static inline int atomic_cas64(uint64_t a, uint64_t expected, uint64_t desired)
{
    return (uint64_t)_InterlockedCompareExchange64((volatile __int64 *)recomp_host(a), (__int64)desired,
                                                   (__int64)expected) == expected;
}
static inline uint8_t atomic_xchg8(uint64_t a, uint8_t v) { return (uint8_t)_InterlockedExchange8((volatile char *)recomp_host(a), (char)v); }
static inline uint16_t atomic_xchg16(uint64_t a, uint16_t v) { return (uint16_t)_InterlockedExchange16((volatile short *)recomp_host(a), (short)v); }
static inline uint32_t atomic_xchg32(uint64_t a, uint32_t v) { return (uint32_t)_InterlockedExchange((volatile long *)recomp_host(a), (long)v); }
static inline uint64_t atomic_xchg64(uint64_t a, uint64_t v) { return (uint64_t)_InterlockedExchange64((volatile __int64 *)recomp_host(a), (__int64)v); }
#else
#define CPU64_ATOMIC_WIDTH(w)                                                                                       \
static inline uint##w##_t atomic_ld##w(uint64_t a)                                                                  \
{                                                                                                                   \
    return __atomic_load_n((uint##w##_t *)recomp_host(a), __ATOMIC_RELAXED);                                        \
}                                                                                                                   \
static inline int atomic_cas##w(uint64_t a, uint##w##_t expected, uint##w##_t desired)                              \
{                                                                                                                   \
    return __atomic_compare_exchange_n((uint##w##_t *)recomp_host(a), &expected, desired, 0, __ATOMIC_SEQ_CST,      \
                                       __ATOMIC_RELAXED);                                                           \
}                                                                                                                   \
static inline uint##w##_t atomic_xchg##w(uint64_t a, uint##w##_t v)                                                 \
{                                                                                                                   \
    return __atomic_exchange_n((uint##w##_t *)recomp_host(a), v, __ATOMIC_SEQ_CST);                                 \
}
CPU64_ATOMIC_WIDTH(8)
CPU64_ATOMIC_WIDTH(16)
CPU64_ATOMIC_WIDTH(32)
CPU64_ATOMIC_WIDTH(64)
#undef CPU64_ATOMIC_WIDTH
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

/* DIV and IDIV with a 64-bit divisor: the numerator is the full RDX:RAX pair, 128 bits. These return the quotient
 * and remainder through q and r, and 0 when the hardware would have raised #DE - a zero divisor, or a quotient that
 * does not fit in 64 bits. The lifted code reports that case instead of inventing an answer.
 *
 * The shape a compiler actually emits - `xor edx,edx` or `cqo` first, so the numerator is already zero- or
 * sign-extended - takes the first branch and costs one native division. The shift-subtract loop is only for a
 * genuine 128-bit numerator, which is why it is not optimised for speed. */
static inline int divu128_64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t *q, uint64_t *r)
{
    if (d == 0 || hi >= d) return 0;
    if (hi == 0) { *q = lo / d; *r = lo % d; return 1; }
    {
        uint64_t rem = hi, quo = 0;
        for (int i = 63; i >= 0; i--) {
            /* rem is always below d, but a set top bit means the doubled value is above 2^64 and is larger than d,
             * so that step always subtracts. */
            uint64_t carry = rem >> 63;
            rem = (rem << 1) | ((lo >> i) & 1);
            quo <<= 1;
            if (carry || rem >= d) { rem -= d; quo |= 1; }
        }
        *q = quo; *r = rem;
        return 1;
    }
}

static inline int divs128_64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t *q, uint64_t *r)
{
    int neg_n, neg_d, neg_q;
    uint64_t nh, nl, dd, uq, ur;
    if (d == 0) return 0;
    if (hi == (uint64_t)((int64_t)lo >> 63)) {
        int64_t n = (int64_t)lo, dv = (int64_t)d;
        if (dv == -1 && n == INT64_MIN) return 0;      /* -2^63 / -1 overflows */
        *q = (uint64_t)(n / dv);
        *r = (uint64_t)(n % dv);
        return 1;
    }
    neg_n = (int64_t)hi < 0;
    neg_d = (int64_t)d < 0;
    nh = hi; nl = lo; dd = d;
    if (neg_n) { nl = ~nl + 1; nh = ~nh + (nl == 0); }  /* 128-bit two's-complement negate */
    if (neg_d) dd = ~d + 1;
    if (!divu128_64(nh, nl, dd, &uq, &ur)) return 0;
    neg_q = neg_n ^ neg_d;
    if (neg_q ? uq > ((uint64_t)1 << 63) : uq > (uint64_t)INT64_MAX) return 0;
    *q = neg_q ? ~uq + 1 : uq;
    *r = neg_n ? ~ur + 1 : ur;                          /* the remainder takes the dividend's sign */
    return 1;
}

/*
 * Packed integer and float operations on whole registers: XMM in, XMM out.
 *
 * The lifter emits one call per instruction (c->xmm[d] = sse_paddw(c->xmm[d], src)) rather than one assignment per
 * lane. Lane by lane, every instruction became eight or sixteen narrow stores into the CPU struct, which no compiler
 * turns back into a register: a colour-conversion loop of thirty SSE2 instructions ran as about 2,900 ARM instructions,
 * most of them byte and halfword stores. Here each operation is one 16-byte load, the operation and one store, and the
 * compiler keeps values in vector registers between instructions where it can.
 *
 * With GCC or Clang the bodies use the compilers' vector extensions, so they become NEON (or SSE on an x86 host) at
 * any optimisation level. Any other compiler gets the plain lane loops, which compute exactly the same result; the
 * x86-64 differential test (difftest64.py) checks both against the hardware. A body uses a builtin only where the
 * compiler has it, and falls back to the lane loop otherwise.
 */
#ifndef __has_builtin
#define __has_builtin(x) 0
#endif
#if defined(__GNUC__) || defined(__clang__)
#define CPU64_VEC 1
typedef int8_t cpu64_i8x16 __attribute__((vector_size(16)));
typedef uint8_t cpu64_u8x16 __attribute__((vector_size(16)));
typedef int16_t cpu64_i16x8 __attribute__((vector_size(16)));
typedef uint16_t cpu64_u16x8 __attribute__((vector_size(16)));
typedef int32_t cpu64_i32x4 __attribute__((vector_size(16)));
typedef uint32_t cpu64_u32x4 __attribute__((vector_size(16)));
typedef int64_t cpu64_i64x2 __attribute__((vector_size(16)));
typedef uint64_t cpu64_u64x2 __attribute__((vector_size(16)));
typedef float cpu64_f32x4 __attribute__((vector_size(16)));
typedef double cpu64_f64x2 __attribute__((vector_size(16)));
typedef int32_t cpu64_i32x8 __attribute__((vector_size(32)));
typedef uint32_t cpu64_u32x8 __attribute__((vector_size(32)));
typedef int8_t cpu64_i8x8 __attribute__((vector_size(8)));
typedef uint8_t cpu64_u8x8 __attribute__((vector_size(8)));
typedef int16_t cpu64_i16x4 __attribute__((vector_size(8)));
#else
#define CPU64_VEC 0
#endif
#define CPU64_VEC_SHUFFLE (CPU64_VEC && __has_builtin(__builtin_shufflevector))
#define CPU64_VEC_CONVERT (CPU64_VEC && __has_builtin(__builtin_convertvector))
#define CPU64_VEC_SAT (CPU64_VEC && __has_builtin(__builtin_elementwise_add_sat) && __has_builtin(__builtin_elementwise_sub_sat))

/* Two-operand lane maps: a vector expression of va and vb, or the same per-lane expression of a.f[i] and b.f[i]. */
#if CPU64_VEC
#define CPU64_PACKED2(name, vt, f, n, vexpr, lexpr) \
    static inline XMM name(XMM a, XMM b) { vt va, vb, vr; XMM r; memcpy(&va, &a, 16); memcpy(&vb, &b, 16); \
        vr = (vt)(vexpr); memcpy(&r, &vr, 16); return r; }
#else
#define CPU64_PACKED2(name, vt, f, n, vexpr, lexpr) \
    static inline XMM name(XMM a, XMM b) { XMM r; for (int i = 0; i < (n); i++) r.f[i] = (lexpr); return r; }
#endif
/* The lane loop for every compiler, for the operations whose vector form needs a builtin the compiler may lack. */
#define CPU64_LANES2(name, f, n, lexpr) \
    static inline XMM name(XMM a, XMM b) { XMM r; for (int i = 0; i < (n); i++) r.f[i] = (lexpr); return r; }

/* PADD / PSUB: wrapping, on the unsigned lane (the signed forms differ only in their compares). */
CPU64_PACKED2(sse_paddb, cpu64_u8x16, u8, 16, va + vb, (uint8_t)(a.u8[i] + b.u8[i]))
CPU64_PACKED2(sse_paddw, cpu64_u16x8, u16, 8, va + vb, (uint16_t)(a.u16[i] + b.u16[i]))
CPU64_PACKED2(sse_paddd, cpu64_u32x4, u32, 4, va + vb, a.u32[i] + b.u32[i])
CPU64_PACKED2(sse_paddq, cpu64_u64x2, u64, 2, va + vb, a.u64[i] + b.u64[i])
CPU64_PACKED2(sse_psubb, cpu64_u8x16, u8, 16, va - vb, (uint8_t)(a.u8[i] - b.u8[i]))
CPU64_PACKED2(sse_psubw, cpu64_u16x8, u16, 8, va - vb, (uint16_t)(a.u16[i] - b.u16[i]))
CPU64_PACKED2(sse_psubd, cpu64_u32x4, u32, 4, va - vb, a.u32[i] - b.u32[i])
CPU64_PACKED2(sse_psubq, cpu64_u64x2, u64, 2, va - vb, a.u64[i] - b.u64[i])

/* Saturating add and subtract: the exact sum or difference, clamped to the lane type. */
#define CPU64_SAT_LANE(f, op, lo, hi) \
    (((int64_t)a.f[i] op (int64_t)b.f[i]) < (lo) ? (lo) : ((int64_t)a.f[i] op (int64_t)b.f[i]) > (hi) ? (hi) \
     : ((int64_t)a.f[i] op (int64_t)b.f[i]))
#if CPU64_VEC_SAT
CPU64_PACKED2(sse_paddsb, cpu64_i8x16, i8, 16, __builtin_elementwise_add_sat(va, vb), 0)
CPU64_PACKED2(sse_paddsw, cpu64_i16x8, i16, 8, __builtin_elementwise_add_sat(va, vb), 0)
CPU64_PACKED2(sse_psubsb, cpu64_i8x16, i8, 16, __builtin_elementwise_sub_sat(va, vb), 0)
CPU64_PACKED2(sse_psubsw, cpu64_i16x8, i16, 8, __builtin_elementwise_sub_sat(va, vb), 0)
CPU64_PACKED2(sse_paddusb, cpu64_u8x16, u8, 16, __builtin_elementwise_add_sat(va, vb), 0)
CPU64_PACKED2(sse_paddusw, cpu64_u16x8, u16, 8, __builtin_elementwise_add_sat(va, vb), 0)
CPU64_PACKED2(sse_psubusb, cpu64_u8x16, u8, 16, __builtin_elementwise_sub_sat(va, vb), 0)
CPU64_PACKED2(sse_psubusw, cpu64_u16x8, u16, 8, __builtin_elementwise_sub_sat(va, vb), 0)
#else
CPU64_LANES2(sse_paddsb, i8, 16, (int8_t)CPU64_SAT_LANE(i8, +, -0x80, 0x7f))
CPU64_LANES2(sse_paddsw, i16, 8, (int16_t)CPU64_SAT_LANE(i16, +, -0x8000, 0x7fff))
CPU64_LANES2(sse_psubsb, i8, 16, (int8_t)CPU64_SAT_LANE(i8, -, -0x80, 0x7f))
CPU64_LANES2(sse_psubsw, i16, 8, (int16_t)CPU64_SAT_LANE(i16, -, -0x8000, 0x7fff))
CPU64_LANES2(sse_paddusb, u8, 16, (uint8_t)CPU64_SAT_LANE(u8, +, 0, 0xff))
CPU64_LANES2(sse_paddusw, u16, 8, (uint16_t)CPU64_SAT_LANE(u16, +, 0, 0xffff))
CPU64_LANES2(sse_psubusb, u8, 16, (uint8_t)CPU64_SAT_LANE(u8, -, 0, 0xff))
CPU64_LANES2(sse_psubusw, u16, 8, (uint16_t)CPU64_SAT_LANE(u16, -, 0, 0xffff))
#endif

/* PCMPEQ / PCMPGT: all ones or zero per lane. A vector compare already gives -1 or 0 in a lane of the same width. */
CPU64_PACKED2(sse_pcmpeqb, cpu64_u8x16, u8, 16, va == vb, a.u8[i] == b.u8[i] ? 0xffu : 0u)
CPU64_PACKED2(sse_pcmpeqw, cpu64_u16x8, u16, 8, va == vb, a.u16[i] == b.u16[i] ? 0xffffu : 0u)
CPU64_PACKED2(sse_pcmpeqd, cpu64_u32x4, u32, 4, va == vb, a.u32[i] == b.u32[i] ? 0xffffffffu : 0u)
CPU64_PACKED2(sse_pcmpeqq, cpu64_u64x2, u64, 2, va == vb, a.u64[i] == b.u64[i] ? UINT64_MAX : 0u)
CPU64_PACKED2(sse_pcmpgtb, cpu64_i8x16, u8, 16, va > vb, a.i8[i] > b.i8[i] ? 0xffu : 0u)
CPU64_PACKED2(sse_pcmpgtw, cpu64_i16x8, u16, 8, va > vb, a.i16[i] > b.i16[i] ? 0xffffu : 0u)
CPU64_PACKED2(sse_pcmpgtd, cpu64_i32x4, u32, 4, va > vb, a.i32[i] > b.i32[i] ? 0xffffffffu : 0u)

/* PMIN / PMAX: a select through the compare mask, which C allows on vectors where ?: is C++ only. */
#define CPU64_SEL(vt, m, x, y) ((vt)(((m) & (vt)(x)) | (~(m) & (vt)(y))))
CPU64_PACKED2(sse_pminub, cpu64_u8x16, u8, 16, CPU64_SEL(cpu64_u8x16, (cpu64_u8x16)(va < vb), va, vb), a.u8[i] < b.u8[i] ? a.u8[i] : b.u8[i])
CPU64_PACKED2(sse_pmaxub, cpu64_u8x16, u8, 16, CPU64_SEL(cpu64_u8x16, (cpu64_u8x16)(va > vb), va, vb), a.u8[i] > b.u8[i] ? a.u8[i] : b.u8[i])
CPU64_PACKED2(sse_pminsb, cpu64_i8x16, i8, 16, CPU64_SEL(cpu64_i8x16, (cpu64_i8x16)(va < vb), va, vb), a.i8[i] < b.i8[i] ? a.i8[i] : b.i8[i])
CPU64_PACKED2(sse_pmaxsb, cpu64_i8x16, i8, 16, CPU64_SEL(cpu64_i8x16, (cpu64_i8x16)(va > vb), va, vb), a.i8[i] > b.i8[i] ? a.i8[i] : b.i8[i])
CPU64_PACKED2(sse_pminuw, cpu64_u16x8, u16, 8, CPU64_SEL(cpu64_u16x8, (cpu64_u16x8)(va < vb), va, vb), a.u16[i] < b.u16[i] ? a.u16[i] : b.u16[i])
CPU64_PACKED2(sse_pmaxuw, cpu64_u16x8, u16, 8, CPU64_SEL(cpu64_u16x8, (cpu64_u16x8)(va > vb), va, vb), a.u16[i] > b.u16[i] ? a.u16[i] : b.u16[i])
CPU64_PACKED2(sse_pminsw, cpu64_i16x8, i16, 8, CPU64_SEL(cpu64_i16x8, (cpu64_i16x8)(va < vb), va, vb), a.i16[i] < b.i16[i] ? a.i16[i] : b.i16[i])
CPU64_PACKED2(sse_pmaxsw, cpu64_i16x8, i16, 8, CPU64_SEL(cpu64_i16x8, (cpu64_i16x8)(va > vb), va, vb), a.i16[i] > b.i16[i] ? a.i16[i] : b.i16[i])
CPU64_PACKED2(sse_pminud, cpu64_u32x4, u32, 4, CPU64_SEL(cpu64_u32x4, (cpu64_u32x4)(va < vb), va, vb), a.u32[i] < b.u32[i] ? a.u32[i] : b.u32[i])
CPU64_PACKED2(sse_pmaxud, cpu64_u32x4, u32, 4, CPU64_SEL(cpu64_u32x4, (cpu64_u32x4)(va > vb), va, vb), a.u32[i] > b.u32[i] ? a.u32[i] : b.u32[i])
CPU64_PACKED2(sse_pminsd, cpu64_i32x4, i32, 4, CPU64_SEL(cpu64_i32x4, (cpu64_i32x4)(va < vb), va, vb), a.i32[i] < b.i32[i] ? a.i32[i] : b.i32[i])
CPU64_PACKED2(sse_pmaxsd, cpu64_i32x4, i32, 4, CPU64_SEL(cpu64_i32x4, (cpu64_i32x4)(va > vb), va, vb), a.i32[i] > b.i32[i] ? a.i32[i] : b.i32[i])

/* PMULLW keeps the low 16 bits of each product, PMULHW / PMULHUW the high 16 of the signed / unsigned product. */
CPU64_PACKED2(sse_pmullw, cpu64_u16x8, u16, 8, va * vb, (uint16_t)((uint32_t)a.u16[i] * b.u16[i]))
#if CPU64_VEC_CONVERT
CPU64_PACKED2(sse_pmulhw, cpu64_i16x8, i16, 8,
              __builtin_convertvector((__builtin_convertvector(va, cpu64_i32x8) * __builtin_convertvector(vb, cpu64_i32x8)) >> 16, cpu64_i16x8), 0)
CPU64_PACKED2(sse_pmulhuw, cpu64_u16x8, u16, 8,
              __builtin_convertvector((__builtin_convertvector(va, cpu64_u32x8) * __builtin_convertvector(vb, cpu64_u32x8)) >> 16, cpu64_u16x8), 0)
#else
CPU64_LANES2(sse_pmulhw, u16, 8, (uint16_t)(((int32_t)a.i16[i] * (int32_t)b.i16[i]) >> 16))
CPU64_LANES2(sse_pmulhuw, u16, 8, (uint16_t)(((uint32_t)a.u16[i] * (uint32_t)b.u16[i]) >> 16))
#endif
CPU64_LANES2(sse_pmaddwd, i32, 4, (int32_t)((uint32_t)((int32_t)a.i16[2 * i] * b.i16[2 * i]) + (uint32_t)((int32_t)a.i16[2 * i + 1] * b.i16[2 * i + 1])))
CPU64_LANES2(sse_pavgb, u8, 16, (uint8_t)(((uint32_t)a.u8[i] + b.u8[i] + 1) >> 1))
CPU64_LANES2(sse_pavgw, u16, 8, (uint16_t)(((uint32_t)a.u16[i] + b.u16[i] + 1) >> 1))

/* ADDPS and the rest of the packed float arithmetic, lane by lane in IEEE single or double. */
CPU64_PACKED2(sse_addps, cpu64_f32x4, f32, 4, va + vb, a.f32[i] + b.f32[i])
CPU64_PACKED2(sse_subps, cpu64_f32x4, f32, 4, va - vb, a.f32[i] - b.f32[i])
CPU64_PACKED2(sse_mulps, cpu64_f32x4, f32, 4, va * vb, a.f32[i] * b.f32[i])
CPU64_PACKED2(sse_divps, cpu64_f32x4, f32, 4, va / vb, a.f32[i] / b.f32[i])
CPU64_PACKED2(sse_addpd, cpu64_f64x2, f64, 2, va + vb, a.f64[i] + b.f64[i])
CPU64_PACKED2(sse_subpd, cpu64_f64x2, f64, 2, va - vb, a.f64[i] - b.f64[i])
CPU64_PACKED2(sse_mulpd, cpu64_f64x2, f64, 2, va * vb, a.f64[i] * b.f64[i])
CPU64_PACKED2(sse_divpd, cpu64_f64x2, f64, 2, va / vb, a.f64[i] / b.f64[i])

/* PUNPCKL / PUNPCKH: interleave the low or high halves of the two registers, destination lane first. */
#if CPU64_VEC_SHUFFLE
CPU64_PACKED2(sse_punpcklbw, cpu64_u8x16, u8, 16, __builtin_shufflevector(va, vb, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23), 0)
CPU64_PACKED2(sse_punpckhbw, cpu64_u8x16, u8, 16, __builtin_shufflevector(va, vb, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31), 0)
CPU64_PACKED2(sse_punpcklwd, cpu64_u16x8, u16, 8, __builtin_shufflevector(va, vb, 0, 8, 1, 9, 2, 10, 3, 11), 0)
CPU64_PACKED2(sse_punpckhwd, cpu64_u16x8, u16, 8, __builtin_shufflevector(va, vb, 4, 12, 5, 13, 6, 14, 7, 15), 0)
CPU64_PACKED2(sse_punpckldq, cpu64_u32x4, u32, 4, __builtin_shufflevector(va, vb, 0, 4, 1, 5), 0)
CPU64_PACKED2(sse_punpckhdq, cpu64_u32x4, u32, 4, __builtin_shufflevector(va, vb, 2, 6, 3, 7), 0)
CPU64_PACKED2(sse_punpcklqdq, cpu64_u64x2, u64, 2, __builtin_shufflevector(va, vb, 0, 2), 0)
CPU64_PACKED2(sse_punpckhqdq, cpu64_u64x2, u64, 2, __builtin_shufflevector(va, vb, 1, 3), 0)
#else
CPU64_LANES2(sse_punpcklbw, u8, 16, (i & 1 ? b : a).u8[i >> 1])
CPU64_LANES2(sse_punpckhbw, u8, 16, (i & 1 ? b : a).u8[8 + (i >> 1)])
CPU64_LANES2(sse_punpcklwd, u16, 8, (i & 1 ? b : a).u16[i >> 1])
CPU64_LANES2(sse_punpckhwd, u16, 8, (i & 1 ? b : a).u16[4 + (i >> 1)])
CPU64_LANES2(sse_punpckldq, u32, 4, (i & 1 ? b : a).u32[i >> 1])
CPU64_LANES2(sse_punpckhdq, u32, 4, (i & 1 ? b : a).u32[2 + (i >> 1)])
CPU64_LANES2(sse_punpcklqdq, u64, 2, (i & 1 ? b : a).u64[i >> 1])
CPU64_LANES2(sse_punpckhqdq, u64, 2, (i & 1 ? b : a).u64[1 + (i >> 1)])
#endif

/* PACKSS / PACKUS: each lane of the destination, then of the source, narrowed with saturation to the destination
 * type (PACKUSWB clamps a SIGNED word to an UNSIGNED byte). */
#define CPU64_PACK_LANE(sf, n, lo, hi) \
    ((i < (n) ? a.sf[i] : b.sf[i - (n)]) < (lo) ? (lo) : (i < (n) ? a.sf[i] : b.sf[i - (n)]) > (hi) ? (hi) \
     : (i < (n) ? a.sf[i] : b.sf[i - (n)]))
#if CPU64_VEC_SHUFFLE && CPU64_VEC_CONVERT
static inline cpu64_i16x8 cpu64_clamp_i16(cpu64_i16x8 v, int16_t lo, int16_t hi)
{
    cpu64_i16x8 l = v < lo, h = v > hi;
    v = (v & ~l) | ((cpu64_i16x8){0} + lo & l);
    return (v & ~h) | ((cpu64_i16x8){0} + hi & h);
}
static inline cpu64_i32x4 cpu64_clamp_i32(cpu64_i32x4 v, int32_t lo, int32_t hi)
{
    cpu64_i32x4 l = v < lo, h = v > hi;
    v = (v & ~l) | ((cpu64_i32x4){0} + lo & l);
    return (v & ~h) | ((cpu64_i32x4){0} + hi & h);
}
CPU64_PACKED2(sse_packsswb, cpu64_i8x16, i8, 16,
              __builtin_shufflevector(__builtin_convertvector(cpu64_clamp_i16((cpu64_i16x8)va, -0x80, 0x7f), cpu64_i8x8),
                                      __builtin_convertvector(cpu64_clamp_i16((cpu64_i16x8)vb, -0x80, 0x7f), cpu64_i8x8),
                                      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), 0)
CPU64_PACKED2(sse_packuswb, cpu64_u8x16, u8, 16,
              __builtin_shufflevector(__builtin_convertvector(cpu64_clamp_i16((cpu64_i16x8)va, 0, 0xff), cpu64_u8x8),
                                      __builtin_convertvector(cpu64_clamp_i16((cpu64_i16x8)vb, 0, 0xff), cpu64_u8x8),
                                      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), 0)
CPU64_PACKED2(sse_packssdw, cpu64_i16x8, i16, 8,
              __builtin_shufflevector(__builtin_convertvector(cpu64_clamp_i32((cpu64_i32x4)va, -0x8000, 0x7fff), cpu64_i16x4),
                                      __builtin_convertvector(cpu64_clamp_i32((cpu64_i32x4)vb, -0x8000, 0x7fff), cpu64_i16x4),
                                      0, 1, 2, 3, 4, 5, 6, 7), 0)
#else
CPU64_LANES2(sse_packsswb, i8, 16, (int8_t)CPU64_PACK_LANE(i16, 8, -0x80, 0x7f))
CPU64_LANES2(sse_packuswb, u8, 16, (uint8_t)CPU64_PACK_LANE(i16, 8, 0, 0xff))
CPU64_LANES2(sse_packssdw, i16, 8, (int16_t)CPU64_PACK_LANE(i32, 4, -0x8000, 0x7fff))
#endif

/* PSLL / PSRL / PSRA by a count (an immediate or the low quadword of a register). A count at or past the lane width
 * clears the lanes; an arithmetic shift saturates the count instead, so every lane becomes its sign. */
#if CPU64_VEC
#define CPU64_SHIFT(name, vt, f, n, w, op, arith) \
    static inline XMM name(XMM a, uint64_t cnt) { vt va; XMM r; \
        if (cnt >= (w)) { if (!(arith)) { memset(&r, 0, 16); return r; } cnt = (w) - 1; } \
        memcpy(&va, &a, 16); va = va op (int)cnt; memcpy(&r, &va, 16); return r; }
#else
#define CPU64_SHIFT(name, vt, f, n, w, op, arith) \
    static inline XMM name(XMM a, uint64_t cnt) { XMM r; \
        if (cnt >= (w)) { if (!(arith)) { memset(&r, 0, 16); return r; } cnt = (w) - 1; } \
        for (int i = 0; i < (n); i++) r.f[i] = a.f[i] op (int)cnt; return r; }
#endif
CPU64_SHIFT(sse_psllw, cpu64_u16x8, u16, 8, 16, <<, 0)
CPU64_SHIFT(sse_psrlw, cpu64_u16x8, u16, 8, 16, >>, 0)
CPU64_SHIFT(sse_psraw, cpu64_i16x8, i16, 8, 16, >>, 1)
CPU64_SHIFT(sse_pslld, cpu64_u32x4, u32, 4, 32, <<, 0)
CPU64_SHIFT(sse_psrld, cpu64_u32x4, u32, 4, 32, >>, 0)
CPU64_SHIFT(sse_psrad, cpu64_i32x4, i32, 4, 32, >>, 1)
CPU64_SHIFT(sse_psllq, cpu64_u64x2, u64, 2, 64, <<, 0)
CPU64_SHIFT(sse_psrlq, cpu64_u64x2, u64, 2, 64, >>, 0)

/* PSLLDQ / PSRLDQ: the whole register shifted by bytes, zeros shifted in; a count past 15 clears it. */
static inline XMM sse_pslldq(XMM a, unsigned nb)
{
    uint8_t t[32] = {0};
    XMM r;
    if (nb > 16) nb = 16;
    memcpy(t + 16, &a, 16);
    memcpy(&r, t + 16 - nb, 16);
    return r;
}
static inline XMM sse_psrldq(XMM a, unsigned nb)
{
    uint8_t t[32] = {0};
    XMM r;
    if (nb > 16) nb = 16;
    memcpy(t, &a, 16);
    memcpy(&r, t + nb, 16);
    return r;
}

/* PSHUFD / PSHUFLW / PSHUFHW with their immediate selector: the lanes are picked from a copy of the source, and the
 * half a word form does not shuffle is copied unchanged. */
static inline XMM sse_pshufd(XMM a, unsigned imm)
{
    XMM r;
    for (int i = 0; i < 4; i++) r.u32[i] = a.u32[(imm >> (2 * i)) & 3];
    return r;
}
static inline XMM sse_pshuflw(XMM a, unsigned imm)
{
    XMM r = a;
    for (int i = 0; i < 4; i++) r.u16[i] = a.u16[(imm >> (2 * i)) & 3];
    return r;
}
static inline XMM sse_pshufhw(XMM a, unsigned imm)
{
    XMM r = a;
    for (int i = 0; i < 4; i++) r.u16[4 + i] = a.u16[4 + ((imm >> (2 * i)) & 3)];
    return r;
}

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

/* VPMOVMSKB with a 256-bit source: 32 sign bits, the low half's first. */
static inline uint32_t sse_movmskb_32(const XMM *lo, const XMM *hi)
{
    uint32_t m = 0;
    for (int i = 0; i < 16; i++) {
        m |= (uint32_t)((lo->u8[i] >> 7) & 1) << i;
        m |= (uint32_t)((hi->u8[i] >> 7) & 1) << (16 + i);
    }
    return m;
}

/* PCMPISTRI: compare two implicit-length strings of 8-bit elements and return the index the instruction writes to
 * ECX. The two operands have distinct roles, and getting them the wrong way round is invisible with random data
 * because a match is rare either way - the point of this comment is that the roles were measured against the
 * hardware, not guessed:
 *
 *   - equal any and ranges ask "which elements of the SECOND string occur in (or fall inside a range of)
 *     elements of the first", so the result has one bit per element of the second string.
 *   - equal each walks the register position by position. A position where both strings have ended counts as equal
 *     (two terminators match); a position past only one of them does not; inside the overlap the bytes must be
 *     equal. So an empty string against a non-empty one sets every bit from the longer length upwards.
 *   - equal ordered searches the FIRST string (the needle, whose null bounds it) inside the SECOND string (the
 *     haystack). A match at offset j needs the needle's elements to equal haystack[j..], limited to the bytes that
 *     still fit in the register (16 - j). An empty needle therefore reports a match at every offset.
 *
 * imm8[5:4] then turns that result into IntRes2 - positive, negative, or the same masked to the valid elements.
 * The valid elements are those of the second string for every mode except equal each, which is always fully valid.
 * Masked negative is normally the complement of the positive result intersected with those valid elements. Equal
 * each is the exception: its masked negative is NOT that complement. It keeps the both-ended positions (which the
 * positive result counts as matches) while dropping the equal bytes and the positions where only one string has
 * ended, which is what the hardware does; it was derived from a probe that calls _mm_cmpistri/_mm_cmpistrm over
 * every imm8 and every (length1, length2) pair, and that probe is the regression gate for this function. imm8[6]
 * picks the first or the last set bit as the index.
 *
 * The flags are the instruction's own, not the arithmetic ones: CF is "IntRes2 is non-zero", ZF says the second
 * string contained a null, SF says the first did, OF is IntRes2[0], and AF and PF are cleared.
 *
 * Only the 8-bit element size is implemented: imm8[1:0] = 01 selects the word form, which shares this structure
 * but appears nowhere in these images (every site is the CRT's byte-oriented strchr/strrchr/strspn/strstr), so the
 * lifter turns it into a TODO rather than translating it half-way. */
static inline uint32_t sse_pcmpistri(RECOMP64_FLAGS *c, XMM a, XMM b, unsigned imm)
{
    unsigned res1 = 0, res2, valid, each_past = 0;
    int len1 = 16, len2 = 16, i, j, each = 0, ordered = 0;

    for (i = 0; i < 16; i++) if (a.u8[i] == 0) { len1 = i; break; }
    for (j = 0; j < 16; j++) if (b.u8[j] == 0) { len2 = j; break; }

    switch ((imm >> 2) & 3) {
    case 0:   /* equal any: one result bit per element of the second string */
        valid = (1u << len2) - 1;
        for (j = 0; j < len2; j++)
            for (i = 0; i < len1; i++)
                if (b.u8[j] == a.u8[i]) { res1 |= 1u << j; break; }
        break;
    case 1:   /* ranges: pairs of the first string bound each element of the second */
        valid = (1u << len2) - 1;
        for (j = 0; j < len2; j++)
            for (i = 0; i + 1 < len1; i += 2)
                if (a.u8[i] <= b.u8[j] && b.u8[j] <= a.u8[i + 1]) { res1 |= 1u << j; break; }
        break;
    case 2:   /* equal each: overlap compares bytes, shared "past the end" positions match, mixed ones do not */
    {
        int n = len1 < len2 ? len1 : len2;
        int m = len1 > len2 ? len1 : len2;
        valid = 0xFFFFu;
        each = 1;
        /* The positions from the longer string's end onwards are past BOTH strings, and two terminators count as a
         * match. Masked negative is the one polarity that does not follow from the others: it drops the equal
         * bytes and the positions where only one string has ended, and keeps these both-ended positions. */
        each_past = ~((1u << m) - 1) & 0xFFFFu;
        for (i = 0; i < n; i++)
            if (a.u8[i] == b.u8[i]) res1 |= 1u << i;
        res1 |= each_past;
        break;
    }
    default:  /* equal ordered: the first string searched inside the second */
        ordered = 1;
        valid = (1u << len2) - 1;
        for (j = 0; j < 16; j++) {
            /* The needle elements that this offset can still show are the ones inside the register window, and
             * they must also lie inside the haystack's valid bytes - a match that runs past the haystack's null
             * is not a match. An empty needle matches everywhere. */
            int n = 16 - j;
            if (n > len1) n = len1;
            if (n > 0) {
                if (j + n > len2) continue;
                for (i = 0; i < n; i++) if (b.u8[i + j] != a.u8[i]) break;
                if (i < n) continue;
            }
            res1 |= 1u << j;
        }
        break;
    }

    switch ((imm >> 4) & 3) {
    case 0:  res2 = res1; break;
    case 1:  res2 = ~res1 & 0xFFFFu; break;
    case 2:
        /* An empty needle in equal ordered matches every offset, including those past the haystack's null, so the
         * masked positive is the full result rather than the result limited to the haystack's valid elements. */
        res2 = (ordered && len1 == 0) ? res1 : (res1 & valid);
        break;
    default:
        /* Plain masked negative works for every mode but two special shapes. Equal each keeps its both-ended lanes
         * even though the positive result counts them as matches (so negating it would clear them). Equal ordered
         * with an empty needle has a full positive result, so its masked negative is the complement of the valid
         * elements, not of the result. */
        if (each)              res2 = (((~res1) & ((1u << len2) - 1)) | each_past);
        else if (ordered && len1 == 0) res2 = (~valid) & 0xFFFFu;
        else                   res2 = ~res1 & valid;
        break;
    }

    c->cf = res2 != 0;
    c->zf = len2 != 16;
    c->sf = len1 != 16;
    c->of = res2 & 1u;
    c->af = 0;
    c->pf = 0;
    if (!res2) return 16;
    if (imm & 0x40) { for (i = 15; i >= 0; i--) if (res2 >> i & 1) return (uint32_t)i; }
    else            { for (i = 0; i < 16; i++)   if (res2 >> i & 1) return (uint32_t)i; }
    return 16;
}
#define sse_pcmpistri(c, ...) sse_pcmpistri(RECOMP64_FL(c), __VA_ARGS__)

/* UCOMISS / COMISS / UCOMISD / COMISD: ZF, PF, CF as the hardware sets them; OF, SF, AF cleared. */
static inline void sse_compare_impl(RECOMP64_FLAGS *c, int unordered, int equal, int less)
{
    c->of = 0; c->sf = 0; c->af = 0;
    if (unordered) { c->zf = 1; c->pf = 1; c->cf = 1; return; }
    c->pf = 0;
    c->zf = equal;
    c->cf = less;
}
static inline void sse_compare_fs(RECOMP64_FLAGS *c, float a, float b)
{
    sse_compare_impl(c, a != a || b != b, a == b, a < b);
}
static inline void sse_compare_ds(RECOMP64_FLAGS *c, double a, double b)
{
    sse_compare_impl(c, a != a || b != b, a == b, a < b);
}
#define sse_compare(c, a, b) _Generic((a), float: sse_compare_fs, double: sse_compare_ds)(RECOMP64_FL(c), (a), (b))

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
