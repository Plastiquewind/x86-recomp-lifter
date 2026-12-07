/* fprem64_probe.c - differential test of the multi-pass FPREM loop against the real CPU.
 *
 * difftest64 covers one instruction at a time; FPREM can legally stop after a partial reduction (C2 = 1), so that
 * harness restricts itself to exponent gaps below 64. This runs the SAME loop the compiler's inlined fmod runs -
 * fprem / fnstsw ax / test C2 / repeat - on both the real FPU and the model in cpu64.h, and compares the remainder
 * the loop finally lands on. Inputs include the huge exponent gaps, denormals, zeros, infinities and NaNs.
 *
 * Build (from a VS x64 prompt):
 *   ml64 /nologo /c fprem64_probe.asm
 *   cl /nologo /std:c11 /Od /W3 fprem64_probe.c fprem64_probe.obj /Fe:fprem64_probe.exe
 * Or: python difftest64.py --fprem-loop
 */
#include "cpu64.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct {
    double x, y, r;
    uint16_t sw;
    uint16_t pad;
} FPREM_CASE;

extern void run_fprem_loop(FPREM_CASE *c);
extern void run_fprem1_loop(FPREM_CASE *c);

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng64(void)
{
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static double bits_to_double(uint64_t b)
{
    double d;
    memcpy(&d, &b, sizeof d);
    return d;
}

static uint64_t double_to_bits(double d)
{
    uint64_t b;
    memcpy(&b, &d, sizeof b);
    return b;
}

/* Returns 1 on mismatch. The condition-code comparison is skipped when the operation is invalid or the remainder is
 * exactly x: the hardware leaves C0-C3 undefined there, and comparing an undefined bit is not a test. */
static int check(double x, double y, int nearest, const char *tag, uint64_t idx)
{
    FPREM_CASE c;
    memset(&c, 0, sizeof c);
    c.x = x;
    c.y = y;
    if (nearest) run_fprem1_loop(&c);
    else         run_fprem_loop(&c);

    CPU cpu;
    memset(&cpu, 0, sizeof cpu);       /* TOP = 0 */
    cpu.fpu_cw = 0x027F;
    fpu_push(&cpu, y);
    fpu_push(&cpu, x);                 /* st(0) = x, st(1) = y */
    fpu_clear_exceptions(&cpu);
    int guard = 0;
    do {
        fpu_remainder(&cpu, nearest);
    } while ((cpu.fpu_sw & FPU_C2) && ++guard < 100000);

    double r = fpu_st(&cpu, 0);
    uint64_t got = double_to_bits(r), want = double_to_bits(c.r);
    int computed = !(isnan(x) || isnan(y) || isinf(x) || y == 0.0) && !(isinf(y) || x == 0.0);
    uint16_t diff = (uint16_t)((c.sw ^ cpu.fpu_sw) & (FPU_C0 | FPU_C1 | FPU_C3));
    if (got != want || (computed && diff)) {
        printf("  MISMATCH %s #%llu  x=%016llx y=%016llx  native r=%016llx sw=%04x"
               "  model r=%016llx sw=%04x\n",
               tag, (unsigned long long)idx,
               (unsigned long long)double_to_bits(x), (unsigned long long)double_to_bits(y),
               (unsigned long long)want, c.sw, (unsigned long long)got, cpu.fpu_sw);
        return 1;
    }
    return 0;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    static const uint64_t edge_x[] = {
        0x0000000000000000ull, 0x8000000000000000ull,     /* +0 -0 */
        0x3FF0000000000000ull, 0xBFF0000000000000ull,     /* 1 -1 */
        0x7FF0000000000000ull, 0xFFF0000000000000ull,     /* +inf -inf */
        0x7FF8000000000000ull, 0xFFF8000000000000ull,     /* qnan */
        0x0000000000000001ull, 0x800FFFFFFFFFFFFFull,     /* denormals */
        0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,     /* +-DBL_MAX */
        0x0010000000000000ull, 0x000FFFFFFFFFFFFFull,
    };
    static const uint64_t edge_y[] = {
        0x0000000000000000ull, 0x3FF0000000000000ull, 0xBFF0000000000000ull,
        0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF8000000000000ull,
        0x0000000000000001ull, 0x7FEFFFFFFFFFFFFFull,
        0x0000000000000000ull, 0x4000000000000000ull,
    };

    int fails = 0, cases = 0;
    for (int nearest = 0; nearest <= 1; nearest++) {
        const char *tag = nearest ? "fprem1" : "fprem";
        for (size_t i = 0; i < sizeof edge_x / sizeof edge_x[0]; i++)
            for (size_t j = 0; j < sizeof edge_y / sizeof edge_y[0]; j++) {
                cases++;
                fails += check(bits_to_double(edge_x[i]), bits_to_double(edge_y[j]), nearest, tag,
                                (uint64_t)(i * 100 + j));
                if (fails >= 20) break;
            }
        /* Random bit patterns are the interesting case: two independent exponents usually differ by far more than
         * 64, which is exactly the multi-pass path a single-instruction test cannot reach. */
        for (uint64_t i = 0; i < 400000 && fails < 20; i++) {
            cases++;
            fails += check(bits_to_double(rng64()), bits_to_double(rng64()), nearest, tag, i);
        }
    }
    printf("\nfprem64_probe: %d cases, %d failures\n", cases, fails);
    return fails ? 1 : 0;
}
