; fprem64_probe.asm - the hardware half of the FPREM loop probe.
;
; A single-instruction comparison cannot check a multi-pass FPREM: the silicon legally stops after one partial
; reduction with C2 = 1, while the model returns the whole remainder at once. The game never sees that intermediate
; state - it loops on C2 - so the thing to compare is the value the loop lands on. This runs the same loop the
; compiler's inlined fmod runs, on the real FPU.
;
; void run_fprem_loop(FPREM_CASE *c);    struct { double x, y, r; uint16_t sw; uint16_t pad; }
; void run_fprem1_loop(FPREM_CASE *c);

OPTION CASEMAP:NONE

.DATA
        ALIGN 16
fprem_cw    WORD 027Fh              ; extended precision, all exceptions masked, round to nearest

.CODE

PUBLIC run_fprem_loop
PUBLIC run_fprem1_loop

run_fprem_loop PROC
        fninit
        fldcw   WORD PTR [fprem_cw]
        fld     QWORD PTR [rcx + 8]         ; st(1) = y
        fld     QWORD PTR [rcx + 0]         ; st(0) = x
        fnclex
fprem_again:
        fprem
        fnstsw  ax
        test    ax, 0400h                   ; C2: partial remainder, loop
        jnz     fprem_again
        fnstsw  WORD PTR [rcx + 24]         ; condition codes, before FSTP moves TOP
        fstp    QWORD PTR [rcx + 16]        ; st(0) = remainder
        fstp    st(0)                       ; discard y
        fninit
        ret
run_fprem_loop ENDP

run_fprem1_loop PROC
        fninit
        fldcw   WORD PTR [fprem_cw]
        fld     QWORD PTR [rcx + 8]
        fld     QWORD PTR [rcx + 0]
        fnclex
fprem1_again:
        fprem1
        fnstsw  ax
        test    ax, 0400h
        jnz     fprem1_again
        fnstsw  WORD PTR [rcx + 24]
        fstp    QWORD PTR [rcx + 16]
        fstp    st(0)
        fninit
        ret
run_fprem1_loop ENDP

END
