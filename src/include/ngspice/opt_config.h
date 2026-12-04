/*
 * Compile-time feature flags separating portable general optimizations from
 * AMD Zen 4 / AVX-512 specific SIMD optimizations for easier cross-platform porting.
 *
 * Flags:
 *   NGSPICE_OPT_GENERAL (0 or 1, default 1):
 *       Portable C99 / OpenMP algorithmic & data-structure optimizations
 *       (no ISA-specific intrinsics; portable to x86-64, ARM64, RISC-V, etc.):
 *       - O(1) INPgetModBin hash index & zero-malloc scan_net_tok
 *       - Explicit PDK precompiler (--precompile / precompile / .uselib)
 *       - Unified KLU TLS parallel load, pre-baked RES, flat CAP & fast CAPtrunc
 *       - KLU refactor lazy scatter map, branchless scaling, alias-free 4x unroll
 *       - Sparse slab-linear spClear & spFactor Mult != 0 zero-skip
 *       - CKTterr precomputed weights, NIconvTest CKTnodeIsVolt cache, OldCKTstate0 guard
 *       - BSIM4v5/v6 scalar fast-path, direct 1t stamping, OMP 1t guard
 *
 *   NGSPICE_OPT_ZEN4 (0 or 1, default 1 iff __AVX512F__ && __GNUC__, else 0):
 *       AMD Zen 4 / AVX-512 specific SIMD kernels & hardware intrinsics:
 *       - 8-wide AVX-512 SoA BSIM4v5 & BSIM4v6 evaluator
 *       - Inline Zen 4 vrndscalepd/vscalefpd/vgetexppd/vgetmantpd exp & log
 *       - 8-wide AVX-512 voltage limiting (fetlim/limvds/pnjlim), convTest, trunc
 *       - Two-level stationary-voltage BSIM4 block cache with Taylor charge sync
 *
 *   NGSPICE_OPT_APPLE (0 or 1, default 1 iff __aarch64__ && __ARM_NEON, else 0):
 *       Base Apple Silicon / ARM64 NEON optimizations (M1 and later):
 *       - 4-wide (2x float64x2_t) 3-phase NEON BSIM4v5/v6 evaluator
 *       - NEON NIconvTest, NEON KLU SpTRSV, cntvct_el0 timer
 *
 *   NGSPICE_OPT_APPLE_SME2 (0 or 1, default auto):
 *       Apple Silicon ARMv9.2+ SME2 FMOPA optimizations (M4 / M5 / M6+):
 *       - Blocked dense/semi-dense trailing Schur-complement KLU refactor (FP64)
 *       Auto-enabled iff NGSPICE_OPT_APPLE && __APPLE__ && __ARM_FEATURE_SME2
 *       && __ARM_FEATURE_LOCALLY_STREAMING; always 0 on M1/M2/M3 or when disabled.
 *
 *   NGSPICE_OPT_APPLE_M5 (0 or 1, default auto):
 *       Apple M5+ ISA extensions & optimizations (requires NGSPICE_OPT_APPLE_SME2;
 *       also honors -DAPPLE_OPT_M5=0/1). Disabled on M1-M3 or via --disable-opt-apple-m5.
 *
 *   NGSPICE_OPT_APPLE_M6 (0 or 1, default auto):
 *       Apple M6+ ISA extensions & micro-architectural optimizations (requires
 *       NGSPICE_OPT_APPLE_M5; also honors -DAPPLE_OPT_M6=0/1). Disabled on M1-M5
 *       or via --disable-opt-apple-m6.
 *
 * Control via ./configure:
 *   --enable-opt-general    / --disable-opt-general
 *   --enable-opt-zen4       / --disable-opt-zen4
 *   --enable-opt-apple      / --disable-opt-apple
 *   --enable-opt-apple-sme2 / --disable-opt-apple-sme2
 *   --enable-opt-apple-m5   / --disable-opt-apple-m5
 *   --enable-opt-apple-m6   / --disable-opt-apple-m6
 * or override at compile time via CFLAGS:
 *   CFLAGS="-DNGSPICE_OPT_GENERAL=1 -DNGSPICE_OPT_APPLE=1 -DNGSPICE_OPT_APPLE_SME2=0 -DNGSPICE_OPT_APPLE_M5=0 -DNGSPICE_OPT_APPLE_M6=0"
 */
#ifndef NGSPICE_OPT_CONFIG_H
#define NGSPICE_OPT_CONFIG_H

#ifndef NGSPICE_OPT_GENERAL
#  ifdef CONFIG_OPT_GENERAL
#    define NGSPICE_OPT_GENERAL CONFIG_OPT_GENERAL
#  else
#    define NGSPICE_OPT_GENERAL 1
#  endif
#endif

#ifndef NGSPICE_OPT_ZEN4
#  ifdef CONFIG_OPT_ZEN4
#    define NGSPICE_OPT_ZEN4 CONFIG_OPT_ZEN4
#  elif defined(__AVX512F__) && defined(__GNUC__)
#    define NGSPICE_OPT_ZEN4 1
#  else
#    define NGSPICE_OPT_ZEN4 0
#  endif
#endif

/* Safety: Zen 4 AVX-512 kernels require AVX-512F compiler support */
#if NGSPICE_OPT_ZEN4 && !(defined(__AVX512F__) && defined(__GNUC__))
#  undef NGSPICE_OPT_ZEN4
#  define NGSPICE_OPT_ZEN4 0
#endif

#ifndef NGSPICE_OPT_APPLE
#  ifdef CONFIG_OPT_APPLE
#    define NGSPICE_OPT_APPLE CONFIG_OPT_APPLE
#  elif defined(__aarch64__) && defined(__ARM_NEON)
#    define NGSPICE_OPT_APPLE 1
#  else
#    define NGSPICE_OPT_APPLE 0
#  endif
#endif

/* Safety: Apple Silicon / ARM64 NEON kernels require AArch64 NEON support */
#if NGSPICE_OPT_APPLE && !(defined(__aarch64__) && defined(__ARM_NEON))
#  undef NGSPICE_OPT_APPLE
#  define NGSPICE_OPT_APPLE 0
#endif

/* Apple Silicon ARMv9.2+ SME2 FMOPA optimizations (M4 / M5 / M6+) */
#ifndef NGSPICE_OPT_APPLE_SME2
#  ifdef APPLE_OPT_SME2
#    define NGSPICE_OPT_APPLE_SME2 APPLE_OPT_SME2
#  elif defined(CONFIG_OPT_APPLE_SME2)
#    define NGSPICE_OPT_APPLE_SME2 CONFIG_OPT_APPLE_SME2
#  elif NGSPICE_OPT_APPLE && defined(__APPLE__) && defined(__ARM_FEATURE_SME2) && defined(__ARM_FEATURE_LOCALLY_STREAMING)
#    define NGSPICE_OPT_APPLE_SME2 1
#  else
#    define NGSPICE_OPT_APPLE_SME2 0
#  endif
#endif

/* Safety: SME2 kernels require Apple Silicon + compiler SME2 / locally-streaming support */
#if NGSPICE_OPT_APPLE_SME2 && !(NGSPICE_OPT_APPLE && defined(__APPLE__) && defined(__ARM_FEATURE_SME2) && defined(__ARM_FEATURE_LOCALLY_STREAMING))
#  undef NGSPICE_OPT_APPLE_SME2
#  define NGSPICE_OPT_APPLE_SME2 0
#endif

/* Apple Silicon M5+ ISA optimizations */
#ifndef NGSPICE_OPT_APPLE_M5
#  ifdef APPLE_OPT_M5
#    define NGSPICE_OPT_APPLE_M5 APPLE_OPT_M5
#  elif defined(CONFIG_OPT_APPLE_M5)
#    define NGSPICE_OPT_APPLE_M5 CONFIG_OPT_APPLE_M5
#  else
#    define NGSPICE_OPT_APPLE_M5 NGSPICE_OPT_APPLE_SME2
#  endif
#endif

#if NGSPICE_OPT_APPLE_M5 && !NGSPICE_OPT_APPLE_SME2
#  undef NGSPICE_OPT_APPLE_M5
#  define NGSPICE_OPT_APPLE_M5 0
#endif

/* Apple Silicon M6+ ISA & micro-architectural optimizations */
#ifndef NGSPICE_OPT_APPLE_M6
#  ifdef APPLE_OPT_M6
#    define NGSPICE_OPT_APPLE_M6 APPLE_OPT_M6
#  elif defined(CONFIG_OPT_APPLE_M6)
#    define NGSPICE_OPT_APPLE_M6 CONFIG_OPT_APPLE_M6
#  else
#    define NGSPICE_OPT_APPLE_M6 NGSPICE_OPT_APPLE_M5
#  endif
#endif

#if NGSPICE_OPT_APPLE_M6 && !NGSPICE_OPT_APPLE_M5
#  undef NGSPICE_OPT_APPLE_M6
#  define NGSPICE_OPT_APPLE_M6 0
#endif

#define NGSPICE_OPT_BSIM4_SIMD (NGSPICE_OPT_ZEN4 || NGSPICE_OPT_APPLE)

#endif /* NGSPICE_OPT_CONFIG_H */
