//! Runtime dispatch: pick the best kernel for the host CPU once, at
//! construction.
//!
//! Selection order (x86-64): AVX-512 (BW+VBMI) → AVX2 → SSE4.2 → scalar.
//! On aarch64: NEON → scalar. The scalar fallback is always available.
//!
//! The selected kernel is a plain `fn` pointer stored in the tokenizer; the
//! indirect call is correctly-predicted (always the same target) and costs
//! ~1 cycle vs. a direct call — negligible against the work each kernel does.

use crate::scalar::pretokenize_scalar;
use crate::span::SpanList;
use crate::KernelFn;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    Sse42,
    Avx2,
    Avx512,
    Neon,
    Sve,
}

/// A pretokenization kernel handle: which tier + the function to call.
#[derive(Debug, Clone, Copy)]
pub struct PretokenKernel {
    pub tier: Kernel,
    pub f: KernelFn,
}

impl PretokenKernel {
    #[inline]
    pub fn pretokenize(&self, input: &[u8], llama3: bool) -> SpanList {
        (self.f)(input, llama3)
    }
}

/// Detect the best available kernel on the host. Called once per tokenizer.
pub fn pick_kernel() -> PretokenKernel {
    let (tier, f): (Kernel, KernelFn) = pick();
    PretokenKernel { tier, f }
}

#[cfg(target_arch = "x86_64")]
fn pick() -> (Kernel, KernelFn) {
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        return (Kernel::Avx512, crate::x86::pretokenize_avx512_safe);
    }
    if std::arch::is_x86_feature_detected!("avx2") {
        return (Kernel::Avx2, crate::x86::pretokenize_avx2_safe);
    }
    if std::arch::is_x86_feature_detected!("sse4.2") {
        return (Kernel::Sse42, crate::x86::pretokenize_sse_safe);
    }
    (Kernel::Scalar, pretokenize_scalar)
}

#[cfg(target_arch = "aarch64")]
fn pick() -> (Kernel, KernelFn) {
    if std::arch::is_aarch64_feature_detected!("neon") {
        return (Kernel::Neon, crate::arm::pretokenize_neon_safe);
    }
    (Kernel::Scalar, pretokenize_scalar)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn pick() -> (Kernel, KernelFn) {
    (Kernel::Scalar, pretokenize_scalar)
}
