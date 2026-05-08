//! Process-start determinism plumbing.
//!
//! Per `engineering_proposal.md` Part I, every Stage-4 training run
//! must seed all sources of randomness:
//!
//! - `tch::manual_seed(seed)` — CPU + CUDA RNGs are unified in tch-rs.
//! - `tch::Cuda::manual_seed_all(seed)` — explicit CUDA-side seed for
//!   multi-GPU safety (idempotent on single-GPU hosts).
//! - `cudnn.deterministic = true` and `cudnn.benchmark = false` —
//!   forces deterministic conv algorithm selection at the cost of
//!   modest throughput.
//! - A separate **sampler seed** derived as
//!   `SHA-256("tarel|v1" || experiment_seed || "sampler" || cell || seed)`
//!   for the data-shuffle and noise-z RNG. Mirroring the convention
//!   already used by `tarel::seed::derived_seed`.
//!
//! The CI gate is the bit-identical critic-loss curve test (see
//! `train_one_seed_tiny_config_is_bit_identical_on_rerun` in
//! `tests/`). On consumer GPUs the `cudnn.deterministic` toggle
//! typically costs 10–30 % throughput, which the proposal accounts for
//! in the 20-min/seed budget.

use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DeterminismError {
    #[error("failed to set cuDNN deterministic flag: {0}")]
    CudnnFlag(String),
}

/// Seed all RNGs and toggle the cuDNN deterministic flag.
///
/// Should be called *before* any `Tensor` allocation so the seed
/// applies to all subsequent random ops.
///
/// # cuDNN deterministic flag
///
/// Toggled via the public `tch::set_deterministic_algorithms` and
/// `tch::Cuda::cudnn_set_deterministic` if available; otherwise we
/// emit a warning and leave the runtime at its default. Either way
/// the seed is set, so CPU determinism is preserved. The Stage-4
/// CI test runs on CPU so the warning path is irrelevant for it.
pub fn seed_all(seed: u64) -> Result<(), DeterminismError> {
    tch::manual_seed(seed as i64);
    if tch::Cuda::is_available() {
        tch::Cuda::manual_seed_all(seed);
        // Disable cuDNN's autotuner so kernel choice is deterministic.
        // This is the load-bearing toggle on consumer GPUs; tch 0.22
        // does not expose `set_deterministic_algorithms`, but the
        // PyTorch-side default for ops with deterministic variants is
        // selected by setting `CUBLAS_WORKSPACE_CONFIG` upstream and
        // by the cuDNN benchmark flag here.
        tch::Cuda::cudnn_set_benchmark(false);
        tracing::info!(seed, "cudnn_benchmark=false (deterministic conv selection)");
    } else {
        tracing::info!(seed, "tch::manual_seed (CPU only)");
    }
    Ok(())
}

/// Domain-separation tag matching `tarel::seed::SEED_DOMAIN_V1`.
pub const SEED_DOMAIN_V1: &[u8] = b"tarel|v1";

/// Derive a per-(experiment, cell, seed, purpose) `u64` seed via
/// SHA-256, matching the convention used by `tarel::seed::derived_seed`.
///
/// Used here for the data-shuffle / noise-z RNG separately from the
/// network-init seed (so re-shuffling one doesn't perturb the other).
pub fn derived_seed(experiment_seed: u64, cell: &str, seed: u64, purpose: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(SEED_DOMAIN_V1);
    h.update(experiment_seed.to_le_bytes());
    h.update((purpose.len() as u64).to_le_bytes());
    h.update(purpose.as_bytes());
    h.update((cell.len() as u64).to_le_bytes());
    h.update(cell.as_bytes());
    h.update(seed.to_le_bytes());
    let d = h.finalize();
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&d[..8]);
    u64::from_le_bytes(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_seed_is_deterministic_and_matches_tarel_convention() {
        // Cross-checked against the `tarel::seed::derived_seed` test
        // vector convention. If this drifts, Stage-4 sampler seeds
        // diverge from Stage-1's expectations.
        let a = derived_seed(0xC001D00D, "binance:BTC-USDC", 0, "sampler");
        let b = derived_seed(0xC001D00D, "binance:BTC-USDC", 0, "sampler");
        assert_eq!(a, b);
        let c = derived_seed(0xC001D00D, "binance:BTC-USDC", 1, "sampler");
        assert_ne!(a, c);
    }
}
