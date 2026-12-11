//! Pre-registered Stability Score specification.
//!
//! Per `engineering_proposal.md` §III.2 (Pre-Registration), this
//! struct is committed to the repository as
//! `specs/StabilityScoreSpec_v0_1_0.json` *before* any Stage-4 inference
//! touches real data. The bridge stage hard-errors on spec-version
//! mismatch with the run manifest; any change to a weight or to the
//! rank-normalisation policy invalidates prior Stage-2 outputs and
//! requires a `v0.1.1`/`v0.2.0` bump.
//!
//! Locked Stage-2 weights (`engineering_proposal.md` Part I):
//!
//! | Component                    | Weight |
//! |------------------------------|--------|
//! | EM-gap final-100-step mean   | 0.25   |
//! | GP magnitude time-series mean| 0.25   |
//! | Mode-coverage headline       | 0.25   |
//! | Critic-loss curvature mean   | 0.25   |
//!
//! Rank-normalisation is applied **within (cell)** across the seed
//! population per the proposal (Stage 4 produces per-(cell, seed)
//! diagnostic streams; the score collapses across seeds for one cell).

use serde::{Deserialize, Serialize};

/// Locked Stage-2 spec version. Committed as
/// `specs/StabilityScoreSpec_v0_1_0.json`.
pub const STABILITY_SPEC_VERSION: &str = "v0.1.0";

/// v0.2.0: fixed 500 generator steps per seed, checkpoint every 100
/// generator steps with all four axes at each checkpoint.
pub const STABILITY_SPEC_VERSION_V0_2_0: &str = "v0.2.0";

/// Identifier of the rank-normalisation policy. Bumping this
/// invalidates prior Stage-2 scores and requires a spec-version bump.
pub const RANK_NORMALISATION_POLICY: &str = "within_cell_v1";

/// Per-component weights. The four weights must sum to 1.0 (validated
/// in [`StabilityScoreSpec::validate`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StabilityComponentWeights {
    pub em_gap: f64,
    pub gp_magnitude: f64,
    pub mode_coverage: f64,
    pub curvature: f64,
}

impl Default for StabilityComponentWeights {
    fn default() -> Self {
        Self {
            em_gap: 0.25,
            gp_magnitude: 0.25,
            mode_coverage: 0.25,
            curvature: 0.25,
        }
    }
}

/// Top-level pre-registered specification. The JSON serialisation is
/// the on-disk contract for `specs/StabilityScoreSpec_v0_1_0.json`.
/// Field renames or additions require a version bump.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityScoreSpec {
    pub version: String,
    pub description: String,
    pub weights: StabilityComponentWeights,
    pub rank_normalisation_policy: String,
    /// Per-seed wallclock budget in minutes (default 20).
    pub wallclock_budget_mins: u64,
    /// Fixed generator-step count per seed. 0 = wallclock-bounded run.
    #[serde(default)]
    pub generator_steps: u64,
    /// Critic-step ratio (n_critic). Locked at 5.
    pub n_critic: i64,
    /// Latent dimension. Locked at 128.
    pub latent_dim: i64,
    /// Batch size. Locked at 64.
    pub batch_size: i64,
    /// Adam β1. Locked at 0.0.
    pub adam_beta1: f64,
    /// Adam β2. Locked at 0.9.
    pub adam_beta2: f64,
    /// Learning rate. Locked at 1e-4.
    pub learning_rate: f64,
    /// Gradient-penalty weight λ_GP. Locked at 10.0.
    pub lambda_gp: f64,
    /// Curvature finite-difference δ as a fraction of `||Δθ_G||`.
    /// Locked at 0.1 per Part I.
    pub curvature_delta_fraction: f64,
    /// Mode-coverage sample count per checkpoint. Locked at 10000.
    pub mode_coverage_samples: usize,
    /// VRAM bound for the mode-coverage GPU brute-force tile in bytes
    /// (locked at 2 GiB per E4).
    pub mode_coverage_vram_budget_bytes: u64,
    /// Tile size (rows) for the mode-coverage brute-force. Locked at 1000.
    pub mode_coverage_tile_rows: usize,
    /// Diagnostic chunk size (entries per MessagePack chunk).
    /// Locked at 1000 per R9.2.
    pub diagnostic_chunk_size: usize,
    /// Checkpoint interval in generator steps. Locked at 5000.
    pub checkpoint_every_n_steps: usize,
}

impl StabilityScoreSpec {
    /// Build the canonical v0.1.0 spec. Single source of truth — the
    /// on-disk JSON is written *from* this constructor and must round
    /// trip exactly.
    pub fn v0_1_0() -> Self {
        Self {
            version: STABILITY_SPEC_VERSION.into(),
            description:
                "Stage-2 stability score per engineering_proposal.md Part I. \
                 Components: 0.25 each of EM-gap mean, GP-magnitude mean, \
                 mode-coverage headline, critic-loss curvature mean. \
                 Rank-normalised within (cell) across the seed population. \
                 W-GAN-GP hyperparameters: β1=0, β2=0.9, lr=1e-4, λ_GP=10, \
                 batch=64, latent=128, n_critic=5. Wallclock budget = 20 min/seed."
                    .into(),
            weights: StabilityComponentWeights::default(),
            rank_normalisation_policy: RANK_NORMALISATION_POLICY.into(),
            wallclock_budget_mins: 20,
            generator_steps: 0,
            n_critic: 5,
            latent_dim: 128,
            batch_size: 64,
            adam_beta1: 0.0,
            adam_beta2: 0.9,
            learning_rate: 1e-4,
            lambda_gp: 10.0,
            curvature_delta_fraction: 0.1,
            mode_coverage_samples: 10_000,
            mode_coverage_vram_budget_bytes: 2 * 1024 * 1024 * 1024,
            mode_coverage_tile_rows: 1000,
            diagnostic_chunk_size: 1000,
            checkpoint_every_n_steps: 5000,
        }
    }

    /// v0.2.0: v0.1.0 with `generator_steps = 500` (no wallclock bound)
    /// and `checkpoint_every_n_steps = 100`. GP samples also carry the
    /// mean critic gradient norm `||∇_x̂ D(x̂)||_2` (target 1).
    pub fn v0_2_0() -> Self {
        Self {
            version: STABILITY_SPEC_VERSION_V0_2_0.into(),
            description:
                "Stage-2 stability score. Components: 0.25 each of EM-gap mean, \
                 GP-penalty mean (target 0), mode-coverage headline, critic-loss \
                 curvature mean. Rank-normalised within (cell) across the seed \
                 population. W-GAN-GP hyperparameters: β1=0, β2=0.9, lr=1e-4, \
                 λ_GP=10, batch=64, latent=128, n_critic=5. Fixed 500 generator \
                 steps/seed. Checkpoint (all four axes) every 100 generator steps. \
                 Mean critic gradient norm logged per critic step (target 1)."
                    .into(),
            wallclock_budget_mins: 0,
            generator_steps: 500,
            checkpoint_every_n_steps: 100,
            ..Self::v0_1_0()
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let s = self.weights.em_gap + self.weights.gp_magnitude
            + self.weights.mode_coverage + self.weights.curvature;
        if (s - 1.0).abs() > 1e-9 {
            return Err(format!("weights must sum to 1.0, got {s}"));
        }
        if self.weights.em_gap < 0.0 || self.weights.gp_magnitude < 0.0
            || self.weights.mode_coverage < 0.0 || self.weights.curvature < 0.0 {
            return Err("weights must be non-negative".into());
        }
        if self.n_critic < 1 {
            return Err("n_critic must be >= 1".into());
        }
        if self.latent_dim < 1 || self.batch_size < 1 {
            return Err("latent_dim and batch_size must be >= 1".into());
        }
        if !(self.adam_beta1.is_finite() && self.adam_beta2.is_finite()) {
            return Err("Adam betas must be finite".into());
        }
        if self.learning_rate <= 0.0 || !self.learning_rate.is_finite() {
            return Err("learning_rate must be > 0 and finite".into());
        }
        if self.lambda_gp < 0.0 {
            return Err("lambda_gp must be non-negative".into());
        }
        if !(0.0 < self.curvature_delta_fraction && self.curvature_delta_fraction < 1.0) {
            return Err("curvature_delta_fraction must be in (0, 1)".into());
        }
        if self.mode_coverage_samples == 0 || self.mode_coverage_tile_rows == 0
            || self.diagnostic_chunk_size == 0 || self.checkpoint_every_n_steps == 0 {
            return Err("count-style fields must be > 0".into());
        }
        Ok(())
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v0_2_0_is_v0_1_0_with_500_steps_and_100_step_checkpoints() {
        let a = StabilityScoreSpec::v0_1_0();
        let b = StabilityScoreSpec::v0_2_0();
        b.validate().unwrap();
        assert_eq!(b.version, "v0.2.0");
        assert_eq!(b.checkpoint_every_n_steps, 100);
        assert_eq!(b.generator_steps, 500);
        assert_eq!(b.wallclock_budget_mins, 0);
        assert_eq!(a.lambda_gp, b.lambda_gp);
        assert_eq!(a.batch_size, b.batch_size);
        assert_eq!(a.n_critic, b.n_critic);
    }

    #[test]
    fn v0_1_0_validates() {
        StabilityScoreSpec::v0_1_0().validate().unwrap();
    }

    #[test]
    fn v0_1_0_locked_constants_match_part_i() {
        let s = StabilityScoreSpec::v0_1_0();
        assert_eq!(s.version, "v0.1.0");
        assert_eq!(s.weights.em_gap, 0.25);
        assert_eq!(s.weights.gp_magnitude, 0.25);
        assert_eq!(s.weights.mode_coverage, 0.25);
        assert_eq!(s.weights.curvature, 0.25);
        assert_eq!(s.wallclock_budget_mins, 20);
        assert_eq!(s.generator_steps, 0);
        assert_eq!(s.n_critic, 5);
        assert_eq!(s.latent_dim, 128);
        assert_eq!(s.batch_size, 64);
        assert_eq!(s.adam_beta1, 0.0);
        assert_eq!(s.adam_beta2, 0.9);
        assert_eq!(s.learning_rate, 1e-4);
        assert_eq!(s.lambda_gp, 10.0);
        assert_eq!(s.curvature_delta_fraction, 0.1);
        assert_eq!(s.mode_coverage_samples, 10_000);
        assert_eq!(s.mode_coverage_tile_rows, 1000);
        assert_eq!(s.diagnostic_chunk_size, 1000);
        assert_eq!(s.checkpoint_every_n_steps, 5000);
    }

    #[test]
    fn weights_must_sum_to_one() {
        let mut s = StabilityScoreSpec::v0_1_0();
        s.weights.em_gap = 0.5;
        assert!(s.validate().is_err());
    }

    #[test]
    fn round_trip_through_json() {
        let s = StabilityScoreSpec::v0_1_0();
        let s2 = StabilityScoreSpec::from_json(&s.to_json_pretty().unwrap()).unwrap();
        assert_eq!(s.version, s2.version);
        assert_eq!(s.weights, s2.weights);
        assert_eq!(s.lambda_gp, s2.lambda_gp);
    }

    #[test]
    fn checked_in_json_matches_in_code_spec() {
        // The pre-registered specs/StabilityScoreSpec_v0_1_0.json file
        // is the on-disk pre-registration artifact. It MUST round-trip
        // exactly with `StabilityScoreSpec::v0_1_0()`.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs")
            .join("StabilityScoreSpec_v0_1_0.json");
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("failed to read {}: {e}", path.display())
        });
        let from_file = StabilityScoreSpec::from_json(&raw).expect("parse spec JSON");
        let in_code = StabilityScoreSpec::v0_1_0();
        assert_eq!(from_file.version, in_code.version);
        assert_eq!(from_file.weights, in_code.weights);
        assert_eq!(from_file.rank_normalisation_policy, in_code.rank_normalisation_policy);
        assert_eq!(from_file.wallclock_budget_mins, in_code.wallclock_budget_mins);
        assert_eq!(from_file.n_critic, in_code.n_critic);
        assert_eq!(from_file.latent_dim, in_code.latent_dim);
        assert_eq!(from_file.lambda_gp, in_code.lambda_gp);
        assert_eq!(from_file.diagnostic_chunk_size, in_code.diagnostic_chunk_size);
        from_file.validate().unwrap();
    }
}
