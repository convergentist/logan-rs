//! `logan-rs` — W-GAN-GP for the HFT-RP-WGAN pipeline (NeurIPS 2026 Stage 4).
//!
//! Per `engineering_proposal.md` Part I, this crate hardens the existing
//! W-GAN-GP training loop into a reproducible, wallclock-bounded
//! pipeline with four-axis diagnostics:
//!
//! - **Determinism**: see [`determinism::seed_all`] — calls
//!   `tch::manual_seed`, `tch::Cuda::manual_seed_all`, and toggles the
//!   cuDNN deterministic flag.
//! - **Wallclock-bounded loop**: see [`train::train_wallclock`] — replaces
//!   the legacy `for epoch in 0..` loop with `while wallclock_remaining()`.
//! - **NaN handling**: see [`train::FailureRecord`] — emits a `failure.json`
//!   if the first 1000 critic steps produce NaN, then terminates cleanly.
//! - **Four-axis diagnostics**: see [`diagnostics`] — EM-gap, GP magnitude,
//!   mode coverage at 5k checkpoints, critic-loss curvature.
//! - **DP-tensor data path**: see [`dataset::load_dp_tensors`] — reads the
//!   msgpack-encoded normalized tensors written by `tarel run-stage-one
//!   --produce-dp-rp`. Legacy PNG path stays behind the `--legacy-png`
//!   flag at the CLI.
//! - **Per-5k-step checkpointing**: see [`checkpoint`].
//! - **Pre-registered StabilityScoreSpec**: see [`spec`] +
//!   `specs/StabilityScoreSpec_v0_1_0.json`.
//! - **Direct-Rust generator inference**: see
//!   [`model::Generator::sample`].
//!
//! ## Library entry point for tarel orchestration
//!
//! `tarel run-stage-two` calls into [`train::train_one_seed`] directly
//! (no subprocess), passing a [`train::TrainOpts`] that pins the
//! per-(cell, seed) experiment seed, the wallclock budget, the data
//! path, and the run-output directory.

pub mod checkpoint;
pub mod dataset;
pub mod device;
pub mod determinism;
pub mod diagnostics;
pub mod export;
pub mod model;
pub mod score;
pub mod spec;
pub mod train;

pub use determinism::{seed_all, DeterminismError};
pub use diagnostics::{
    DiagnosticEvent, DiagnosticStream, EmGapSample, GpSample, ModeCoverageCheckpoint,
    CurvatureCheckpoint,
};
pub use score::{StabilityScore, compute_stability_score};
pub use spec::{StabilityScoreSpec, StabilityComponentWeights};
pub use train::{train_one_seed, train_wallclock, FailureRecord, TrainOpts, TrainOutcome, WganConfig};
