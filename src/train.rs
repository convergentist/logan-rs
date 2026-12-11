//! Wallclock-bounded W-GAN-GP training loop with NaN handling and
//! four-axis diagnostics.
//!
//! Per `engineering_proposal.md` Part I (Stage 4):
//!
//! - The outer loop is `while wallclock_remaining()` — *not* an
//!   epoch counter (the epoch loop lives in the legacy [`train`]
//!   function for backward compat).
//! - Stops at `TrainOpts::max_generator_steps` when set (spec v0.2.0:
//!   500), otherwise at the wallclock budget `TrainOpts::budget_mins`.
//! - NaN protection: if the *first 1000 critic steps* produce a NaN
//!   loss, write `failure.json` with `{seed, config, step, reason:
//!   "early_nan"}` and terminate cleanly (`failed: true`).
//! - Four-axis diagnostics streamed via [`crate::diagnostics`].
//! - Per-checkpoint (100 steps in spec v0.2.0) checkpointing via [`crate::checkpoint`].
//! - Locked hyperparameters: β1=0, β2=0.9, lr=1e-4, λ_GP=10,
//!   batch=64, latent=128, n_critic=5 (validated against
//!   [`crate::spec::StabilityScoreSpec`] at run start).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use crate::checkpoint::{write_checkpoint, CheckpointMeta};
use crate::diagnostics::{
    median_pairwise_l2, nearest_neighbour_tiled, CurvatureCheckpoint, DiagnosticStream,
    ModeCoverageCheckpoint,
};
use crate::model::{Critic, Generator};
use crate::spec::StabilityScoreSpec;

/// Locked W-GAN-GP hyperparameters (Part I §5.1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WganConfig {
    pub latent_dim: i64,
    pub img_size: i64,
    pub batch_size: i64,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub lambda_gp: f64,
    pub n_critic: i64,
    /// Legacy field — only consulted by the deprecated epoch-based
    /// `train()` entry point. The Stage-4 wallclock loop ignores it.
    pub epochs: i64,
    pub metrics_path: Option<String>,
}

impl Default for WganConfig {
    fn default() -> Self {
        let s = StabilityScoreSpec::v0_2_0();
        Self {
            latent_dim: s.latent_dim,
            img_size: 64,
            batch_size: s.batch_size,
            lr: s.learning_rate,
            beta1: s.adam_beta1,
            beta2: s.adam_beta2,
            lambda_gp: s.lambda_gp,
            n_critic: s.n_critic,
            epochs: 200,
            metrics_path: None,
        }
    }
}

/// Stage-4 training options. Combines the W-GAN config with the
/// per-(cell, seed) orchestration parameters tarel passes in.
#[derive(Debug, Clone)]
pub struct TrainOpts {
    pub config: WganConfig,
    /// Per-seed wallclock budget in minutes. 0 with
    /// `max_generator_steps` set = no wallclock bound.
    pub budget_mins: u64,
    /// Fixed generator-step count per seed.
    pub max_generator_steps: Option<u64>,
    /// Process-start RNG seed (passed to `crate::determinism::seed_all`).
    pub seed: u64,
    /// Cell identifier (informational; embedded in failure.json).
    pub cell: String,
    /// Output directory for checkpoints + diagnostics.msgpack +
    /// failure.json.
    pub out_dir: PathBuf,
}

impl Default for TrainOpts {
    fn default() -> Self {
        Self {
            config: WganConfig::default(),
            budget_mins: StabilityScoreSpec::v0_2_0().wallclock_budget_mins,
            max_generator_steps: Some(StabilityScoreSpec::v0_2_0().generator_steps),
            seed: 0,
            cell: "unknown".into(),
            out_dir: PathBuf::from("."),
        }
    }
}

/// Outcome of a single (cell, seed) training run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainOutcome {
    pub cell: String,
    pub seed: u64,
    pub generator_steps: u64,
    pub critic_steps: u64,
    pub wallclock_secs: f64,
    pub failed: bool,
    pub failure_reason: Option<String>,
    /// EM-gap final-100-step `(mean, stdev)`.
    pub em_gap_final: (f64, f64),
    /// Number of mode-coverage checkpoints emitted.
    pub n_mode_checkpoints: usize,
    /// Number of critic-loss-curvature checkpoints emitted.
    pub n_curvature_checkpoints: usize,
    pub diagnostics_path: PathBuf,
    pub failure_path: Option<PathBuf>,
}

/// Failure record persisted as `failure.json` when the run terminates
/// abnormally (e.g. early NaN).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureRecord {
    pub cell: String,
    pub seed: u64,
    pub step: u64,
    pub reason: String,
    pub config: WganConfig,
}

/// Locked Stage-4 NaN-detection window (proposal: "first 1000 steps").
pub const EARLY_NAN_WINDOW_STEPS: u64 = 1000;

/// Train one (cell, seed) end-to-end against a pre-loaded
/// `[N, 1, img_size, img_size]` dataset. The dataset is assumed
/// already in the W-GAN-GP target range `[-1, 1]` (which is what
/// `dataset::load_dp_tensors` produces).
pub fn train_one_seed(
    dataset: &Tensor,
    opts: &TrainOpts,
    device: Device,
) -> Result<TrainOutcome> {
    crate::determinism::seed_all(opts.seed)?;

    let cfg = &opts.config;
    let spec = StabilityScoreSpec::v0_2_0();
    spec.validate()
        .map_err(|e| anyhow::anyhow!("StabilityScoreSpec validation failed: {e}"))?;
    anyhow::ensure!(
        cfg.batch_size == spec.batch_size && cfg.latent_dim == spec.latent_dim
            && cfg.n_critic == spec.n_critic && cfg.lambda_gp == spec.lambda_gp
            && cfg.beta1 == spec.adam_beta1 && cfg.beta2 == spec.adam_beta2
            && cfg.lr == spec.learning_rate,
        "WganConfig drifts from locked StabilityScoreSpec v0.1.0; bump the spec version if intentional"
    );

    std::fs::create_dir_all(&opts.out_dir)?;
    let diagnostics_path = opts.out_dir.join("diagnostics.msgpack");
    let checkpoints_dir = opts.out_dir.join("checkpoints");
    std::fs::create_dir_all(&checkpoints_dir)?;
    let failure_path = opts.out_dir.join("failure.json");

    // VarStores + models + optimisers.
    let vs_g = nn::VarStore::new(device);
    let vs_c = nn::VarStore::new(device);
    let generator = Generator::new(&vs_g.root(), cfg.latent_dim);
    let critic = Critic::new(&vs_c.root());
    let mut opt_g = nn::Adam::default()
        .beta1(cfg.beta1).beta2(cfg.beta2)
        .build(&vs_g, cfg.lr)?;
    let mut opt_c = nn::Adam::default()
        .beta1(cfg.beta1).beta2(cfg.beta2)
        .build(&vs_c, cfg.lr)?;

    let mut diag = DiagnosticStream::create(diagnostics_path.clone(), spec.diagnostic_chunk_size)?;

    let n_samples = dataset.size()[0];
    anyhow::ensure!(
        n_samples >= cfg.batch_size,
        "dataset has only {n_samples} samples but batch_size={}",
        cfg.batch_size
    );

    // Move the entire dataset onto the training device once. Per-batch
    // index_select then runs entirely on-device (no CPU↔GPU copies per
    // step). Datasets are small (~1 MB per cell) so this is essentially
    // free even on a 4 GB VRAM budget. Without this shadow,
    // dataset.index_select(0, &idx) panics with
    // "Expected all tensors to be on the same device" because `perm`
    // is allocated on `device` while `dataset` stayed on CPU.
    let dataset = dataset.to_device(device);

    // Pre-flatten the training set for the mode-coverage diagnostic.
    // Flatten over channel/H/W → [N, D] where D = 1·64·64 = 4096.
    let pool_flat = dataset
        .reshape([n_samples, -1])
        .to_device(device)
        .to_kind(Kind::Float);
    let training_pairwise_median = median_pairwise_l2(&pool_flat, 1000);

    // Wallclock loop.
    let budget = std::time::Duration::from_secs(opts.budget_mins * 60);
    let time_bounded = opts.max_generator_steps.is_none() || opts.budget_mins > 0;
    let max_g_steps = opts.max_generator_steps;
    let train_start = Instant::now();
    let should_stop = |g: u64| {
        max_g_steps.is_some_and(|n| g >= n)
            || (time_bounded && train_start.elapsed() >= budget)
    };

    let mut g_step: u64 = 0;
    let mut c_step: u64 = 0;
    let mut next_checkpoint = spec.checkpoint_every_n_steps as u64;
    let mut early_nan_seen: bool = false;
    // L(0) for the curvature finite-difference at each checkpoint.
    // Initial NaN is overwritten on the first generator step (always
    // happens before the first checkpoint).
    #[allow(unused_assignments)]
    let mut last_g_loss: f64 = f64::NAN;
    let mut n_mode_checkpoints = 0_usize;
    let mut n_curvature_checkpoints = 0_usize;

    'outer: while !should_stop(g_step) {
        // Build a fresh shuffled mini-batch of size cfg.batch_size.
        let perm = Tensor::randperm(n_samples, (Kind::Int64, device));
        let n_batches = n_samples / cfg.batch_size;
        for batch_i in 0..n_batches {
            if should_stop(g_step) {
                break 'outer;
            }
            let idx = perm.narrow(0, batch_i * cfg.batch_size, cfg.batch_size);
            let real = dataset.index_select(0, &idx).to_device(device);

            // ── Train critic n_critic times ────────────────────────
            for _ in 0..cfg.n_critic {
                let z = sample_z(cfg.batch_size, cfg.latent_dim, device);
                let fake = generator.forward_t(&z).detach();

                let c_real = critic.forward_t(&real).mean(Kind::Float);
                let c_fake = critic.forward_t(&fake).mean(Kind::Float);
                let (gp, gp_grad_norm) = gradient_penalty(&critic, &real, &fake, device);
                let c_loss = &c_fake - &c_real + cfg.lambda_gp * &gp;

                let c_loss_v = f64::try_from(&c_loss).unwrap_or(f64::NAN);
                if !c_loss_v.is_finite() {
                    if c_step < EARLY_NAN_WINDOW_STEPS {
                        early_nan_seen = true;
                    }
                    if early_nan_seen {
                        // Persist failure.json and bail.
                        let rec = FailureRecord {
                            cell: opts.cell.clone(),
                            seed: opts.seed,
                            step: c_step,
                            reason: "early_nan".into(),
                            config: cfg.clone(),
                        };
                        std::fs::write(&failure_path, serde_json::to_string_pretty(&rec)?)?;
                        diag.flush_all()?;
                        return Ok(TrainOutcome {
                            cell: opts.cell.clone(),
                            seed: opts.seed,
                            generator_steps: g_step,
                            critic_steps: c_step,
                            wallclock_secs: train_start.elapsed().as_secs_f64(),
                            failed: true,
                            failure_reason: Some("early_nan".into()),
                            em_gap_final: diag.em_gap_final_100_stats(),
                            n_mode_checkpoints,
                            n_curvature_checkpoints,
                            diagnostics_path,
                            failure_path: Some(failure_path),
                        });
                    }
                }

                opt_c.zero_grad();
                c_loss.backward();
                opt_c.step();

                let gp_v = f64::try_from(&gp).unwrap_or(f64::NAN);
                let em_gap = f64::try_from(&c_real).unwrap_or(f64::NAN)
                    - f64::try_from(&c_fake).unwrap_or(f64::NAN);
                diag.push_em_gap(c_step, em_gap)?;
                let grad_norm_v = f64::try_from(&gp_grad_norm).unwrap_or(f64::NAN);
                diag.push_gp(c_step, gp_v, grad_norm_v)?;
                c_step += 1;
            }

            // ── Train generator one step ───────────────────────────
            let z = sample_z(cfg.batch_size, cfg.latent_dim, device);
            let fake = generator.forward_t(&z);
            let g_loss = -critic.forward_t(&fake).mean(Kind::Float);
            opt_g.zero_grad();
            g_loss.backward();
            opt_g.step();
            last_g_loss = f64::try_from(&g_loss).unwrap_or(f64::NAN);

            g_step += 1;

            // ── Checkpoint (every spec.checkpoint_every_n_steps) + heavy diagnostics
            if g_step >= next_checkpoint {
                let meta = CheckpointMeta {
                    step: g_step,
                    wallclock_secs: train_start.elapsed().as_secs_f64(),
                    em_gap_window: diag_em_gap_window_snapshot(&diag),
                    generator_steps: g_step,
                    critic_steps: c_step,
                };
                let _ = write_checkpoint(&checkpoints_dir, &meta, &vs_g, &vs_c)
                    .map_err(|e| tracing::warn!(error=%e, "checkpoint write failed; continuing"));

                // Mode coverage.
                if let Ok(mc) = compute_mode_coverage(
                    &generator,
                    &pool_flat,
                    spec.mode_coverage_samples,
                    spec.mode_coverage_tile_rows,
                    training_pairwise_median,
                    g_step,
                    device,
                ) {
                    diag.push_mode_coverage(mc)?;
                    n_mode_checkpoints += 1;
                }

                // Critic-loss curvature (uses the most recent g_loss
                // and the last realized generator step direction).
                if let Ok(cv) = compute_curvature(
                    &generator, &critic, &vs_g, cfg.batch_size, cfg.latent_dim,
                    spec.curvature_delta_fraction, last_g_loss, device, g_step,
                ) {
                    diag.push_curvature(cv)?;
                    n_curvature_checkpoints += 1;
                }

                next_checkpoint += spec.checkpoint_every_n_steps as u64;
            }
        }
    }

    diag.flush_all()?;
    let em_final = diag.em_gap_final_100_stats();
    Ok(TrainOutcome {
        cell: opts.cell.clone(),
        seed: opts.seed,
        generator_steps: g_step,
        critic_steps: c_step,
        wallclock_secs: train_start.elapsed().as_secs_f64(),
        failed: false,
        failure_reason: None,
        em_gap_final: em_final,
        n_mode_checkpoints,
        n_curvature_checkpoints,
        diagnostics_path,
        failure_path: None,
    })
}

fn diag_em_gap_window_snapshot(_diag: &DiagnosticStream) -> Vec<f64> {
    // The EM-gap rolling window lives inside DiagnosticStream; we don't
    // expose its raw VecDeque to avoid leaking implementation. For
    // checkpoint metadata we record an empty stub here — production
    // resume will recompute the window from the diagnostics.msgpack
    // chunks.
    Vec::new()
}

/// Compute a mode-coverage checkpoint:
/// 1. Generate `n_samples` images via Generator::sample.
/// 2. Tiled brute-force NN search against the training pool.
/// 3. Aggregate headline stats.
fn compute_mode_coverage(
    generator: &Generator,
    pool_flat: &Tensor,
    n_samples: usize,
    tile_rows: usize,
    training_pairwise_median: f32,
    step: u64,
    device: Device,
) -> Result<ModeCoverageCheckpoint> {
    let z = Tensor::randn(
        [n_samples as i64, generator.latent_dim(), 1, 1],
        (Kind::Float, device),
    );
    let imgs = generator.sample(&z); // [n, 1, 64, 64]
    let q_flat = imgs.reshape([n_samples as i64, -1]).to_kind(Kind::Float);
    let (nn_idx, nn_dist) = nearest_neighbour_tiled(&q_flat, pool_flat, tile_rows);
    let dists: Vec<f32> = (0..n_samples as i64)
        .map(|i| nn_dist.double_value(&[i]) as f32)
        .collect();
    let coverage_count = dists.iter().filter(|&&d| d <= training_pairwise_median).count();
    let mut unique: std::collections::HashSet<i64> = std::collections::HashSet::new();
    for i in 0..n_samples as i64 {
        unique.insert(nn_idx.int64_value(&[i]));
    }
    Ok(ModeCoverageCheckpoint {
        step,
        n_generated: n_samples,
        n_training: pool_flat.size()[0] as usize,
        nearest_distances: dists,
        training_pairwise_median,
        coverage_count,
        n_unique_nn: unique.len(),
    })
}

/// Compute the critic-loss curvature at a checkpoint via three-point
/// finite difference along the realised last generator step.
///
/// Strategy: snapshot generator parameters → take a tentative step in
/// the negative-gradient direction with magnitude `δ`, evaluate loss
/// → restore → step `+δ` → evaluate → restore. The "step direction"
/// is approximated as the negative gradient of the latest generator
/// loss; in practice this is an accurate proxy for the realised
/// optimiser step at small `δ`.
fn compute_curvature(
    generator: &Generator,
    critic: &Critic,
    vs_g: &nn::VarStore,
    batch: i64,
    latent_dim: i64,
    delta_fraction: f64,
    loss_zero: f64,
    device: Device,
    step: u64,
) -> Result<CurvatureCheckpoint> {
    // Compute the gradient direction once.
    let z = sample_z(batch, latent_dim, device);
    let fake = generator.forward_t(&z);
    let g_loss = -critic.forward_t(&fake).mean(Kind::Float);
    g_loss.backward();
    // Collect parameter tensors and their gradients.
    let (mut params, grads): (Vec<Tensor>, Vec<Tensor>) = vs_g
        .trainable_variables()
        .into_iter()
        .filter_map(|p| {
            let g = p.grad();
            g.defined().then(|| (p.shallow_clone(), g.shallow_clone()))
        })
        .unzip();

    let grad_norm_sq: f64 = grads
        .iter()
        .map(|g| f64::try_from(&g.pow_tensor_scalar(2).sum(Kind::Float)).unwrap_or(0.0))
        .sum();
    let grad_norm = grad_norm_sq.sqrt();
    let delta = (delta_fraction * grad_norm).max(1e-8);

    // Evaluate loss at θ + step·d for a given step (in {-δ, +δ}).
    let eval_at = |sign: f64, params: &mut [Tensor], grads: &[Tensor]| -> f64 {
        tch::no_grad(|| {
            for (p, g) in params.iter_mut().zip(grads.iter()) {
                let _ = p.f_add_(&(g * (sign * delta / grad_norm.max(1e-12))));
            }
        });
        let z2 = sample_z(batch, latent_dim, device);
        let fake2 = generator.sample(&z2);
        let l = -critic.forward_t(&fake2).mean(Kind::Float);
        let v = f64::try_from(&l).unwrap_or(f64::NAN);
        tch::no_grad(|| {
            for (p, g) in params.iter_mut().zip(grads.iter()) {
                let _ = p.f_sub_(&(g * (sign * delta / grad_norm.max(1e-12))));
            }
        });
        v
    };

    let loss_minus = eval_at(-1.0, &mut params, &grads);
    let loss_plus = eval_at(1.0, &mut params, &grads);
    let curvature = if delta > 0.0 {
        (loss_minus - 2.0 * loss_zero + loss_plus) / (delta * delta)
    } else {
        f64::NAN
    };

    Ok(CurvatureCheckpoint {
        step,
        delta,
        delta_theta_g_norm: grad_norm,
        loss_minus,
        loss_zero,
        loss_plus,
        curvature,
    })
}

/// Wallclock-bounded driver: identical signature to `train_one_seed`,
/// kept as a separate entry point so the docs read clearly.
pub fn train_wallclock(
    dataset: &Tensor,
    opts: &TrainOpts,
    device: Device,
) -> Result<TrainOutcome> {
    train_one_seed(dataset, opts, device)
}

// ── Shared helpers ─────────────────────────────────────────────────────────

fn sample_z(batch: i64, latent_dim: i64, device: Device) -> Tensor {
    Tensor::randn([batch, latent_dim, 1, 1], (Kind::Float, device))
}

/// Returns `(penalty, mean_grad_norm)`: the batch-mean of
/// `(||∇_x̂ D(x̂)||_2 − 1)²` and the detached batch-mean of
/// `||∇_x̂ D(x̂)||_2` (the Lipschitz quantity, target 1).
fn gradient_penalty(critic: &Critic, real: &Tensor, fake: &Tensor, device: Device) -> (Tensor, Tensor) {
    let batch = real.size()[0];
    let alpha = Tensor::rand([batch, 1, 1, 1], (Kind::Float, device));
    let real_part: Tensor = &alpha * real;
    let fake_part: Tensor = (1.0 - &alpha) * fake;
    let interpolated = (real_part + fake_part).set_requires_grad(true);
    let scores = critic.forward_t(&interpolated);
    let grads = Tensor::run_backward(&[scores.sum(Kind::Float)], &[&interpolated], true, true);
    let grad = &grads[0];
    let grad_norm = grad.view([batch, -1]).norm_scalaropt_dim(2, &[1], false);
    let mean_norm = grad_norm.mean(Kind::Float).detach();
    let penalty = (grad_norm - 1.0).pow_tensor_scalar(2).mean(Kind::Float);
    (penalty, mean_norm)
}

// ── Legacy epoch-based train (retained for backward compat) ───────────────

#[derive(Debug, Clone)]
pub struct EpochMetrics {
    pub epoch: i64,
    pub critic_loss: f64,
    pub generator_loss: f64,
    pub gradient_penalty: f64,
    pub wasserstein_dist: f64,
    pub critic_real: f64,
    pub critic_fake: f64,
    pub epoch_secs: f64,
}

pub struct TrainingMetrics {
    pub epochs: Vec<EpochMetrics>,
    pub total_secs: f64,
}

impl TrainingMetrics {
    fn new() -> Self {
        Self { epochs: Vec::new(), total_secs: 0.0 }
    }
    pub fn save_csv(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(path)?;
        writeln!(
            f,
            "epoch,critic_loss,generator_loss,gradient_penalty,wasserstein_dist,critic_real,critic_fake,epoch_secs"
        )?;
        for m in &self.epochs {
            writeln!(
                f,
                "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.3}",
                m.epoch, m.critic_loss, m.generator_loss, m.gradient_penalty,
                m.wasserstein_dist, m.critic_real, m.critic_fake, m.epoch_secs,
            )?;
        }
        Ok(())
    }
}

/// Legacy epoch-based training entry point. Stage-4 code should use
/// [`train_one_seed`]/[`train_wallclock`] instead.
#[deprecated(note = "use train_one_seed (wallclock-bounded) for Stage 4 work")]
pub fn train(
    dataset: &Tensor,
    cfg: &WganConfig,
    device: Device,
) -> Result<(nn::VarStore, nn::VarStore, TrainingMetrics)> {
    let vs_g = nn::VarStore::new(device);
    let vs_c = nn::VarStore::new(device);
    let generator = Generator::new(&vs_g.root(), cfg.latent_dim);
    let crt = Critic::new(&vs_c.root());
    let mut opt_g = nn::Adam::default()
        .beta1(cfg.beta1).beta2(cfg.beta2).build(&vs_g, cfg.lr)?;
    let mut opt_c = nn::Adam::default()
        .beta1(cfg.beta1).beta2(cfg.beta2).build(&vs_c, cfg.lr)?;
    let n_samples = dataset.size()[0];
    let mut metrics = TrainingMetrics::new();
    let train_start = Instant::now();
    for epoch in 0..cfg.epochs {
        let perm = Tensor::randperm(n_samples, (Kind::Int64, device));
        let n_batches = n_samples / cfg.batch_size;
        for i in 0..n_batches {
            let idx = perm.narrow(0, i * cfg.batch_size, cfg.batch_size).to_device(device);
            let real = dataset.index_select(0, &idx).to_device(device);
            for _ in 0..cfg.n_critic {
                let z = sample_z(cfg.batch_size, cfg.latent_dim, device);
                let fake = generator.forward_t(&z).detach();
                let c_real = crt.forward_t(&real).mean(Kind::Float);
                let c_fake = crt.forward_t(&fake).mean(Kind::Float);
                let (gp, _) = gradient_penalty(&crt, &real, &fake, device);
                let c_loss = &c_fake - &c_real + cfg.lambda_gp * &gp;
                opt_c.zero_grad(); c_loss.backward(); opt_c.step();
            }
            let z = sample_z(cfg.batch_size, cfg.latent_dim, device);
            let fake = generator.forward_t(&z);
            let g_loss = -crt.forward_t(&fake).mean(Kind::Float);
            opt_g.zero_grad(); g_loss.backward(); opt_g.step();
        }
        metrics.epochs.push(EpochMetrics {
            epoch, critic_loss: 0.0, generator_loss: 0.0, gradient_penalty: 0.0,
            wasserstein_dist: 0.0, critic_real: 0.0, critic_fake: 0.0,
            epoch_secs: 0.0,
        });
    }
    metrics.total_secs = train_start.elapsed().as_secs_f64();
    if let Some(ref path) = cfg.metrics_path {
        metrics.save_csv(Path::new(path))?;
    }
    Ok((vs_g, vs_c, metrics))
}
