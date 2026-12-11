//! Four-axis stability diagnostics for the W-GAN-GP training loop.
//!
//! Per `engineering_proposal.md` Part I (Stage 4):
//!
//! 1. **EM-gap** — per-step `D(real).mean() − D(fake).mean()` with a
//!    100-step rolling smooth; stored as full time series + final-100
//!    mean and stdev.
//! 2. **GP magnitude** — per-step batch-mean of
//!    `(||∇_x̂ D(x̂)||_2 − 1)²`, full time series + empirical CDF.
//! 3. **Mode coverage at 5k checkpoints** — generate 10k samples; GPU
//!    brute-force tiled L2 reverse-NN against the training set in 1k
//!    rows (≤ 2 GiB VRAM per E4); unique-count + full distance
//!    distribution; *headline scalar* = count of generated samples
//!    whose nearest-training distance ≤ median per-cell training
//!    pairwise L2.
//! 4. **Critic-loss curvature at each checkpoint** — three-point finite
//!    difference along the realised last generator step with
//!    `δ = 0.1 · ||Δθ_G||`. Stores `(L(−δ), L(0), L(+δ))` and the
//!    finite-difference curvature `(L(−δ) − 2·L(0) + L(+δ)) / δ²`.
//!
//! ## Streaming
//!
//! Per-step samples are buffered in [`DiagnosticStream`] and flushed in
//! 1000-entry chunks to MessagePack (`R9.2`). Checkpoint-level events
//! (mode coverage + curvature) live in their own typed sequences and
//! are flushed on every checkpoint plus on `flush_all`.
//!
//! ## File layout
//!
//! ```text
//! runs/<exp>/stage_two/<cell>/<seed>/
//!     diagnostics.msgpack       # one MessagePack envelope, appendable
//!     checkpoints/...           # see crate::checkpoint
//!     failure.json              # only on early-NaN
//! ```

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Per-step EM-gap sample. Full time series stored.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EmGapSample {
    pub step: u64,
    /// `D(real).mean() − D(fake).mean()` for this generator step.
    pub raw: f64,
    /// 100-step rolling mean centred at this step (NaN for the first
    /// 99 steps).
    pub rolling100: f64,
}

/// Per-step gradient-penalty magnitude sample.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GpSample {
    pub step: u64,
    /// `(||∇_x̂ D(x̂)||_2 − 1)²` averaged over the batch (penalty, target 0).
    pub gp: f64,
    /// `||∇_x̂ D(x̂)||_2` averaged over the batch (Lipschitz norm, target 1).
    /// NaN in streams written before spec v0.2.0.
    #[serde(default = "nan")]
    pub grad_norm: f64,
}

fn nan() -> f64 {
    f64::NAN
}

/// Mode-coverage measurement at a 5k-step checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeCoverageCheckpoint {
    pub step: u64,
    /// Number of generated samples used (Stage-2 lock: 10000).
    pub n_generated: usize,
    /// Number of training samples (the "modes" pool).
    pub n_training: usize,
    /// For each generated sample, the L2 distance to its nearest
    /// training-set neighbour. Length = `n_generated`.
    pub nearest_distances: Vec<f32>,
    /// Median per-cell training-set pairwise L2 used as the threshold
    /// for the headline scalar.
    pub training_pairwise_median: f32,
    /// Headline scalar: count of generated samples whose
    /// `nearest_distances[i] <= training_pairwise_median`. Higher =
    /// more modes covered.
    pub coverage_count: usize,
    /// Number of *distinct* nearest-neighbour training indices hit by
    /// the generated samples.
    pub n_unique_nn: usize,
}

/// Critic-loss curvature measurement at a 5k-step checkpoint.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CurvatureCheckpoint {
    pub step: u64,
    /// δ used = `curvature_delta_fraction · ||Δθ_G||`.
    pub delta: f64,
    /// `||Δθ_G||` — norm of the realised last generator step.
    pub delta_theta_g_norm: f64,
    pub loss_minus: f64,
    pub loss_zero: f64,
    pub loss_plus: f64,
    /// Three-point finite-difference curvature
    /// `(L(−δ) − 2·L(0) + L(+δ)) / δ²`. NaN when `delta == 0`.
    pub curvature: f64,
}

/// Streaming envelope appended to `diagnostics.msgpack`. Each `flush`
/// writes one `DiagnosticChunk` to the file. Concatenated chunks are
/// the *full* time series; consumers can stop at any chunk boundary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticChunk {
    /// Index of this chunk in the run (0-based).
    pub chunk_idx: u64,
    /// Per-step EM-gap samples in this chunk.
    pub em_gap: Vec<EmGapSample>,
    /// Per-step GP-magnitude samples in this chunk.
    pub gp: Vec<GpSample>,
    /// Mode-coverage checkpoints landed in this chunk's window.
    pub mode_coverage: Vec<ModeCoverageCheckpoint>,
    /// Curvature checkpoints landed in this chunk's window.
    pub curvature: Vec<CurvatureCheckpoint>,
}

/// Generic single-axis event union for in-process consumers (e.g. the
/// CI determinism test that wants to compare event sequences without
/// MessagePack round-tripping).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DiagnosticEvent {
    EmGap(EmGapSample),
    Gp(GpSample),
    Mode(ModeCoverageCheckpoint),
    Curv(CurvatureCheckpoint),
}

/// Streaming diagnostic buffer + MessagePack flush.
pub struct DiagnosticStream {
    path: PathBuf,
    chunk_size: usize,
    chunk_idx: u64,
    em_gap_buf: Vec<EmGapSample>,
    em_gap_window: std::collections::VecDeque<f64>,
    gp_buf: Vec<GpSample>,
    mode_buf: Vec<ModeCoverageCheckpoint>,
    curv_buf: Vec<CurvatureCheckpoint>,
}

impl DiagnosticStream {
    /// Open (or create) the per-(cell, seed) `diagnostics.msgpack`
    /// envelope. The file is appended to; existing chunks remain
    /// readable.
    pub fn create(path: PathBuf, chunk_size: usize) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Ok(Self {
            path,
            chunk_size,
            chunk_idx: 0,
            em_gap_buf: Vec::with_capacity(chunk_size),
            em_gap_window: std::collections::VecDeque::with_capacity(100),
            gp_buf: Vec::with_capacity(chunk_size),
            mode_buf: Vec::new(),
            curv_buf: Vec::new(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Push one EM-gap sample. Updates the 100-step rolling window
    /// internally; the persisted `rolling100` is the mean of the last
    /// up-to-100 raw values.
    pub fn push_em_gap(&mut self, step: u64, raw: f64) -> Result<()> {
        if self.em_gap_window.len() == 100 {
            self.em_gap_window.pop_front();
        }
        self.em_gap_window.push_back(raw);
        let rolling100 = if self.em_gap_window.is_empty() {
            f64::NAN
        } else {
            let n = self.em_gap_window.len() as f64;
            self.em_gap_window.iter().sum::<f64>() / n
        };
        self.em_gap_buf.push(EmGapSample { step, raw, rolling100 });
        self.maybe_flush()
    }

    pub fn push_gp(&mut self, step: u64, gp: f64, grad_norm: f64) -> Result<()> {
        self.gp_buf.push(GpSample { step, gp, grad_norm });
        self.maybe_flush()
    }

    pub fn push_mode_coverage(&mut self, m: ModeCoverageCheckpoint) -> Result<()> {
        self.mode_buf.push(m);
        self.maybe_flush()
    }

    pub fn push_curvature(&mut self, c: CurvatureCheckpoint) -> Result<()> {
        self.curv_buf.push(c);
        self.maybe_flush()
    }

    /// Final-100-step EM-gap mean and stdev (NaN if fewer than 1 sample).
    pub fn em_gap_final_100_stats(&self) -> (f64, f64) {
        if self.em_gap_window.is_empty() {
            return (f64::NAN, f64::NAN);
        }
        let n = self.em_gap_window.len() as f64;
        let mean = self.em_gap_window.iter().sum::<f64>() / n;
        if n < 2.0 {
            return (mean, f64::NAN);
        }
        let var = self.em_gap_window.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, var.sqrt())
    }

    /// Empirical CDF of the GP-magnitude time series (binned at the
    /// caller's choice of resolution). Used by the GP component of the
    /// stability score.
    pub fn gp_ecdf(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self.gp_buf.iter().map(|s| s.gp).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v
    }

    fn maybe_flush(&mut self) -> Result<()> {
        if self.em_gap_buf.len() >= self.chunk_size
            || self.gp_buf.len() >= self.chunk_size
        {
            self.flush()?;
        }
        Ok(())
    }

    /// Flush the current buffers to disk as one `DiagnosticChunk`.
    /// Idempotent on empty buffers (no-op).
    pub fn flush(&mut self) -> Result<()> {
        if self.em_gap_buf.is_empty()
            && self.gp_buf.is_empty()
            && self.mode_buf.is_empty()
            && self.curv_buf.is_empty()
        {
            return Ok(());
        }

        let chunk = DiagnosticChunk {
            chunk_idx: self.chunk_idx,
            em_gap: std::mem::take(&mut self.em_gap_buf),
            gp: std::mem::take(&mut self.gp_buf),
            mode_coverage: std::mem::take(&mut self.mode_buf),
            curvature: std::mem::take(&mut self.curv_buf),
        };
        self.chunk_idx += 1;

        let bytes = rmp_serde::to_vec_named(&chunk)
            .with_context(|| format!("encode diagnostic chunk {}", chunk.chunk_idx))?;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .with_context(|| format!("open {}", self.path.display()))?;
        // Length-prefix each chunk so consumers can stream-decode.
        let len = (bytes.len() as u32).to_le_bytes();
        f.write_all(&len)?;
        f.write_all(&bytes)?;
        f.flush()?;
        // Re-seek to end (append-only) — informational, used by tests.
        let _ = f.seek(SeekFrom::End(0));
        Ok(())
    }

    /// Force-flush remaining buffers. Call once before dropping.
    pub fn flush_all(&mut self) -> Result<()> {
        self.flush()
    }

    /// Read all chunks back from disk. Used by tests + post-run analysis.
    pub fn read_chunks(path: &Path) -> Result<Vec<DiagnosticChunk>> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read {}", path.display()))?;
        let mut chunks = Vec::new();
        let mut i = 0usize;
        while i + 4 <= bytes.len() {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&bytes[i..i + 4]);
            let len = u32::from_le_bytes(buf) as usize;
            i += 4;
            anyhow::ensure!(i + len <= bytes.len(), "truncated diagnostic chunk");
            let chunk: DiagnosticChunk = rmp_serde::from_slice(&bytes[i..i + len])
                .with_context(|| format!("decode chunk at byte {i}"))?;
            chunks.push(chunk);
            i += len;
        }
        Ok(chunks)
    }
}

// ── Mode-coverage helpers ──────────────────────────────────────────────────

/// Tiled GPU brute-force nearest-neighbour search of `query` against
/// `pool`, both shaped `[N, D]` (already flattened to D = 1·64·64 =
/// 4096 for 64×64 DP tensors).
///
/// Returns `(nearest_idx, nearest_distance)` per query row, with the
/// per-row L2 distance computed as `sqrt(sum_d (q − p)²)`. Tiling is
/// over the *pool* dimension to bound peak VRAM at
/// `tile_rows · n_query · 4 bytes`.
///
/// Per E4 the locked `tile_rows = 1000` and `n_query = 10000` gives
/// peak ≈ 40 MB before reduction — well below the 2 GiB budget.
pub fn nearest_neighbour_tiled(
    query: &tch::Tensor,
    pool: &tch::Tensor,
    tile_rows: usize,
) -> (tch::Tensor, tch::Tensor) {
    use tch::Kind;
    let nq = query.size()[0];
    let np = pool.size()[0];
    assert!(tile_rows > 0);

    let mut best_idx = tch::Tensor::full([nq], -1_i64, (Kind::Int64, query.device()));
    let mut best_dist =
        tch::Tensor::full([nq], f64::INFINITY, (Kind::Float, query.device()));

    let mut start = 0_i64;
    while start < np {
        let end = (start + tile_rows as i64).min(np);
        let tile = pool.narrow(0, start, end - start); // [t, D]
        // Pairwise distances [nq, t]: ||q||² + ||p||² − 2 · q·pᵀ
        let q_sq: tch::Tensor = query.pow_tensor_scalar(2).sum_dim_intlist(
            [-1_i64].as_ref(),
            true,
            Kind::Float,
        );
        let t_sq: tch::Tensor = tile.pow_tensor_scalar(2).sum_dim_intlist(
            [-1_i64].as_ref(),
            true,
            Kind::Float,
        );
        let cross: tch::Tensor = query.matmul(&tile.transpose(0, 1));
        let two_cross: tch::Tensor = &cross * 2.0_f64;
        let sum_ab: tch::Tensor = &q_sq + &t_sq.transpose(0, 1);
        let dists_sq: tch::Tensor = (&sum_ab - &two_cross).clamp_min(0.0);
        let dists: tch::Tensor = dists_sq.sqrt();

        let (tile_min, tile_argmin) = dists.min_dim(1, false);
        let mask: tch::Tensor = tile_min.lt_tensor(&best_dist);
        // Where the new min beats the running min, replace both.
        best_dist = best_dist.where_self(&mask.logical_not(), &tile_min);
        let tile_idx_offset = tile_argmin + start;
        best_idx = best_idx.where_self(&mask.logical_not(), &tile_idx_offset);

        start = end;
    }

    (best_idx, best_dist)
}

/// Median pairwise L2 distance over an `[N, D]` tensor.
///
/// Used to compute the mode-coverage threshold: the headline scalar is
/// the count of generated samples whose nearest-training distance is
/// ≤ this value. For large N we sub-sample to keep the pairwise count
/// tractable (`O(M²)` for M = 1000 rows = 1M pairs).
pub fn median_pairwise_l2(pool: &tch::Tensor, max_rows: usize) -> f32 {
    use tch::Kind;
    let n = pool.size()[0] as usize;
    let m = n.min(max_rows);
    let sub = if n > max_rows {
        // Deterministic stride-based sub-sample.
        let stride = (n / m).max(1);
        let idx: Vec<i64> = (0..m as i64).map(|i| i * stride as i64).collect();
        let idx_t = tch::Tensor::from_slice(&idx).to_device(pool.device());
        pool.index_select(0, &idx_t)
    } else {
        pool.shallow_clone()
    };
    let q_sq: tch::Tensor = sub.pow_tensor_scalar(2).sum_dim_intlist(
        [-1_i64].as_ref(),
        true,
        Kind::Float,
    );
    let cross: tch::Tensor = sub.matmul(&sub.transpose(0, 1));
    let two_cross: tch::Tensor = &cross * 2.0_f64;
    let sum_ab: tch::Tensor = &q_sq + &q_sq.transpose(0, 1);
    let dists_sq: tch::Tensor = (&sum_ab - &two_cross).clamp_min(0.0);
    let dists: tch::Tensor = dists_sq.sqrt();

    // Take strict upper-triangle to avoid the zero diagonal and
    // double-counted pairs.
    let mut all: Vec<f32> = Vec::with_capacity(m * (m - 1) / 2);
    for i in 0..m {
        for j in (i + 1)..m {
            let d: f32 = dists.double_value(&[i as i64, j as i64]) as f32;
            all.push(d);
        }
    }
    if all.is_empty() {
        return f32::NAN;
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    all[all.len() / 2]
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn em_gap_rolling_window_max_100() {
        let dir = tempdir().unwrap();
        let mut s = DiagnosticStream::create(dir.path().join("d.msgpack"), 100).unwrap();
        for step in 0..150 {
            s.push_em_gap(step, step as f64).unwrap();
        }
        // After 150 pushes the rolling window holds the last 100 values
        // (50..149 inclusive).
        let (mean, stdev) = s.em_gap_final_100_stats();
        let expected_mean = (50..150).map(|i| i as f64).sum::<f64>() / 100.0;
        assert!((mean - expected_mean).abs() < 1e-9);
        assert!(stdev > 0.0);
    }

    #[test]
    fn flushes_in_chunks_and_round_trips() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("d.msgpack");
        let mut s = DiagnosticStream::create(path.clone(), 50).unwrap();
        for step in 0..120 {
            s.push_em_gap(step, step as f64 * 0.1).unwrap();
            s.push_gp(step, (step % 7) as f64, 1.0).unwrap();
        }
        s.flush_all().unwrap();

        let chunks = DiagnosticStream::read_chunks(&path).unwrap();
        // 120 em-gap pushes / 50 chunk_size → 3 chunks (50 + 50 + 20).
        assert!(chunks.len() >= 2, "expected ≥ 2 chunks, got {}", chunks.len());
        let total_em: usize = chunks.iter().map(|c| c.em_gap.len()).sum();
        let total_gp: usize = chunks.iter().map(|c| c.gp.len()).sum();
        assert_eq!(total_em, 120);
        assert_eq!(total_gp, 120);
    }

    #[test]
    fn empty_flush_is_noop() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("d.msgpack");
        let mut s = DiagnosticStream::create(path.clone(), 100).unwrap();
        s.flush().unwrap();
        // No file should be created if nothing was buffered.
        assert!(!path.exists());
    }

    #[test]
    fn checkpoint_events_persist_through_flush() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("d.msgpack");
        let mut s = DiagnosticStream::create(path.clone(), 100).unwrap();
        s.push_curvature(CurvatureCheckpoint {
            step: 5000,
            delta: 0.1,
            delta_theta_g_norm: 1.0,
            loss_minus: 0.9,
            loss_zero: 1.0,
            loss_plus: 1.05,
            curvature: -0.5,
        }).unwrap();
        s.flush_all().unwrap();
        let chunks = DiagnosticStream::read_chunks(&path).unwrap();
        assert_eq!(chunks.iter().map(|c| c.curvature.len()).sum::<usize>(), 1);
    }
}
