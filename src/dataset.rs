//! Dataset loaders for Stage-4 W-GAN-GP training.
//!
//! Per `engineering_proposal.md` Part I (Stage 4):
//!
//! - The headline path is [`load_dp_tensors`] — reads the
//!   MessagePack-encoded normalized DP tensors written by
//!   `tarel run-stage-one --produce-dp-rp`. Each `*.msgpack` file
//!   contains one (clock, bucket) tensor at the locked 64×64 size with
//!   values in [-1, 1] (the W-GAN-GP target range).
//! - The legacy [`load_recurrence_plots`] reads PNG/JPG and is kept
//!   behind the `--legacy-png` CLI flag for single-image debugging.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use tch::{vision, Kind, Tensor};

/// MessagePack record schema used by `tarel-rs` Stage-2 normalized
/// tensor writer (`tarel::recurrence::NormalizedTensorRecord`).
///
/// We only deserialise the fields we need; the rest are ignored.
#[derive(Debug, Deserialize)]
struct NormalizedTensorRecord {
    n: usize,
    data: Vec<f32>,
    // Other fields (idx, window, idx_in_window, clock, metric, scale)
    // are present but unused here; serde ignores extras.
}

/// Load every `*.msgpack` tensor under `dir` and stack into a single
/// `[N, 1, n, n]` tensor (Kind::Float). Values are already in `[-1, 1]`
/// from the per-bucket min-max normalisation written in Stage 2; we
/// pass them straight through to the W-GAN-GP training loop.
///
/// Files are sorted by filename so the dataset order is deterministic.
pub fn load_dp_tensors(dir: &Path) -> Result<Tensor> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read directory: {}", dir.display()))?
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("msgpack"))
        .collect();
    anyhow::ensure!(!entries.is_empty(), "no *.msgpack tensors found in {}", dir.display());
    entries.sort_by_key(|e| e.path());

    let mut tensors: Vec<Tensor> = Vec::with_capacity(entries.len());
    let mut expected_n: Option<usize> = None;

    for entry in &entries {
        let bytes = std::fs::read(entry.path())
            .with_context(|| format!("read {}", entry.path().display()))?;
        let rec: NormalizedTensorRecord = rmp_serde::from_slice(&bytes)
            .with_context(|| format!("decode {}", entry.path().display()))?;

        if let Some(n0) = expected_n {
            anyhow::ensure!(
                rec.n == n0,
                "tensor shape mismatch in {}: n={} != expected {}",
                entry.path().display(),
                rec.n,
                n0,
            );
        } else {
            expected_n = Some(rec.n);
        }
        anyhow::ensure!(
            rec.data.len() == rec.n * rec.n,
            "tensor data length {} != n*n={} in {}",
            rec.data.len(),
            rec.n * rec.n,
            entry.path().display(),
        );

        // Build [1, n, n] tensor; values already in [-1, 1].
        let t = Tensor::from_slice(&rec.data)
            .reshape([1, rec.n as i64, rec.n as i64])
            .to_kind(Kind::Float);
        tensors.push(t);
    }

    let dataset = Tensor::stack(&tensors, 0); // [N, 1, n, n]
    tracing::info!(
        n_tensors = tensors.len(),
        n = expected_n.unwrap_or(0),
        path = %dir.display(),
        "load_dp_tensors_complete"
    );
    Ok(dataset)
}

/// Legacy PNG/JPG loader (kept behind `--legacy-png` for single-image
/// debugging). Loads as grayscale, resizes to `size×size`, normalises
/// from `[0, 255]` to `[-1, 1]`, stacks into `[N, 1, size, size]`.
///
/// Identical to the pre-rewrite implementation; preserved verbatim so
/// the legacy code path keeps working for backward-compatibility
/// scratches.
pub fn load_recurrence_plots(dir: &Path, size: i64) -> Result<Tensor> {
    let mut tensors: Vec<Tensor> = Vec::new();

    let entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read directory: {}", dir.display()))?
        .filter_map(Result::ok)
        .filter(|e| {
            let p = e.path();
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("png" | "jpg" | "jpeg" | "bmp")
            )
        })
        .collect();

    anyhow::ensure!(!entries.is_empty(), "no images found in {}", dir.display());

    for entry in &entries {
        let img = vision::image::load(entry.path())
            .with_context(|| format!("failed to load {}", entry.path().display()))?;
        let gray = if img.size()[0] == 3 {
            img.mean_dim(0, true, Kind::Float)
        } else {
            img.to_kind(Kind::Float)
        };
        let resized = gray
            .unsqueeze(0)
            .upsample_bilinear2d([size, size], false, None, None)
            .squeeze_dim(0);
        tensors.push(resized);
    }

    let dataset = Tensor::stack(&tensors, 0);
    Ok(dataset / 127.5 - 1.0)
}
