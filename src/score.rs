//! Per-cell Stability Score combiner.
//!
//! Per `engineering_proposal.md` Part I (Stage 4):
//!
//! - Components: EM-gap final-100 mean, GP-magnitude time-series mean,
//!   mode-coverage headline scalar, critic-loss curvature mean.
//! - Weights: `[0.25, 0.25, 0.25, 0.25]` (locked).
//! - Rank-normalisation **within (cell)** across the seed population.
//! - The orchestrator (`tarel run-stage-two`) collects per-(cell, seed)
//!   raw component values from each completed training run, computes
//!   the rank-normalised contributions, and emits per-cell
//!   `StabilityScore` records.

use serde::{Deserialize, Serialize};

use crate::spec::StabilityScoreSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StabilityComponentKind {
    EmGap,
    GpMagnitude,
    ModeCoverage,
    Curvature,
}

impl StabilityComponentKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            StabilityComponentKind::EmGap => "em_gap",
            StabilityComponentKind::GpMagnitude => "gp_magnitude",
            StabilityComponentKind::ModeCoverage => "mode_coverage",
            StabilityComponentKind::Curvature => "curvature",
        }
    }
}

/// One raw observation `(seed, component, value)` for a single cell.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StabilityRaw {
    pub seed_idx: usize,
    pub component: StabilityComponentKind,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityScore {
    pub cell: String,
    /// Final scalar = Σ_c weight_c · mean_seed(rank_normalised(value_c)).
    pub score: f64,
    pub component_means: Vec<StabilityComponentMean>,
    pub spec_version: String,
    pub n_seeds: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityComponentMean {
    pub component: StabilityComponentKind,
    pub mean_rank_norm: f64,
    pub n_observations: usize,
}

/// Compute the per-cell Stability Score from a list of per-(seed,
/// component) observations.
///
/// Rank-normalisation is **within (cell, component)** across the seed
/// population: for each component, rank the seed values (ties → average
/// rank), divide by the seed count, then average across components with
/// the locked weights. The single-seed case collapses to rank=1.0/n=1
/// → mean_rank_norm = 1.0 (informational, not statistically
/// meaningful).
pub fn compute_stability_score(
    cell: &str,
    raws: &[StabilityRaw],
    spec: &StabilityScoreSpec,
) -> StabilityScore {
    use std::collections::{BTreeMap, HashMap};
    spec.validate().expect("spec must validate before scoring");

    // Group by component → list of (seed, value).
    let mut by_component: HashMap<StabilityComponentKind, Vec<(usize, f64)>> = HashMap::new();
    for r in raws {
        if !r.value.is_finite() {
            continue;
        }
        by_component.entry(r.component).or_default().push((r.seed_idx, r.value));
    }

    let mut means: BTreeMap<StabilityComponentKind, (f64, usize)> = BTreeMap::new();

    for (component, seed_vals) in by_component {
        let n = seed_vals.len();
        if n == 0 {
            continue;
        }
        let mut indexed = seed_vals;
        indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Average-rank ties.
        let mut ranks = vec![0.0_f64; n];
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && indexed[j].1 == indexed[i].1 {
                j += 1;
            }
            let avg = (i + 1 + j) as f64 / 2.0;
            for k in i..j {
                ranks[k] = avg;
            }
            i = j;
        }

        let n_f = n as f64;
        let mean_rn: f64 = ranks.iter().map(|r| r / n_f).sum::<f64>() / n_f;
        means.insert(component, (mean_rn, n));
    }

    let lookup = |k: StabilityComponentKind| means.get(&k).map(|(m, _)| *m).unwrap_or(0.0);
    let score = spec.weights.em_gap * lookup(StabilityComponentKind::EmGap)
        + spec.weights.gp_magnitude * lookup(StabilityComponentKind::GpMagnitude)
        + spec.weights.mode_coverage * lookup(StabilityComponentKind::ModeCoverage)
        + spec.weights.curvature * lookup(StabilityComponentKind::Curvature);

    let component_means = means
        .into_iter()
        .map(|(component, (mean_rank_norm, n))| StabilityComponentMean {
            component,
            mean_rank_norm,
            n_observations: n,
        })
        .collect::<Vec<_>>();

    let n_seeds = raws.iter().map(|r| r.seed_idx).max().map(|m| m + 1).unwrap_or(0);

    StabilityScore {
        cell: cell.into(),
        score,
        component_means,
        spec_version: spec.version.clone(),
        n_seeds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(seed: usize, c: StabilityComponentKind, v: f64) -> StabilityRaw {
        StabilityRaw { seed_idx: seed, component: c, value: v }
    }

    #[test]
    fn three_seed_three_component_score() {
        // 3 seeds, 4 components with deterministic ranks.
        let raws = vec![
            // EM-gap: seed0=10, seed1=20, seed2=30 → ranks 1,2,3 → rn 1/3, 2/3, 1
            raw(0, StabilityComponentKind::EmGap, 10.0),
            raw(1, StabilityComponentKind::EmGap, 20.0),
            raw(2, StabilityComponentKind::EmGap, 30.0),
            // GP: ditto
            raw(0, StabilityComponentKind::GpMagnitude, 10.0),
            raw(1, StabilityComponentKind::GpMagnitude, 20.0),
            raw(2, StabilityComponentKind::GpMagnitude, 30.0),
            // Mode coverage: ditto
            raw(0, StabilityComponentKind::ModeCoverage, 10.0),
            raw(1, StabilityComponentKind::ModeCoverage, 20.0),
            raw(2, StabilityComponentKind::ModeCoverage, 30.0),
            // Curvature: ditto
            raw(0, StabilityComponentKind::Curvature, 10.0),
            raw(1, StabilityComponentKind::Curvature, 20.0),
            raw(2, StabilityComponentKind::Curvature, 30.0),
        ];
        let spec = StabilityScoreSpec::v0_1_0();
        let s = compute_stability_score("binance:BTC-USDC", &raws, &spec);

        // Each component's mean_rank_norm is mean(1/3, 2/3, 1) = 2/3.
        // Score = 4 × 0.25 × 2/3 = 2/3.
        let expected_mean_rn: f64 = (1.0 / 3.0 + 2.0 / 3.0 + 1.0) / 3.0;
        assert!((expected_mean_rn - 2.0 / 3.0).abs() < 1e-12);
        assert!((s.score - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(s.n_seeds, 3);
        assert_eq!(s.cell, "binance:BTC-USDC");
        assert_eq!(s.spec_version, "v0.1.0");
    }

    #[test]
    fn single_seed_collapses_to_rank_one() {
        let raws = vec![raw(0, StabilityComponentKind::EmGap, 1.0)];
        let spec = StabilityScoreSpec::v0_1_0();
        let s = compute_stability_score("a:b", &raws, &spec);
        // 1/1 = 1.0; weight 0.25 → score 0.25.
        assert!((s.score - 0.25).abs() < 1e-12);
    }

    #[test]
    fn nan_values_dropped() {
        let raws = vec![
            raw(0, StabilityComponentKind::EmGap, f64::NAN),
            raw(1, StabilityComponentKind::EmGap, 5.0),
        ];
        let spec = StabilityScoreSpec::v0_1_0();
        let s = compute_stability_score("a:b", &raws, &spec);
        // Only seed 1 contributes → rank 1/1 = 1.0 → score 0.25.
        assert!((s.score - 0.25).abs() < 1e-12);
    }
}
