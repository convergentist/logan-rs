//! `logan-rs` CLI — Stage-4 W-GAN-GP for the HFT-RP-WGAN pipeline.
//!
//! ```text
//! logan-rs train       --data <DIR> --out-dir <DIR> --seed <U64> [--budget-mins N] [--legacy-png]
//! logan-rs export      --weights <PATH> --output <PATH>
//! logan-rs generate    --model <PATH> --n <N>
//! ```
//!
//! `train` is the wallclock-bounded Stage-4 trainer. It loads
//! `dataset::load_dp_tensors` by default; the legacy PNG/JPG path is
//! kept behind `--legacy-png` for single-image debugging only.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use logan::dataset;
use logan::export;
use logan::model;
use logan::train::{train_one_seed, TrainOpts, WganConfig};

#[derive(Parser, Debug)]
#[command(
    name = "logan-rs",
    version,
    about = "W-GAN-GP for the HFT-RP-WGAN pipeline (NeurIPS 2026 Stage 4)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Train one (cell, seed) end-to-end with Stage-4 four-axis
    /// diagnostics, wallclock-bounded loop, and per-5k-step
    /// checkpointing.
    Train {
        /// Directory containing per-bucket *.msgpack normalized DP
        /// tensors (default: produced by `tarel run-stage-one
        /// --produce-dp-rp`). When `--legacy-png` is set, this is
        /// instead a directory of PNG/JPG recurrence-plot images.
        #[arg(short, long)]
        data: PathBuf,

        /// Output directory: receives diagnostics.msgpack,
        /// checkpoints/, optional failure.json.
        #[arg(short = 'o', long)]
        out_dir: PathBuf,

        /// Cell identifier in `<exchange>:<symbol>` form (informational
        /// only; embedded in failure.json).
        #[arg(long, default_value = "unknown")]
        cell: String,

        /// Per-seed RNG seed (process-start). `0` is fine for one-off
        /// runs; tarel run-stage-two derives per-(cell, seed) seeds
        /// via SHA-256 instead.
        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// Wallclock budget in minutes. 0 = no wallclock bound when
        /// --steps is set.
        #[arg(long, default_value_t = 0)]
        budget_mins: u64,

        /// Fixed generator-step count. Default 500 (spec v0.2.0).
        /// 0 = wallclock-bounded run.
        #[arg(long, default_value_t = 500)]
        steps: u64,

        /// Latent vector dimension. Locked at 128 by default.
        #[arg(long, default_value_t = 128)]
        latent_dim: i64,

        /// Batch size. Locked at 64 by default.
        #[arg(long, default_value_t = 64)]
        batch_size: i64,

        /// Image size (square). Locked at 64 by default.
        #[arg(long, default_value_t = 64)]
        img_size: i64,

        /// Use the legacy PNG/JPG dataset path instead of the
        /// MessagePack DP tensors (debugging only).
        #[arg(long, default_value_t = false)]
        legacy_png: bool,
    },

    /// Export trained weights + tracing script.
    Export {
        #[arg(short, long)]
        weights: PathBuf,
        #[arg(short, long, default_value = "generator_traced.pt")]
        output: PathBuf,
        #[arg(long, default_value_t = 128)]
        latent_dim: i64,
    },

    /// Generate samples from a traced TorchScript model.
    Generate {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long, default_value_t = 16)]
        n: i64,
        #[arg(short, long, default_value = "samples")]
        output: PathBuf,
        #[arg(long, default_value_t = 128)]
        latent_dim: i64,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();
    let device = logan::device::pick_device();
    eprintln!("device: {:?}", device);

    match cli.cmd {
        Cmd::Train {
            data,
            out_dir,
            cell,
            seed,
            budget_mins,
            steps,
            latent_dim,
            batch_size,
            img_size,
            legacy_png,
        } => {
            // Load dataset.
            let dataset = if legacy_png {
                eprintln!("loading legacy PNG/JPG from {}", data.display());
                dataset::load_recurrence_plots(&data, img_size)?
            } else {
                eprintln!("loading DP tensors from {}", data.display());
                dataset::load_dp_tensors(&data)?
            };
            eprintln!("loaded {} samples", dataset.size()[0]);

            let cfg = WganConfig {
                latent_dim,
                img_size,
                batch_size,
                ..Default::default()
            };
            let opts = TrainOpts {
                config: cfg,
                budget_mins,
                max_generator_steps: (steps > 0).then_some(steps),
                seed,
                cell,
                out_dir,
            };

            let outcome = train_one_seed(&dataset, &opts, device)?;
            eprintln!(
                "done: g_steps={} c_steps={} wallclock={:.1}s failed={} \
                 em_gap_mean={:.4} em_gap_stdev={:.4} mode_ckpts={} curv_ckpts={}",
                outcome.generator_steps, outcome.critic_steps,
                outcome.wallclock_secs, outcome.failed,
                outcome.em_gap_final.0, outcome.em_gap_final.1,
                outcome.n_mode_checkpoints, outcome.n_curvature_checkpoints,
            );
            if outcome.failed {
                std::process::exit(2);
            }
        }

        Cmd::Export { weights, output, latent_dim } => {
            let mut vs_g = tch::nn::VarStore::new(device);
            let _gen = model::Generator::new(&vs_g.root(), latent_dim);
            vs_g.load(&weights)?;
            export::export_generator(&vs_g, latent_dim, &output)?;
        }

        Cmd::Generate { model: model_path, n, output, latent_dim } => {
            std::fs::create_dir_all(&output)?;
            let model = export::load_generator(&model_path, device)?;
            let samples = export::generate_samples(&model, n, latent_dim, device);
            let samples = ((samples + 1.0) * 127.5).clamp(0.0, 255.0).to_kind(tch::Kind::Uint8);
            for i in 0..n {
                let img = samples.get(i);
                let path = output.join(format!("sample_{i:04}.png"));
                tch::vision::image::save(&img, &path)?;
                eprintln!("saved {}", path.display());
            }
        }
    }
    Ok(())
}
