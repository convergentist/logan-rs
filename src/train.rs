use anyhow::Result;
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use crate::model::{Critic, Generator};

/// WGAN-GP hyperparameters.
pub struct WganConfig {
    pub latent_dim: i64,
    pub img_size: i64,
    pub batch_size: i64,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub lambda_gp: f64,
    pub n_critic: i64,
    pub epochs: i64,
}

impl Default for WganConfig {
    fn default() -> Self {
        Self {
            latent_dim: 128,
            img_size: 64,
            batch_size: 64,
            lr: 1e-4,
            beta1: 0.0,
            beta2: 0.9,
            lambda_gp: 10.0,
            n_critic: 5,
            epochs: 200,
        }
    }
}

/// Gradient penalty: enforces Lipschitz constraint on the critic.
fn gradient_penalty(
    critic: &Critic,
    real: &Tensor,
    fake: &Tensor,
    device: Device,
) -> Tensor {
    let batch = real.size()[0];
    let alpha = Tensor::rand([batch, 1, 1, 1], (Kind::Float, device));
    let real_part: Tensor = &alpha * real;
    let fake_part: Tensor = (1.0 - &alpha) * fake;
    let interpolated = (real_part + fake_part).set_requires_grad(true);

    let scores = critic.forward_t(&interpolated);
    let grads = Tensor::run_backward(&[scores.sum(Kind::Float)], &[&interpolated], true, true);
    let grad = &grads[0];

    let grad_norm = grad.view([batch, -1]).norm_scalaropt_dim(2, &[1], false);
    ((grad_norm - 1.0).pow_tensor_scalar(2)).mean(Kind::Float)
}

/// Sample a noise vector z ~ N(0, 1).
fn sample_z(batch: i64, latent_dim: i64, device: Device) -> Tensor {
    Tensor::randn([batch, latent_dim, 1, 1], (Kind::Float, device))
}

/// Run the full WGAN-GP training loop. Returns the trained VarStores.
pub fn train(
    dataset: &Tensor,
    cfg: &WganConfig,
    device: Device,
) -> Result<(nn::VarStore, nn::VarStore)> {
    let vs_g = nn::VarStore::new(device);
    let vs_c = nn::VarStore::new(device);

    let generator = Generator::new(&vs_g.root(), cfg.latent_dim);
    let crt = Critic::new(&vs_c.root());

    let mut opt_g = nn::Adam::default()
        .beta1(cfg.beta1)
        .beta2(cfg.beta2)
        .build(&vs_g, cfg.lr)?;

    let mut opt_c = nn::Adam::default()
        .beta1(cfg.beta1)
        .beta2(cfg.beta2)
        .build(&vs_c, cfg.lr)?;

    let n_samples = dataset.size()[0];

    for epoch in 0..cfg.epochs {
        // Shuffle indices each epoch
        let perm = Tensor::randperm(n_samples, (Kind::Int64, device));
        let n_batches = n_samples / cfg.batch_size;

        let mut c_loss_acc = 0f64;
        let mut g_loss_acc = 0f64;

        for i in 0..n_batches {
            let idx = perm
                .narrow(0, i * cfg.batch_size, cfg.batch_size)
                .to_device(device);
            let real = dataset.index_select(0, &idx).to_device(device);

            // --- Train critic ---
            for _ in 0..cfg.n_critic {
                let z = sample_z(cfg.batch_size, cfg.latent_dim, device);
                let fake = generator.forward_t(&z).detach();

                let c_real = crt.forward_t(&real).mean(Kind::Float);
                let c_fake = crt.forward_t(&fake).mean(Kind::Float);
                let gp = gradient_penalty(&crt, &real, &fake, device);

                // Wasserstein loss + gradient penalty
                let c_loss = &c_fake - &c_real + cfg.lambda_gp * &gp;

                opt_c.zero_grad();
                c_loss.backward();
                opt_c.step();

                c_loss_acc += f64::try_from(&c_loss).unwrap_or(0.0);
            }

            // --- Train generator ---
            let z = sample_z(cfg.batch_size, cfg.latent_dim, device);
            let fake = generator.forward_t(&z);
            let g_loss = -crt.forward_t(&fake).mean(Kind::Float);

            opt_g.zero_grad();
            g_loss.backward();
            opt_g.step();

            g_loss_acc += f64::try_from(&g_loss).unwrap_or(0.0);
        }

        if n_batches > 0 {
            let avg_c = c_loss_acc / (n_batches * cfg.n_critic) as f64;
            let avg_g = g_loss_acc / n_batches as f64;
            eprintln!("epoch {epoch:>4}/{} | C: {avg_c:.4} | G: {avg_g:.4}", cfg.epochs);
        }
    }

    Ok((vs_g, vs_c))
}
