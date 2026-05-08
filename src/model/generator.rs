use tch::{nn, nn::ModuleT, Kind, Tensor};

/// Transposed-conv generator: latent vector z → single-channel image.
///
/// Architecture (locked Stage-2 hyperparameters per
/// `engineering_proposal.md` Part I §5.1; BatchNorm retained, no
/// per-clock variation):
///
/// ```text
///   z (latent_dim) → 512×4×4 → 256×8×8 → 128×16×16 → 64×32×32 → 1×64×64
/// ```
#[derive(Debug)]
pub struct Generator {
    net: nn::SequentialT,
    latent_dim: i64,
}

impl Generator {
    pub fn new(vs: &nn::Path, latent_dim: i64) -> Self {
        let bn_cfg = nn::BatchNormConfig::default();
        let deconv = |s, p| nn::ConvTransposeConfig {
            stride: s,
            padding: p,
            ..Default::default()
        };

        let net = nn::seq_t()
            .add(nn::conv_transpose2d(vs / "deconv1", latent_dim, 512, 4, deconv(1, 0)))
            .add(nn::batch_norm2d(vs / "bn1", 512, bn_cfg))
            .add_fn(|x| x.relu())
            .add(nn::conv_transpose2d(vs / "deconv2", 512, 256, 4, deconv(2, 1)))
            .add(nn::batch_norm2d(vs / "bn2", 256, bn_cfg))
            .add_fn(|x| x.relu())
            .add(nn::conv_transpose2d(vs / "deconv3", 256, 128, 4, deconv(2, 1)))
            .add(nn::batch_norm2d(vs / "bn3", 128, bn_cfg))
            .add_fn(|x| x.relu())
            .add(nn::conv_transpose2d(vs / "deconv4", 128, 64, 4, deconv(2, 1)))
            .add(nn::batch_norm2d(vs / "bn4", 64, bn_cfg))
            .add_fn(|x| x.relu())
            .add(nn::conv_transpose2d(vs / "deconv5", 64, 1, 4, deconv(2, 1)))
            .add_fn(|x| x.tanh());

        Self { net, latent_dim }
    }

    /// Latent dimensionality this generator was constructed with.
    pub fn latent_dim(&self) -> i64 {
        self.latent_dim
    }

    /// Forward pass with `train_mode=true` (BatchNorm uses batch
    /// statistics). Used during the W-GAN-GP training loop.
    /// `z` shape: `[batch, latent_dim, 1, 1]`.
    pub fn forward_t(&self, z: &Tensor) -> Tensor {
        self.net.forward_t(z, true)
    }

    /// Direct in-Rust inference path (Stage-4 deliverable per
    /// `engineering_proposal.md` Part I).
    ///
    /// Runs the generator with `train_mode=false` (BatchNorm uses
    /// running statistics) inside a `tch::no_grad` block so callers
    /// don't have to remember either pattern. Returns the produced
    /// `[batch, 1, 64, 64]` images.
    ///
    /// Used by the mode-coverage diagnostic (which generates 10k
    /// samples per checkpoint) and by downstream ablations that want
    /// generator outputs without going through the TorchScript export.
    pub fn sample(&self, z: &Tensor) -> Tensor {
        tch::no_grad(|| self.net.forward_t(z, false))
    }

    /// Convenience: draw a fresh `[n_samples, latent_dim, 1, 1]` noise
    /// tensor on `device` and run [`Generator::sample`] on it. The
    /// caller is responsible for setting the relevant RNG seed
    /// beforehand (see `crate::determinism`).
    pub fn sample_n(&self, n_samples: i64, device: tch::Device) -> Tensor {
        let z = Tensor::randn(
            [n_samples, self.latent_dim, 1, 1],
            (Kind::Float, device),
        );
        self.sample(&z)
    }
}
