# Logan-RS

WGAN-GP in Rust (via [tch-rs](https://github.com/LaurentMazare/tch-rs)) for generating synthetic limit order book recurrence plots.

This is the generative modelling side of the pipeline. [takens-rs](https://github.com/convergentist/takens-rs) turns raw LOB snapshots into recurrence plots; logan-rs learns their structure and generates new ones.

## What is a Recurrence Plot?

A recurrence plot (RP) is a way to visualise time series dynamics as a square image [3]. You take a sequence of states — in this case, snapshots of a limit order book over time — embed them in a phase space via Takens' delay embedding, then compute a pairwise distance matrix. Scale those distances into pixel intensities and you get an image where dark regions mean "these two moments looked similar."

The diagonal is always dark (every state is identical to itself). Off-diagonal structure is where it gets interesting: horizontal/vertical lines indicate laminar states, block textures correspond to regime changes, and the overall pattern encodes recurrence rate and determinism. For LOB data, you can read consolidation periods (dense dark blocks), breakouts (sharp transitions), and mean-reversion (diagonal striping) directly off the plot.

Here's a synthetic example showing three regimes — consolidation (top-left block), a volatile breakout (center), and mean-reversion with periodic structure (bottom-right, note the diagonal striping):

<p align="center">
  <img src="docs/recurrence_plot_example.png" alt="Recurrence plot example showing three market regimes" width="380"/>
</p>

This is the kind of structure logan-rs learns to reproduce.

## Why

Recurrence plots capture LOB temporal dynamics as images — diagonal symmetry maps to price microstructure self-similarity, block patterns map to market regimes. Synthetic plots let me augment small LOB datasets for regime classification, anomaly detection, or simulation without needing proprietary exchange feeds.

I went with WGAN-GP over a vanilla GAN because the Wasserstein loss keeps giving useful gradients even when the critic fully separates real from fake. That matters a lot on small datasets where mode collapse would otherwise kill training. The gradient penalty (from [2]) replaces weight clipping, giving smoother critic gradients and stabler convergence.

## Architecture

### Generator

Maps a 128-dim latent z ~ N(0, I) to a 1-channel 64x64 grayscale image via five transposed convolutions. BatchNorm + ReLU after each layer except the last, which uses Tanh to bound output to [-1, 1]. Each deconv doubles spatial resolution (stride 2, kernel 4, padding 1) except the first, which projects from latent space to a 4x4 grid (stride 1, padding 0). Uses nn::SequentialT because BatchNorm in tch-rs implements ModuleT (train/eval aware), not Module.

```mermaid
graph LR
    Z["z<br/>128x1x1"] --> D1["DeConv<br/>128→512<br/>k4 s1 p0"] --> BN1["BN+ReLU<br/>512x4x4"] --> D2["DeConv<br/>512→256<br/>k4 s2 p1"] --> BN2["BN+ReLU<br/>256x8x8"] --> D3["DeConv<br/>256→128<br/>k4 s2 p1"] --> BN3["BN+ReLU<br/>128x16x16"] --> D4["DeConv<br/>128→64<br/>k4 s2 p1"] --> BN4["BN+ReLU<br/>64x32x32"] --> D5["DeConv<br/>64→1<br/>k4 s2 p1"] --> OUT["Tanh<br/>1x64x64"]
```

### Critic

Mirrors the generator — five convolutions collapsing a 64x64 image to a single unbounded scalar (no sigmoid; Wasserstein loss works on raw score differences). No BatchNorm — it's a WGAN-GP requirement since batch norm introduces cross-sample correlations that mess with the per-sample gradient penalty. LeakyReLU(0.2) instead of ReLU to avoid dead neurons, which matters because the critic gets updated 5x per generator step. Hand-rolled as clamp_min(0) + 0.2 * clamp_max(0) since tch-rs's auto-gen binding may not expose the slope param.

```mermaid
graph LR
    IMG["Image<br/>1x64x64"] --> C1["Conv<br/>1→64<br/>k4 s2 p1"] --> L1["LReLU<br/>64x32x32"] --> C2["Conv<br/>64→128<br/>k4 s2 p1"] --> L2["LReLU<br/>128x16x16"] --> C3["Conv<br/>128→256<br/>k4 s2 p1"] --> L3["LReLU<br/>256x8x8"] --> C4["Conv<br/>256→512<br/>k4 s2 p1"] --> L4["LReLU<br/>512x4x4"] --> C5["Conv<br/>512→1<br/>k4 s1 p0"] --> S["Score<br/>scalar"]
```

### Training (WGAN-GP)

Follows [2]. The critic maximises the Wasserstein distance between real and fake, regularised by a gradient penalty enforcing the 1-Lipschitz constraint along interpolations. The generator minimises the negative critic score on its fakes.

Critic loss: L_C = E[C(G(z))] - E[C(x_real)] + lambda * GP, where GP = E[(||grad_xhat C(xhat)||_2 - 1)^2] and xhat = alpha * x_real + (1 - alpha) * x_fake with alpha ~ U(0, 1). Generator loss: L_G = -E[C(G(z))]. Gradient penalty computed via Tensor::run_backward with create_graph=true for second-order gradients.

Default hyperparameters:

| Parameter | Value | Why |
|---|---|---|
| Latent dim | 128 | Standard for 64x64 |
| Learning rate | 1e-4 | WGAN-GP is sensitive to high LR |
| Adam B1 / B2 | 0.0 / 0.9 | B1=0 per [2] (no momentum) |
| GP lambda | 10.0 | Per [2] |
| n_critic | 5 | Critic updated 5x per generator step |
| Image size | 64x64 | Detail vs trainability tradeoff |

### Data Pipeline

dataset.rs reads PNG/JPG/BMP from a directory, converts to grayscale if needed, resizes via bilinear interpolation, and normalises [0, 255] to [-1, 1]. Everything stacked into one in-memory tensor [N, 1, H, W].

### Export

VarStore::save writes a TorchScript archive (.weights.pt). A companion trace.py remaps the tch-rs key format (pipe-separated, e.g. deconv1|weight) to PyTorch's dot-separated sequential indices (net.0.weight), loads into an identical PyTorch architecture, traces it, and saves a standard .pt loadable via torch.jit.load.

## Project Structure

```
src/
  main.rs          CLI (train / export / generate)
  lib.rs           Module re-exports
  model/
    generator.rs   Transposed-conv generator (SequentialT)
    critic.rs      Conv critic with manual LeakyReLU
  train.rs         WGAN-GP loop + gradient penalty
  dataset.rs       Image loader + normalisation
  export.rs        VarStore serialisation + TorchScript tracing
hf-space/
  app.py           Gradio app for HuggingFace Spaces
  requirements.txt CPU-only torch + gradio
trace.py           Standalone weight remapping + tracing
```

## Usage

### Prerequisites

Rust (edition 2024), PyTorch 2.9.x, tch-rs 0.22. Point LIBTORCH at your install:

```bash
export LIBTORCH=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
export DYLD_LIBRARY_PATH=$LIBTORCH/lib:$DYLD_LIBRARY_PATH  # macOS
```

### Train

```bash
cargo run --release -- train \
    --data datasets/rp/train \
    --output generator.pt \
    --epochs 200 \
    --batch-size 10 \
    --latent-dim 128 \
    --img-size 64
```

### Trace + generate

```bash
python3 trace.py
cargo run --release -- generate \
    --model generator_traced.pt \
    --n 16 \
    --output samples/
```

### Deploy

```bash
cp generator_traced.pt hf-space/
cd hf-space && python3 app.py  # localhost:7860
```

## References

[1] M. Arjovsky, S. Chintala, and L. Bottou, "Wasserstein generative adversarial networks," in Proc. 34th Int. Conf. Mach. Learn. (ICML), Sydney, Australia, 2017, pp. 214-223.

[2] I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin, and A. Courville, "Improved training of Wasserstein GANs," in Advances in Neural Inf. Process. Syst. (NeurIPS), Long Beach, CA, USA, 2017, pp. 5767-5777.

[3] J.-P. Eckmann, S. O. Kamphorst, and D. Ruelle, "Recurrence plots of dynamical systems," Europhysics Lett., vol. 4, no. 9, pp. 973-977, 1987.
