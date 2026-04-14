"""Logan-RS: Synthetic Limit Order Book Recurrence Plot Generator.

Generates synthetic recurrence plots from a WGAN-GP trained on LOB data.
The generator was trained in Rust (tch-rs) and exported via TorchScript.
"""

import torch
import gradio as gr
import numpy as np

LATENT_DIM = 128
MODEL_PATH = "generator_traced.pt"

# Load the traced generator once at startup
device = torch.device("cpu")
model = torch.jit.load(MODEL_PATH, map_location=device)
model.eval()


def generate(seed: int, num_samples: int) -> list[np.ndarray]:
    """Generate synthetic recurrence plots from random latent vectors."""
    rng = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn(num_samples, LATENT_DIM, 1, 1, generator=rng, device=device)

    with torch.no_grad():
        fake = model(z)  # [N, 1, 64, 64], range [-1, 1]

    # Denormalise to [0, 255] grayscale
    imgs = ((fake + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)

    return [img.squeeze(0).numpy() for img in imgs]


demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Slider(0, 99999, value=42, step=1, label="Random seed"),
        gr.Slider(1, 16, value=4, step=1, label="Number of samples"),
    ],
    outputs=gr.Gallery(label="Generated recurrence plots", columns=4),
    title="Logan-RS — Synthetic LOB Recurrence Plots",
    description=(
        "WGAN-GP generator trained on limit order book recurrence plots. "
        "The model was trained entirely in Rust using tch-rs and exported "
        "via TorchScript for deployment."
    ),
)

if __name__ == "__main__":
    demo.launch()
