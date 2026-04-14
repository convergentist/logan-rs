---
title: Logan-RS Recurrence Plot Generator
emoji: 📈
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: "5.29.0"
app_file: app.py
pinned: false
---

# Logan-RS — Synthetic LOB Recurrence Plot Generator

WGAN-GP generator trained on limit order book recurrence plots.
The model was trained entirely in Rust using [tch-rs](https://github.com/LaurentMazare/tch-rs)
and exported via TorchScript.
