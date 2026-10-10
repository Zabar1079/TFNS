# [NeurIPS 2026] Time–Frequency Non-Stationary Modeling for Multivariate Time Series Forecasting

[![Python](https://img.shields.io/badge/Python-3.8-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-blue)](https://pytorch.org/)

This repository provides the official PyTorch implementation of our NeurIPS 2026 paper **"Time–Frequency Non-Stationary Modeling for Multivariate Time Series Forecasting"**.

## Introduction

**TFNS** is a dual-stream time–frequency framework for multivariate time series forecasting under non-stationarity. The **Spectral Credibility Estimator (SCE)** measures the stability of local spectra and suppresses unreliable frequency components. The **Credibility-Gated Cross-Interaction (CGI)** module uses spectral credibility to guide information exchange between temporal and frequency representations. The **Spectral Cointegration Graph (SCG)** models cross-variable spectral dependencies through global calibration and gated graph reasoning. TFNS fuses the resulting temporal and frequency representations to produce forecasts.

![TFNS framework](figs/TFNS_framework.png)

## Quickstart

### 1. Installation

We use Python 3.8, PyTorch 2.4.1, and CUDA 12.1.

```bash
conda create -n tfns python=3.8.20
conda activate tfns

pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Training and Evaluation

Run the following command from the repository root to train and evaluate TFNS on ETTh1:

```bash
bash scripts/tfns/etth1.sh
```

## Acknowledgements

Our implementation is built upon the [Time Series Forecasting Benchmark (TFB)](https://github.com/decisionintelligence/TFB). We thank the authors for providing the benchmarking framework. The upstream license is included in [`LICENSE`](LICENSE).
