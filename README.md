Simulation code for the ambient digital twin paper

This folder contains the code behind the two simulation studies in:

> Privacy-Preserving Ambient Digital Twins for In-Home Elderly Fall Prevention, Real-Time Impact Detection, and Pre-Fall Frailty Forecasting*

[Read the paper](<../Privacy_Preserving_Ambient_Digital_Twins_for_In_Home_Elderly_Fall_Prevention__Real_Time_Impact_Detection__and_Pre_Fall_Frailty_Forecasting.pdf>) · [Noise figure](noise.pdf) · [ROC figure](roc.pdf)

<p align="center">
  <img src="figures/noise.png" alt="Fall-detection F1 across sensing-noise levels" width="48%">
  <img src="figures/roc.png" alt="ROC curves for frailty-forecasting models" width="48%">
</p>

<p align="center">
  <em>Left: how fall detection holds up as sensor noise grows. Right: how well each model predicts short-term fall risk.</em>
</p>

It is a small, self-contained study: one script, three dependencies, and two plots. Everything here is synthetic, so there are no real patient recordings or identifiable sensor streams in the repo.

---

What we simulated
 1. Real-time fall detection

The first study asks a fairly simple question: can a short height trace tell a fall from an everyday movement that looks a bit like one?

Each example is a three-second trace sampled at 20 Hz. There are 1,500 traces in total: 500 falls and 1,000 hard negatives such as sitting down, controlled lying down, bending to pick something up, dropping into a chair, and walking. Falls have an accelerating descent, a small rebound at impact, and then stillness. We add Gaussian noise at three levels and randomly blank out 5% of samples to mimic sensor occlusion.

Two detectors are compared. One is a kinematic threshold rule, the kind you would write by hand. The other is a gradient-boosted machine trained on eight features taken from each trace. Both are scored with stratified 5-fold cross-validation.

![Fall-detection F1 versus sensing noise](figures/noise.png)

| Noise σ (m) | Threshold F1 | Threshold FPR | GBM precision | GBM recall | GBM F1 | GBM FPR |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 0.867 | 0.154 | 0.998 | 0.992 | 0.995 | 0.001 |
| 0.05 | 0.858 | 0.165 | 0.996 | 0.988 | 0.992 | 0.002 |
| 0.10 | 0.867 | 0.154 | 0.966 | 0.968 | 0.967 | 0.017 |

The threshold rule catches every fall, but it also fires on roughly one in six non-falls. The learned model keeps recall just as high while cutting false alarms down to almost nothing. It only starts to slip at the noisiest setting, which is the useful signal here.

[Open the vector figure](noise.pdf)

2. Frailty forecasting before a fall

The second study looks further ahead. We simulate 3,000 households for 12 weeks, each with a hidden frailty score that drifts slowly over time. For about a quarter of them, the score also jumps abruptly, standing in for a prodromal decline before a fall.

From that hidden state we generate four weekly summaries: gait speed, night-time activity, daytime activity, and sway. The task is to estimate 30-day fall risk from either the last two weeks alone (a snapshot) or from the whole 12-week trajectory. The outcome is not rare in this simulation: 36% of households have a fall in the window.

![ROC curves for forecasting models](figures/roc.png)

| Model | AUC | Brier score | Sensitivity at top-20% risk |
|---|---:|---:|---:|
| Static snapshot (logistic regression) | 0.909 | 0.115 | 0.505 |
| Trajectory features (logistic regression) | 0.929 | 0.101 | 0.522 |
| Trajectory features (GBM) | 0.929 | 0.101 | 0.520 |

Looking at the whole trajectory rather than just the final snapshot lifts AUC by 0.019 (95% bootstrap CI: 0.015–0.024, 500 resamples) and improves the Brier score from 0.115 to 0.101. Logistic regression and the GBM are effectively tied here, which suggests the added features matter more than the choice of model.

[Open the vector figure](roc.pdf)

Running it again

Nothing is hidden in a notebook. `sim.py` generates the traces, fits the models, prints the metrics, writes `res.json`, and saves both plots. The random seed is fixed at 42, so a rerun gives the same numbers.

Requires Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          
python -m pip install -r requirements.txt
python sim.py
```

If you already use [uv](https://docs.astral.sh/uv/), this is the short version:

```bash
uv run --with numpy --with scikit-learn --with matplotlib python sim.py
```

Outputs written to this folder:

| File | What it is |
|---|---|
| `roc.pdf` | Vector ROC plot for the forecasting study |
| `noise.pdf` | Vector F1-versus-noise plot for the detection study |
| `res.json` | All metrics in machine-readable form |

The PNGs in `figures/` are just previews of those two PDFs so they show up inline on GitHub.

---

Files

```text
code/
├── sim.py                 # simulations, evaluation, plots, metrics export
├── requirements.txt       # numpy, scikit-learn, matplotlib
├── res.json               # saved metrics
├── roc.pdf                # forecasting ROC figure
├── noise.pdf              # detection noise figure
├── figures/
│   ├── roc.png            # inline preview of roc.pdf
│   └── noise.png          # inline preview of noise.pdf
└── README.md
```

---
Citation

If you use this code or the figures, please cite the paper linked at the top.
