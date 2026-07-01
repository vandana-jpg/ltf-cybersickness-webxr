"""
Synthetic physiological dataset generator for cybersickness prediction.

Reproduces the dataset described in Section 3.2.1 of the paper:
  - N = 2,000 simulated participants
  - EDA, HRV, EEG, and head-movement signals with physiologically motivated
    dynamics (baseline + cybersickness-driven perturbation)
  - Inter-subject variability via Gaussian perturbation of individual baselines
    (sigma_EDA = 0.15, sigma_HRV = 0.12, sigma_EEG = 0.10, as stated in the paper)

============================================================================
IMPORTANT -- READ BEFORE USING THIS SCRIPT IN THE PAPER'S DATA AVAILABILITY
STATEMENT OR CITING ITS OUTPUT AS "THE" DATASET USED IN THE MANUSCRIPT
============================================================================
The manuscript states that cybersickness severity labels were assigned using
"a validated physiological composite score" (cited to Dennison, Wisti & D'Zmura,
2016, *Displays*). That paper's exact scoring formula was NOT available to
reconstruct here, and the manuscript itself does not state the formula
explicitly (this was flagged as an open item in Section 3.2.1 of the .tex file).

The `compute_composite_label()` function below is therefore a REASONABLE
PLACEHOLDER, not a verified reproduction of a published formula. It generates
labels as a weighted combination of the same underlying EDA/HRV/EEG signal
deviations used as model input -- which is exactly the label-circularity
pattern flagged in Section 5.2 of the manuscript's Discussion.

Before treating this script as the authoritative generator for your published
results, you must either:
  (a) replace compute_composite_label() with the actual formula from your
      cited source, or
  (b) if this placeholder *is* what was actually used to produce the paper's
      reported numbers, say so explicitly and cite this repository/script
      as the source of the composite score, rather than attributing it to
      Dennison et al. (2016) without verification.

Shipping this script without resolving that distinction would let a reviewer
who runs it discover the circularity issue directly in the code, which is a
worse outcome than addressing it up front in the manuscript.
============================================================================
"""
from __future__ import annotations

import numpy as np


SAMPLE_RATE_HZ = 10
WINDOW_SECONDS = 3
WINDOW_LENGTH = SAMPLE_RATE_HZ * WINDOW_SECONDS  # T = 30 samples, per Section 3.1.1

SIGMA_EDA = 0.15
SIGMA_HRV = 0.12
SIGMA_EEG = 0.10


def _simulate_participant_baseline(rng: np.random.Generator):
    """Sample per-participant baseline physiological parameters."""
    return {
        "eda_baseline": rng.normal(loc=1.0, scale=SIGMA_EDA),
        "hrv_baseline": rng.normal(loc=1.0, scale=SIGMA_HRV),
        "eeg_baseline": rng.normal(loc=1.0, scale=SIGMA_EEG),
        "susceptibility": np.clip(rng.beta(2, 5), 0.0, 1.0),  # individual susceptibility factor
    }


def _simulate_onset_trajectory(rng: np.random.Generator, n_windows: int, susceptibility: float):
    """Simulate a smoothly increasing cybersickness onset trajectory over the session,
    scaled by individual susceptibility, with added noise."""
    t = np.linspace(0, 1, n_windows)
    onset = susceptibility * (1 - np.exp(-3 * t))  # asymptotic onset curve
    noise = rng.normal(0, 0.05, size=n_windows)
    return np.clip(onset + noise, 0.0, 1.0)


def generate_participant_signals(rng: np.random.Generator, n_windows: int = 40):
    """Generate EDA, HRV, EEG, and head-movement window sequences for one
    simulated participant, plus the underlying onset trajectory used to derive
    both the signals and the label (see module docstring re: circularity)."""
    baseline = _simulate_participant_baseline(rng)
    onset = _simulate_onset_trajectory(rng, n_windows, baseline["susceptibility"])

    windows = {"EDA": [], "HRV": [], "EEG": [], "HM": []}
    for w in range(n_windows):
        severity = onset[w]

        # EDA: skin conductance rises with sympathetic arousal (nausea onset)
        eda = baseline["eda_baseline"] * (1 + 0.6 * severity)
        eda_seq = eda + rng.normal(0, 0.05, size=(WINDOW_LENGTH, 1))

        # HRV: high-frequency power drops with parasympathetic withdrawal
        hrv = baseline["hrv_baseline"] * (1 - 0.4 * severity)
        hrv_seq = hrv + rng.normal(0, 0.05, size=(WINDOW_LENGTH, 1))

        # EEG: frontal theta up, posterior alpha down with discomfort (4 simplified channels)
        eeg_theta = baseline["eeg_baseline"] * (1 + 0.5 * severity)
        eeg_alpha = baseline["eeg_baseline"] * (1 - 0.3 * severity)
        eeg_seq = np.stack([
            eeg_theta + rng.normal(0, 0.05, WINDOW_LENGTH),
            eeg_alpha + rng.normal(0, 0.05, WINDOW_LENGTH),
            baseline["eeg_baseline"] + rng.normal(0, 0.05, WINDOW_LENGTH),
            baseline["eeg_baseline"] + rng.normal(0, 0.05, WINDOW_LENGTH),
        ], axis=-1)

        # Head movement: postural sway increases with severity (6-axis: accel + gyro)
        sway_scale = 0.1 + 0.3 * severity
        hm_seq = rng.normal(0, sway_scale, size=(WINDOW_LENGTH, 6))

        windows["EDA"].append(eda_seq)
        windows["HRV"].append(hrv_seq)
        windows["EEG"].append(eeg_seq)
        windows["HM"].append(hm_seq)

    return {k: np.stack(v) for k, v in windows.items()}, onset


def compute_composite_label(onset_severity: np.ndarray) -> np.ndarray:
    """
    PLACEHOLDER composite scoring function -- see module docstring.

    This directly uses the same underlying `onset_severity` trajectory that
    was used to *generate* the EDA/HRV/EEG signals above, which means the
    label is a near-deterministic function of the model's own inputs. This
    is intentional: it reproduces the label-circularity concern flagged in
    the manuscript's Section 5.2 so that it is visible in code, not just in
    prose. Replace this with your actual verified formula before using this
    script's output as the basis for reported results.
    """
    noise = np.random.default_rng().normal(0, 0.02, size=onset_severity.shape)
    return np.clip(onset_severity + noise, 0.0, 1.0)


def generate_dataset(n_participants: int = 2000, n_windows: int = 40, seed: int = 42):
    """Generate the full synthetic dataset described in Section 3.2.1.

    Returns:
        signals: dict of modality -> array of shape (n_participants, n_windows, T, d_m)
        labels: array of shape (n_participants, n_windows)
    """
    rng = np.random.default_rng(seed)
    all_signals = {"EDA": [], "HRV": [], "EEG": [], "HM": []}
    all_labels = []

    for _ in range(n_participants):
        participant_signals, onset = generate_participant_signals(rng, n_windows)
        for k in all_signals:
            all_signals[k].append(participant_signals[k])
        all_labels.append(compute_composite_label(onset))

    signals = {k: np.stack(v) for k, v in all_signals.items()}
    labels = np.stack(all_labels)
    return signals, labels


if __name__ == "__main__":
    print("Generating synthetic dataset (N=2000 participants)...")
    signals, labels = generate_dataset(n_participants=2000, n_windows=40)
    for modality, arr in signals.items():
        print(f"  {modality}: shape {arr.shape}")
    print(f"  labels: shape {labels.shape}, range [{labels.min():.3f}, {labels.max():.3f}]")
    print("\nWARNING: see the module docstring re: the composite label formula")
    print("before using this generator's output as authoritative for the paper.")
