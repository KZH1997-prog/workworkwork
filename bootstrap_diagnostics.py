"""Summarise primary refitting-bootstrap distributions and interval precision."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from landmark_models import CONTRASTS


OUT = Path("results")
METRICS = ("AUC", "Brier", "Log loss")
DRAWS = 1000
COLUMNS = [
    "Analysis",
    "Model",
    "Reference",
    "Metric",
    "Estimate",
    "Bootstrap mean",
    "Bootstrap median",
    "CI lower",
    "CI upper",
    "MC SE lower",
    "MC SE upper",
    "Draws",
]


def description(model, reference, metric, estimate, values):
    values = np.asarray(values, dtype=float)
    if len(values) != DRAWS or not np.isfinite(values).all():
        raise ValueError((model, reference, metric, len(values)))
    lower, upper = np.quantile(values, [0.025, 0.975])
    if np.ptp(values) == 0:
        errors = (0.0, 0.0)
    else:
        density = gaussian_kde(values)([lower, upper])
        errors = np.sqrt(0.025 * 0.975 / DRAWS) / density
    return (
        "Primary MRI landmark",
        model,
        reference,
        metric,
        estimate,
        values.mean(),
        np.median(values),
        lower,
        upper,
        *errors,
        DRAWS,
    )


def main() -> None:
    samples = pd.read_csv(OUT / "landmark_bootstrap.csv")
    estimates = pd.read_csv(OUT / "landmark_performance.csv", index_col="model")
    if samples["draw"].nunique() != DRAWS:
        raise RuntimeError("The primary refitting bootstrap is incomplete")

    rows = []
    for metric in METRICS:
        wide = samples.pivot(index="draw", columns="model", values=metric)
        for model in estimates.index:
            rows.append(
                description(model, None, metric, estimates.at[model, metric], wide[model])
            )
        for target, reference in CONTRASTS:
            rows.append(
                description(
                    target,
                    reference,
                    metric,
                    estimates.at[target, metric] - estimates.at[reference, metric],
                    wide[target] - wide[reference],
                )
            )

    output = pd.DataFrame(rows, columns=COLUMNS)
    if len(output) != 54:
        raise RuntimeError(f"Expected 54 primary rows, found {len(output)}")
    output.to_csv(OUT / "bootstrap_distributions.csv", index=False)


if __name__ == "__main__":
    main()
