"""Report percentile and median-bias-corrected bootstrap intervals.

The bias-corrected limits use Efron's z0 transformation without an
acceleration term. They complement, rather than replace, the prespecified
percentile intervals.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from landmark_models import CONTRASTS, MODELS
from longitudinal import OUT


def corrected_limits(values, estimate, alpha=0.05):
    values = np.asarray(values, dtype=float)
    if len(values) != 1000 or not np.isfinite(values).all():
        raise ValueError("Expected 1,000 finite bootstrap values")
    less = np.mean(values < estimate)
    equal = np.mean(values == estimate)
    proportion = np.clip(less + 0.5 * equal, 1 / (2 * len(values)), 1 - 1 / (2 * len(values)))
    z0 = norm.ppf(proportion)
    nominal = norm.ppf([alpha / 2, 1 - alpha / 2])
    adjusted = norm.cdf(2 * z0 + nominal)
    return np.quantile(values, adjusted), z0, adjusted


def main():
    point = pd.read_csv(OUT / "landmark_performance.csv", index_col="model")
    boot = pd.read_csv(OUT / "landmark_bootstrap.csv")
    rows = []
    for metric in ("AUC", "Brier", "Log loss"):
        wide = boot.pivot(index="draw", columns="model", values=metric).loc[:, list(MODELS)]
        if wide.shape != (1000, 8) or wide.isna().any().any():
            raise ValueError("Incomplete primary bootstrap matrix")
        specifications = [(name, None) for name in MODELS] + list(CONTRASTS)
        for target, reference in specifications:
            values = wide[target].to_numpy() if reference is None else (wide[target] - wide[reference]).to_numpy()
            estimate = point.at[target, metric]
            if reference is not None:
                estimate -= point.at[reference, metric]
            percentile = np.quantile(values, [0.025, 0.975])
            corrected, z0, adjusted = corrected_limits(values, estimate)
            rows.append(
                {
                    "metric": metric,
                    "target": target,
                    "reference": reference,
                    "estimate": estimate,
                    "bootstrap_mean": values.mean(),
                    "bootstrap_median": np.median(values),
                    "percentile_lower": percentile[0],
                    "percentile_upper": percentile[1],
                    "bias_corrected_lower": corrected[0],
                    "bias_corrected_upper": corrected[1],
                    "bias_correction_z0": z0,
                    "adjusted_lower_quantile": adjusted[0],
                    "adjusted_upper_quantile": adjusted[1],
                    "draws": len(values),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "landmark_bias_corrected_intervals.csv", index=False)
    print(out.loc[out.metric.eq("AUC")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
