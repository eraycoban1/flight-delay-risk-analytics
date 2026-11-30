from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


@dataclass
class FeatureDriftResult:
    feature: str
    feature_type: str
    psi: float
    ks_statistic: float | None
    ks_p_value: float | None
    drift_detected: bool
    severity: str


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    is_categorical: bool = False,
    eps: float = 1e-6,
) -> float:
    """Referans ve güncel seri arasındaki Population Stability Index (PSI) değerini hesaplar."""
    ref_clean = reference.dropna()
    cur_clean = current.dropna()

    if ref_clean.empty or cur_clean.empty:
        return 0.0

    if is_categorical:
        categories = sorted(set(ref_clean.unique()).union(set(cur_clean.unique())))
        ref_counts = ref_clean.value_counts().reindex(categories, fill_value=0)
        cur_counts = cur_clean.value_counts().reindex(categories, fill_value=0)
    else:
        # Referans verisinin yüzdelik dilimlerine (quantile) göre aralıkları belirle
        quantiles = np.linspace(0, 100, bins + 1)
        bin_edges = np.unique(np.percentile(ref_clean, quantiles))
        if len(bin_edges) < 2:
            return 0.0
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        ref_counts = pd.cut(ref_clean, bins=bin_edges).value_counts().sort_index()
        cur_counts = pd.cut(cur_clean, bins=bin_edges).value_counts().sort_index()

    ref_percents = np.clip(ref_counts.values / len(ref_clean), eps, 1.0)
    cur_percents = np.clip(cur_counts.values / len(cur_clean), eps, 1.0)

    psi_value = np.sum((cur_percents - ref_percents) * np.log(cur_percents / ref_percents))
    return float(round(psi_value, 4))


def _classify_severity(psi: float, p_value: float | None, alpha: float = 0.05) -> tuple[bool, str]:
    """PSI ve KS p-değerine göre drift durumunu ve şiddetini sınıflandırır."""
    if psi >= 0.2:
        return True, "high"
    if psi >= 0.1 or (p_value is not None and p_value < alpha):
        return True, "moderate"
    return False, "none"


def detect_dataset_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numerical_features: list[str],
    categorical_features: list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Referans ve güncel veri setleri arasındaki özellik bazlı ve genel drift raporunu üretir."""
    results: list[FeatureDriftResult] = []

    for col in numerical_features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        psi = calculate_psi(reference_df[col], current_df[col], is_categorical=False)
        ks_stat, p_val = ks_2samp(reference_df[col].dropna(), current_df[col].dropna())
        drifted, severity = _classify_severity(psi, float(p_val), alpha=alpha)

        results.append(
            FeatureDriftResult(
                feature=col,
                feature_type="numerical",
                psi=psi,
                ks_statistic=round(float(ks_stat), 4),
                ks_p_value=round(float(p_val), 6),
                drift_detected=drifted,
                severity=severity,
            )
        )

    for col in categorical_features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        psi = calculate_psi(reference_df[col], current_df[col], is_categorical=True)
        drifted, severity = _classify_severity(psi, None, alpha=alpha)

        results.append(
            FeatureDriftResult(
                feature=col,
                feature_type="categorical",
                psi=psi,
                ks_statistic=None,
                ks_p_value=None,
                drift_detected=drifted,
                severity=severity,
            )
        )

    drifted_count = sum(1 for r in results if r.drift_detected)
    total_checked = len(results)

    return {
        "summary": {
            "total_features_checked": total_checked,
            "drifted_features_count": drifted_count,
            "drift_share": round(drifted_count / total_checked, 4) if total_checked > 0 else 0.0,
            "dataset_drift_detected": drifted_count > 0,
        },
        "features": [asdict(r) for r in results],
    }


if __name__ == "__main__":
    # Hızlı doğrulama testi
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({
        "distance": rng.normal(800, 200, 1000),
        "dep_delay": rng.exponential(15, 1000),
        "carrier": rng.choice(["AA", "DL", "UA"], size=1000, p=[0.4, 0.4, 0.2]),
    })
    # Kaydırılmış güncel veri simülasyonu
    cur = pd.DataFrame({
        "distance": rng.normal(805, 200, 500),  # Drift yok
        "dep_delay": rng.exponential(35, 500),  # Yüksek drift
        "carrier": rng.choice(["AA", "DL", "UA"], size=500, p=[0.2, 0.2, 0.6]),  # Yüksek drift
    })

    report = detect_dataset_drift(
        reference_df=ref,
        current_df=cur,
        numerical_features=["distance", "dep_delay"],
        categorical_features=["carrier"],
    )
    import json
    print(json.dumps(report, indent=2))