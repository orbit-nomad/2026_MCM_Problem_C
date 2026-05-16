"""
Estimate total fan votes per season/week using a power-function model.

Model:  T = a * V^b
    where V = viewers (millions), T = total votes (millions)

Known data points (from user-provided partial votes):
    season  week  total_votes (million)
    33      2     14
    33      6     16
    33      10    32
    34      5     50
    34      6     53.1
    34      7     55.26
    34      9     55.4
    34      10    55.9
    34      11    72

This script:
1. Loads viewers_millions.csv
2. Fits power model log(T) = log(a) + b*log(V) via linear regression
3. Estimates total votes for every season/week
4. Outputs results to CSV
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Project paths
SRC_DIR = Path(__file__).parent
BASE_DIR = SRC_DIR.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def fit_power_model(viewers: np.ndarray, votes: np.ndarray) -> tuple[float, float, dict]:
    """
    Fit power model T = a * V^b using log-linear regression.
    
    Parameters
    ----------
    viewers : array-like
        Viewers in millions (V).
    votes : array-like
        Total votes in millions (T).
    
    Returns
    -------
    a : float
        Coefficient a in T = a * V^b.
    b : float
        Exponent b in T = a * V^b.
    stats_dict : dict
        Regression statistics (R^2, p-value, std errors, etc.)
    """
    log_v = np.log(viewers)
    log_t = np.log(votes)
    
    # Linear regression: log(T) = log(a) + b * log(V)
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_v, log_t)
    
    b = slope
    a = np.exp(intercept)
    
    # Additional statistics
    n = len(viewers)
    y_pred = intercept + slope * log_v
    residuals = log_t - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((log_t - np.mean(log_t))**2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    
    # Standard error of estimate
    if n > 2:
        se_estimate = np.sqrt(ss_res / (n - 2))
    else:
        se_estimate = 0.0
    
    stats_dict = {
        "a": a,
        "b": b,
        "r_squared": r_squared,
        "p_value": p_value,
        "std_err_b": std_err,
        "std_err_log_a": se_estimate * np.sqrt(1/n + np.mean(log_v)**2 / np.sum((log_v - np.mean(log_v))**2)) if n > 2 else 0,
        "n_observations": n,
        "se_estimate": se_estimate,
    }
    
    return a, b, stats_dict


def predict_votes(viewers: np.ndarray, a: float, b: float) -> np.ndarray:
    """
    Predict total votes using power model T = a * V^b.
    
    Parameters
    ----------
    viewers : array-like
        Viewers in millions.
    a : float
        Coefficient a.
    b : float
        Exponent b.
    
    Returns
    -------
    votes : array-like
        Estimated total votes in millions.
    """
    return a * np.power(viewers, b)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate total fan votes using power model T = a * V^b"
    )
    parser.add_argument(
        "--viewers",
        type=str,
        default=str(RAW_DIR / "viewers_millions.csv"),
        help="Path to viewers_millions.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROCESSED_DIR),
        help="Output directory for estimated votes CSV",
    )
    args = parser.parse_args()

    viewers_path = Path(args.viewers)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------
    # 1. Load viewer data
    # -----------------------------------------------------------------
    print(f"Loading viewers data from: {viewers_path}")
    df_viewers = pd.read_csv(viewers_path)
    
    # Aggregate viewers per season/week (some weeks have multiple broadcast days)
    df_agg = (
        df_viewers.groupby(["season", "week"], as_index=False)
        .agg(viewers_millions=("viewers_millions", "mean"))
    )
    print(f"Loaded {len(df_agg)} season/week combinations.")

    # -----------------------------------------------------------------
    # 2. Known votes data (user provided, votes in millions)
    # -----------------------------------------------------------------
    known_votes = pd.DataFrame({
        "season": [33, 33, 33, 34, 34, 34, 34, 34, 34],
        "week":   [ 2,  6, 10,  5,  6,  7,  9, 10, 11],
        "total_votes_millions": [14, 16, 32, 50, 53.1, 55.26, 55.4, 55.9, 72],
    })
    print(f"\nKnown votes data points: {len(known_votes)}")
    print(known_votes.to_string(index=False))

    # -----------------------------------------------------------------
    # 3. Merge to get viewers for known votes
    # -----------------------------------------------------------------
    df_known = known_votes.merge(df_agg, on=["season", "week"], how="left")
    
    # Check for missing viewer data
    missing = df_known[df_known["viewers_millions"].isna()]
    if len(missing) > 0:
        print(f"\nWarning: Missing viewer data for {len(missing)} known vote entries:")
        print(missing)
    
    # Drop missing for fitting
    df_fit = df_known.dropna(subset=["viewers_millions"])
    
    if len(df_fit) < 2:
        raise ValueError("Not enough data points to fit power model (need at least 2).")

    # -----------------------------------------------------------------
    # 4. Fit power model
    # -----------------------------------------------------------------
    V = df_fit["viewers_millions"].values
    T = df_fit["total_votes_millions"].values
    
    a, b, model_stats = fit_power_model(V, T)
    
    print("\n" + "=" * 60)
    print("POWER MODEL FIT RESULTS")
    print("=" * 60)
    print(f"Model: T = a * V^b")
    print(f"  a = {a:.6f}")
    print(f"  b = {b:.6f}")
    print(f"\nFormula: T = {a:.4f} * V^{b:.4f}")
    print(f"\nFit Statistics:")
    print(f"  R² = {model_stats['r_squared']:.6f}")
    print(f"  p-value = {model_stats['p_value']:.6e}")
    print(f"  Std Error (b) = {model_stats['std_err_b']:.6f}")
    print(f"  Observations = {model_stats['n_observations']}")
    print("=" * 60)

    # -----------------------------------------------------------------
    # 5. Validate fit on known data
    # -----------------------------------------------------------------
    df_fit = df_fit.copy()
    df_fit["predicted_votes"] = predict_votes(df_fit["viewers_millions"].values, a, b)
    df_fit["error"] = df_fit["total_votes_millions"] - df_fit["predicted_votes"]
    df_fit["error_pct"] = 100 * df_fit["error"] / df_fit["total_votes_millions"]
    
    print("\nValidation on Known Data:")
    print(df_fit[["season", "week", "viewers_millions", "total_votes_millions", "predicted_votes", "error_pct"]].to_string(index=False))
    
    mae = np.mean(np.abs(df_fit["error"]))
    mape = np.mean(np.abs(df_fit["error_pct"]))
    print(f"\nMean Absolute Error (MAE): {mae:.2f} million votes")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")

    # -----------------------------------------------------------------
    # 6. Estimate votes for ALL season/week combinations
    # -----------------------------------------------------------------
    df_agg = df_agg.copy()
    df_agg["estimated_total_votes_millions"] = predict_votes(
        df_agg["viewers_millions"].values, a, b
    )
    
    # Add known votes column for reference
    df_agg = df_agg.merge(
        known_votes[["season", "week", "total_votes_millions"]].rename(
            columns={"total_votes_millions": "known_votes_millions"}
        ),
        on=["season", "week"],
        how="left",
    )
    
    # Use known votes where available, otherwise use estimated
    df_agg["final_votes_millions"] = df_agg["known_votes_millions"].fillna(
        df_agg["estimated_total_votes_millions"]
    )
    df_agg["source"] = df_agg["known_votes_millions"].apply(
        lambda x: "known" if pd.notna(x) else "estimated"
    )

    # -----------------------------------------------------------------
    # 7. Output results
    # -----------------------------------------------------------------
    # Full estimates
    out_path = out_dir / "total_votes_estimated.csv"
    df_agg.to_csv(out_path, index=False)
    print(f"\nFull estimates saved to: {out_path}")
    
    # Simplified CSV: only season, week, viewers, votes
    df_simple = df_agg[["season", "week", "viewers_millions", "final_votes_millions"]].copy()
    df_simple = df_simple.rename(columns={"final_votes_millions": "total_votes_millions"})
    df_simple["viewers_millions"] = df_simple["viewers_millions"].round(2)
    df_simple["total_votes_millions"] = df_simple["total_votes_millions"].round(2)
    simple_path = out_dir / "season_week_votes.csv"
    df_simple.to_csv(simple_path, index=False)
    print(f"Simplified estimates saved to: {simple_path}")
    
    # Model parameters
    params_path = out_dir / "power_model_params.csv"
    pd.DataFrame([{
        "model": "T = a * V^b",
        "a": a,
        "b": b,
        "r_squared": model_stats["r_squared"],
        "p_value": model_stats["p_value"],
        "std_err_b": model_stats["std_err_b"],
        "n_observations": model_stats["n_observations"],
        "mae_millions": mae,
        "mape_percent": mape,
    }]).to_csv(params_path, index=False)
    print(f"Model parameters saved to: {params_path}")

    # Summary statistics by season
    print("\n" + "=" * 60)
    print("SUMMARY BY SEASON (Estimated Total Votes in Millions)")
    print("=" * 60)
    summary = df_agg.groupby("season").agg(
        weeks=("week", "count"),
        avg_viewers=("viewers_millions", "mean"),
        avg_estimated_votes=("estimated_total_votes_millions", "mean"),
        max_estimated_votes=("estimated_total_votes_millions", "max"),
    ).round(2)
    print(summary.to_string())
    
    print("\nDone!")


if __name__ == "__main__":
    main()
