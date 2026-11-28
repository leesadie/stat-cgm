import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def compute_patient_glucodensities(
    df: pd.DataFrame,
    glucose_grid: np.ndarray = np.linspace(40.0, 400.0, 361),
    bw_method: str | float = "scott",
    min_readings: int = 200,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Estimate glucodensity PDFs on a common glucose_grid directly from raw ['did', 'timestamp', 'value'].

    Returns:
        meta_df: DataFrame with 'did', 'n_readings', and basic summary stats.
        densities: 2D array of shape (n_valid_patients, len(glucose_grid)) normalized to integrate to 1.
    """
    work = df[["did", "timestamp", "value"]].copy()
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.dropna(subset=["value"])

    trapz_fn = getattr(np, "trapezoid", np.trapz)

    meta_rows = []
    density_rows = []

    for pid, grp in work.groupby("did", sort=False):
        vals = grp["value"].to_numpy(dtype=float)
        n = len(vals)
        if n < min_readings or np.std(vals) == 0:
            continue

        kde = gaussian_kde(vals, bw_method=bw_method)
        pdf = kde(glucose_grid)
        area = float(trapz_fn(pdf, glucose_grid))
        if area <= 0 or not np.isfinite(area):
            continue

        pdf = pdf / area  # ensure integral over glucose_grid equals 1.0
        density_rows.append(pdf)
        meta_rows.append({
            "did": pid,
            "n_readings": n,
            "mean_glucose": float(np.mean(vals)),
            "median_glucose": float(np.median(vals)),
            "iqr_glucose": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
        })

    return pd.DataFrame(meta_rows), np.vstack(density_rows)


def wasserstein_1d_matrix(
    df: pd.DataFrame,
    patient_ids: list,
    n_quantiles: int = 200,
) -> np.ndarray:
    """
    Compute pairwise 1D Wasserstein-2 distances between patients directly from raw glucose values
    via empirical quantile functions.
    """
    work = df[df["did"].isin(patient_ids)][["did", "value"]].copy()
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.dropna(subset=["value"])

    u_grid = np.linspace(0.005, 0.995, n_quantiles)
    q_matrix = []

    for pid in patient_ids:
        vals = work.loc[work["did"] == pid, "value"].to_numpy(dtype=float)
        q_matrix.append(np.quantile(vals, u_grid))

    Q = np.vstack(q_matrix)  # shape: (n_patients, n_quantiles)
    # Pairwise RMS difference across quantile grid (approximates W_2)
    diff = Q[:, np.newaxis, :] - Q[np.newaxis, :, :]
    return np.sqrt(np.mean(diff ** 2, axis=2))


# --- Example usage ---
g_grid = np.linspace(40.0, 400.0, 361)  # 1 mg/dL steps from 40 to 400 mg/dL
meta_df, glucodensities = compute_patient_glucodensities(
    df,
    glucose_grid=g_grid,
    bw_method="scott",
    min_readings=200,
)

dist_w2 = wasserstein_1d_matrix(df, meta_df["did"].tolist())
print("Glucodensity matrix shape:", glucodensities.shape)
print("Pairwise W2 distance matrix shape:", dist_w2.shape)

def track_within_patient_glucodensity(
    df: pd.DataFrame,
    patient_id,
    window_days: int = 28,
    min_readings: int = 100,
    n_quantiles: int = 200,
) -> pd.DataFrame:
    """Track how one patient's glucose distribution shifts across non-overlapping windows."""
    p_df = df[df["did"] == patient_id][["timestamp", "value"]].copy()
    p_df["timestamp"] = pd.to_datetime(p_df["timestamp"])
    p_df["value"] = pd.to_numeric(p_df["value"], errors="coerce")
    p_df = p_df.dropna(subset=["timestamp", "value"]).sort_values("timestamp")

    if p_df.empty:
        return pd.DataFrame()

    all_vals = p_df["value"].to_numpy(dtype=float)
    u_grid = np.linspace(0.005, 0.995, n_quantiles)
    q_baseline = np.quantile(all_vals, u_grid)

    anchor = p_df["timestamp"].min()
    win_delta = pd.Timedelta(days=window_days)
    win_idx = np.floor((p_df["timestamp"] - anchor).dt.total_seconds() / win_delta.total_seconds()).astype(int)
    p_df["window_idx"] = win_idx

    rows = []
    prev_q = None

    for w_idx, grp in p_df.groupby("window_idx", sort=True):
        vals = grp["value"].to_numpy(dtype=float)
        if len(vals) < min_readings:
            continue

        q_win = np.quantile(vals, u_grid)
        w2_to_year = float(np.sqrt(np.mean((q_win - q_baseline) ** 2)))
        w2_step = float(np.sqrt(np.mean((q_win - prev_q) ** 2))) if prev_q is not None else np.nan

        rows.append({
            "did": patient_id,
            "window_idx": int(w_idx),
            "window_start": anchor + w_idx * win_delta,
            "n_readings": len(vals),
            "median": float(np.median(vals)),
            "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
            "w2_dist_to_annual_dist": w2_to_year,
            "w2_step_from_prev_window": w2_step,
        })
        prev_q = q_win

    return pd.DataFrame(rows)

# Sort patients by mean glucose from low to high
order = np.argsort(meta_df["mean_glucose"].to_numpy())
sorted_gd = glucodensities[order]
sorted_means = meta_df["mean_glucose"].to_numpy()[order]

fig, ax = plt.subplots(figsize=(8, 5.5))
im = ax.imshow(
    sorted_gd,
    aspect="auto",
    origin="lower",
    extent=[g_grid.min(), g_grid.max(), 0, len(sorted_gd)],
    cmap="magma",
)

# Overlay each patient's mean glucose along the y-axis
ax.plot(
    sorted_means,
    np.arange(len(sorted_means)) + 0.5,
    color="cyan",
    linewidth=1.2,
    alpha=0.9,
    label="Patient Mean Glucose",
)

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Density")

ax.set_title("Cohort Glucodensity Heatmap (Sorted by Mean Glucose)")
ax.set_xlabel("Glucose (mg/dL)")
ax.set_ylabel("Patients (Low to High Mean Glucose)")
ax.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.show()


order = np.argsort(meta_df["mean_glucose"].to_numpy())
sorted_w2 = dist_w2[np.ix_(order, order)]

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(sorted_w2, cmap="viridis", aspect="auto")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("1D Wasserstein-2 Distance (mg/dL)")

ax.set_title("Pairwise Wasserstein-2 Distance (Sorted by Mean Glucose)")
ax.set_xlabel("Patient Index (Sorted)")
ax.set_ylabel("Patient Index (Sorted)")
plt.tight_layout()
plt.show()


from sklearn.manifold import MDS

mds = MDS(
    n_components=2,
    dissimilarity="precomputed",
    random_state=42,
    normalized_stress="auto",
)
coords = mds.fit_transform(dist_w2)

fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(
    coords[:, 0],
    coords[:, 1],
    c=meta_df["mean_glucose"],
    s=20 + 0.4 * meta_df["iqr_glucose"],  # bubble size ~ variability (IQR)
    cmap="coolwarm",
    alpha=0.85,
    edgecolors="k",
    linewidths=0.3,
)

cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("Mean Glucose (mg/dL)")

ax.set_title("MDS Embedding of Pairwise Wasserstein-2 Distances")
ax.set_xlabel("MDS Dimension 1")
ax.set_ylabel("MDS Dimension 2")
plt.tight_layout()
plt.show()