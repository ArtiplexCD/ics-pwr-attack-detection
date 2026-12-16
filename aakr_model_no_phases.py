import collections, datetime, sqlite3, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from aakr import AAKR
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.neighbors import NearestNeighbors

OUTPUT_PATH = "graphs/aakr_model_rx_change/"

PRE_PATH = "values/selected_collections_base.db"
TEST_PATH = "values/selected_collections_rx_changed.db"

VARIABLES = {
    "RX_ReactorPower",
    "SG1_Press",
    "SG2_Press",
    "SG1_Level",
    "SG2_Level",
}

WINDOW_SIZE = 100
AAKR_K_NEIGHBORS = 50
SPE_ALPHA = 0.995
MEAN_ALPHA = 0.995
STD_ALPHA = 0.995

VARIABLE_NORM = {
    "CTRL_SG1PressSetpoint": 1e6,
    "CTRL_SG2PressSetpoint": 1e6,
    "SG1_Press": 1e6,
    "SG2_Press": 1e6,
}


def _get_norm(variable: str) -> float:
    if variable in VARIABLE_NORM:
        return VARIABLE_NORM[variable]
    if variable.startswith("ns="):
        short_name = variable.split(";s=")[-1]
        return VARIABLE_NORM.get(short_name, 1)
    return 1


def to_array(obs: list[tuple[datetime.datetime, str, float]], variables: list[str]):
    result: dict[str, list[float]] = collections.defaultdict(list)

    for (_t, variable, value) in obs:
        short_name = variable.split(";s=")[-1] if ";s=" in variable else variable
        result[short_name].append(value)

    min_length = min(len(result[variable]) for variable in variables)

    arr = np.array([
        np.array(result[variable][:min_length]) / _get_norm(variable)
        for variable in variables
    ])

    return arr.T


def denormalize_array(arr: np.ndarray, variables: list[str]):
    denorm_arr = arr.copy()
    for i, variable in enumerate(variables):
        denorm_arr[:, i] = denorm_arr[:, i] * _get_norm(variable)
    return denorm_arr


def _table_exists(conn, name: str) -> bool:
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return cur.fetchone() is not None


def load_data(filepath: str):
    conn = sqlite3.connect(filepath)
    cur = conn.cursor()

    observations = []
    available_vars = set()

    if _table_exists(conn, "samples"):
        cur.execute("PRAGMA table_info(samples)")
        cols = [r[1] for r in cur.fetchall()]
        colset = set(cols)

        select = ["ts"]
        mappings = []

        def add(col, var):
            if col in colset:
                select.append(col)
                mappings.append((len(select) - 1, var))
                available_vars.add(var)

        add("rx_power", "RX_ReactorPower")
        add("ctrl_sg1_set", "CTRL_SG1PressSetpoint")
        add("ctrl_sg2_set", "CTRL_SG2PressSetpoint")
        add("sg1_press", "SG1_Press")
        add("sg2_press", "SG2_Press")
        add("sg1_level", "SG1_Level")
        add("sg2_level", "SG2_Level")

        cur.execute(f"SELECT {', '.join(select)} FROM samples ORDER BY ts")
        rows = cur.fetchall()

        for row in rows:
            ts = row[0]
            dt = datetime.datetime.fromtimestamp(ts)
            for idx, var in mappings:
                try:
                    val = float(row[idx])
                except Exception:
                    continue
                observations.append((dt, var, val))

        conn.close()
        return observations, available_vars

    if _table_exists(conn, "observations"):
        cur.execute("PRAGMA table_info(observations)")
        cols = {r[1] for r in cur.fetchall()}
        if not {"timestamp", "node", "value"}.issubset(cols):
            conn.close()
            return [], set()

        node_to_var = {
            "ns=5;s=RX_ReactorPower": "RX_ReactorPower",
            "ns=5;s=CTRL_SG1PressSetpoint": "CTRL_SG1PressSetpoint",
            "ns=5;s=CTRL_SG2PressSetpoint": "CTRL_SG2PressSetpoint",
            "ns=5;s=SG1_Press": "SG1_Press",
            "ns=5;s=SG2_Press": "SG2_Press",
            "ns=5;s=SG1_Level": "SG1_Level",
            "ns=5;s=SG2_Level": "SG2_Level",
        }

        cur.execute("SELECT timestamp, node, value FROM observations ORDER BY timestamp")
        rows = cur.fetchall()

        for ts, node, val in rows:
            v = node_to_var.get(node)
            if v is None:
                continue
            try:
                f = float(val)
            except Exception:
                continue
            dt = datetime.datetime.fromtimestamp(float(ts))
            observations.append((dt, v, f))
            available_vars.add(v)

        conn.close()
        return observations, available_vars

    conn.close()
    return [], set()


def _predict(pre_bv: np.ndarray, x: np.ndarray, drop_self: bool = False):
    if AAKR_K_NEIGHBORS > 0:
        k = min(AAKR_K_NEIGHBORS, len(pre_bv) - 1 if drop_self else len(pre_bv))
        n_neighbors = min(k + (1 if drop_self else 0), len(pre_bv))

        nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(pre_bv)
        dists, idxs = nbrs.kneighbors(x)

        y = np.zeros_like(x)
        for i, (ds, ids) in enumerate(zip(dists, idxs)):
            if drop_self:
                # remove self index for PRE queries
                mask = (ids != i)
                ds = ds[mask]
                ids = ids[mask]

            # keep at most k neighbors
            if len(ids) > k:
                ds = ds[:k]
                ids = ids[:k]

            w = 1.0 / (ds + 1e-8)
            w = w / w.sum()
            y[i] = (pre_bv[ids] * w[:, None]).sum(axis=0)

        return y

    aakr = AAKR()
    aakr.fit(pre_bv)
    return aakr.transform(x)


def plot_results(real_data, predicted_data, variables):
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    for i, variable in enumerate(variables):
        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(real_data))
        values = real_data[:, i]
        ax.plot(x, values, label="Real Observations", alpha=0.7, linewidth=1)
        ax.plot(x, predicted_data[:, i], label="AAKR Expected", color="m", alpha=0.5, linewidth=1, linestyle="--")

        n = len(values)
        k = max(1, n // 10)
        base = values[:k]
        baseline = float(np.median(base)) if base.size else 0.0
        std = float(np.std(base)) if base.size else 0.0
        margin = max(3.0 * std, 1e-3)
        zoom_low = baseline - margin
        zoom_high = baseline + margin
        vmin = float(np.min(values)) if values.size else 0.0
        vmax = float(np.max(values)) if values.size else 0.0
        pad = (vmax - vmin) * 0.05
        if pad == 0.0:
            pad = 1e-3
        ax.set_ylim(min(zoom_low, vmin - pad), max(zoom_high, vmax + pad))

        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        ax.yaxis.set_major_formatter(fmt)

        ax.set_xlabel("Observation Index")
        ax.set_ylabel("Value")
        ax.set_title(f"{variable}")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        safe_name = variable.replace(";", "_").replace("=", "_")
        plt.savefig(f"{OUTPUT_PATH}aakr_analysis_{safe_name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def detect_anomalies(pre_bv, pre_pred, test_bv, test_pred, window_size, variables):
    pre_residual = pre_bv - pre_pred
    test_residual = test_bv - test_pred

    anomalies = []
    residual_stats = []

    for i, variable in enumerate(variables):
        test_window = sliding_window_view(test_residual[:, i], window_size)
        test_mean = test_window.mean(axis=1)
        test_std = test_window.std(axis=1)

        pre_window = sliding_window_view(pre_residual[:, i], window_size)
        mean_th = float(np.quantile(np.abs(pre_window.mean(axis=1)), MEAN_ALPHA))
        std_th = float(np.quantile(pre_window.std(axis=1), STD_ALPHA))

        flags = (np.abs(test_mean) > mean_th) | (test_std > std_th)

        anomalies.append(flags)
        residual_stats.append({
            "variable": variable,
            "residual_window_mean": test_mean,
            "residual_window_std": test_std,
            "std_threshold": std_th,
            "mean_threshold": mean_th
        })

    return anomalies, residual_stats


def plot_anomaly_detection(anomalies, residual_stats, window_size, variables):
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    for i, variable in enumerate(variables):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        stats = residual_stats[i]
        anomaly_mask = anomalies[i]
        x = np.arange(window_size - 1, len(anomaly_mask) + window_size - 1)

        ax_mean = axes[0]
        ax_mean.plot(x, stats["residual_window_mean"], label="Window Mean", linewidth=1)
        ax_mean.axhline(y=stats["mean_threshold"], color="red", linestyle="--", alpha=0.7, label="Threshold")
        ax_mean.axhline(y=-stats["mean_threshold"], color="red", linestyle="--", alpha=0.7)
        ax_mean.scatter(x[anomaly_mask], stats["residual_window_mean"][anomaly_mask], color="red", s=20, alpha=0.5, label="Anomaly")
        ax_mean.set_xlabel("Observation Index")
        ax_mean.set_ylabel("Residual Mean")
        ax_mean.set_title(f"{variable} - Mean")
        ax_mean.legend(loc="best")
        ax_mean.grid(True, alpha=0.3)

        ax_std = axes[1]
        ax_std.plot(x, stats["residual_window_std"], label="Window Std", linewidth=1)
        ax_std.axhline(y=stats["std_threshold"], color="red", linestyle="--", alpha=0.7, label="Threshold")
        ax_std.scatter(x[anomaly_mask], stats["residual_window_std"][anomaly_mask], color="red", s=20, alpha=0.5, label="Anomaly")
        ax_std.set_xlabel("Observation Index")
        ax_std.set_ylabel("Residual Std")
        ax_std.set_title(f"{variable} - Std")
        ax_std.legend(loc="best")
        ax_std.grid(True, alpha=0.3)

        plt.tight_layout()
        safe_name = variable.replace(";", "_").replace("=", "_")
        plt.savefig(f"{OUTPUT_PATH}anomaly_detection_{safe_name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    pre_obs, pre_available = load_data(PRE_PATH)
    test_obs, test_available = load_data(TEST_PATH)

    active_vars = sorted(list(VARIABLES.intersection(pre_available).intersection(test_available)))
    if not active_vars:
        raise RuntimeError(
            f"No overlapping variables found.\n"
            f"PRE has: {sorted(pre_available)}\n"
            f"TEST has: {sorted(test_available)}\n"
            f"Requested: {sorted(VARIABLES)}"
        )

    pre_bv = to_array(pre_obs, active_vars)
    test_bv = to_array(test_obs, active_vars)

    mu = pre_bv.mean(axis=0)
    sigma = pre_bv.std(axis=0)
    sigma = np.where(sigma < 1e-12, 1.0, sigma)

    pre_z = (pre_bv - mu) / sigma
    test_z = (test_bv - mu) / sigma

    pre_pred_z = _predict(pre_z, pre_z, drop_self=True)
    test_pred_z = _predict(pre_z, test_z, drop_self=False)

    # Convert predictions back to your (VARIABLE_NORM-normalized) space for plotting
    test_pred = (test_pred_z * sigma) + mu

    test_denorm = denormalize_array(test_bv, active_vars)
    test_pred_denorm = denormalize_array(test_pred, active_vars)

    plot_results(test_denorm, test_pred_denorm, active_vars)

    # Run anomaly detection in z-space (thresholds become sane + comparable across vars)
    anomalies, residual_stats, combined, spe_threshold = detect_anomalies(
        pre_z, pre_pred_z, test_z, test_pred_z, WINDOW_SIZE, active_vars
    )

    plot_anomaly_detection(anomalies, residual_stats, WINDOW_SIZE, active_vars)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted, exiting")
