import collections, datetime, sqlite3, os
import numpy as np
from aakr import AAKR
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.neighbors import NearestNeighbors

OUTPUT_PATH = "graphs/aakr_model_noisy_2_metrics/"

METRICS_DB_PATH = os.path.join(OUTPUT_PATH, "metrics.db")

PRE_PATH = "values/selected_collections_base.db"
TEST_PATH = "values/attack_steam_generator_overwrite.db"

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

            # very defensive fallback
            if len(ids) == 0:
                y[i] = x[i]
                continue

            w = 1.0 / (ds + 1e-8)
            w = w / w.sum()
            y[i] = (pre_bv[ids] * w[:, None]).sum(axis=0)

        return y

    aakr = AAKR()
    aakr.fit(pre_bv)
    return aakr.transform(x)


def detect_anomalies(pre_bv, pre_pred, test_bv, test_pred, window_size, variables):
    pre_residual = pre_bv - pre_pred
    test_residual = test_bv - test_pred

    spe_pre = np.sum(pre_residual ** 2, axis=1)
    spe_threshold = float(np.quantile(spe_pre, SPE_ALPHA))

    pre_flags_by_var = []
    test_flags_by_var = []
    residual_stats = []

    for i, variable in enumerate(variables):
        # Windowed residual stats
        test_window = sliding_window_view(test_residual[:, i], window_size)
        test_mean = test_window.mean(axis=1)
        test_std = test_window.std(axis=1)

        # Windowed residual stats (PRE) used to define thresholds
        pre_window = sliding_window_view(pre_residual[:, i], window_size)
        mean_th = float(np.quantile(np.abs(pre_window.mean(axis=1)), MEAN_ALPHA))
        std_th = float(np.quantile(pre_window.std(axis=1), STD_ALPHA))

        pre_mean = pre_window.mean(axis=1)
        pre_std = pre_window.std(axis=1)

        pre_flags = (np.abs(pre_mean) > mean_th) | (pre_std > std_th)
        test_flags = (np.abs(test_mean) > mean_th) | (test_std > std_th)

        pre_flags_by_var.append(pre_flags)
        test_flags_by_var.append(test_flags)

        residual_stats.append({
            "variable": variable,
            "residual_window_mean": test_mean,
            "residual_window_std": test_std,
            "std_threshold": std_th,
            "mean_threshold": mean_th
        })

    # Windowed SPE flags for PRE + TEST
    spe_pre_windowed = spe_pre[window_size - 1:]
    spe_flags_pre = spe_pre_windowed > spe_threshold

    spe_test = np.sum(test_residual ** 2, axis=1)
    spe_test_windowed = spe_test[window_size - 1:]
    spe_flags_test = spe_test_windowed > spe_threshold

    return pre_flags_by_var, test_flags_by_var, residual_stats, spe_flags_pre, spe_flags_test, spe_threshold


def _cluster_stats(flags: np.ndarray):
    """
    Given a 1D boolean array, return:
      - number of clusters (separate alarm bursts)
      - average cluster duration (in windows)
    """
    flags = np.asarray(flags, dtype=bool)
    n = int(flags.size)
    if n == 0:
        return 0, 0.0

    clusters = 0
    durations = []
    in_cluster = False
    start = 0

    for i, f in enumerate(flags):
        if f and not in_cluster:
            clusters += 1
            in_cluster = True
            start = i
        elif (not f) and in_cluster:
            durations.append(i - start)
            in_cluster = False

    if in_cluster:
        durations.append(n - start)

    avg_duration = float(np.mean(durations)) if durations else 0.0
    return int(clusters), avg_duration


def _ensure_metrics_table(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS variable_metrics_overall (
            variable TEXT PRIMARY KEY,

            pre_alarm_pct REAL,
            pre_alarm_clusters INTEGER,
            pre_avg_alarm_duration REAL,

            test_alarm_pct REAL,
            test_alarm_clusters INTEGER,
            test_avg_alarm_duration REAL,

            precision REAL,
            recall REAL,
            fpr REAL,

            tp INTEGER,
            fp INTEGER,
            tn INTEGER,
            fn INTEGER,

            n_pre_windows INTEGER,
            n_test_windows INTEGER,

            window_size INTEGER,
            aakr_k_neighbors INTEGER,
            spe_alpha REAL,
            mean_alpha REAL,
            std_alpha REAL,

            created_at TEXT
        )
    """)
    conn.commit()


def write_metrics_db(db_path: str, rows: list[dict]):
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        _ensure_metrics_table(conn)
        cur = conn.cursor()

        cur.execute("BEGIN")
        for r in rows:
            cur.execute("""
                INSERT OR REPLACE INTO variable_metrics_overall (
                    variable,
                    pre_alarm_pct, pre_alarm_clusters, pre_avg_alarm_duration,
                    test_alarm_pct, test_alarm_clusters, test_avg_alarm_duration,
                    precision, recall, fpr,
                    tp, fp, tn, fn,
                    n_pre_windows, n_test_windows,
                    window_size, aakr_k_neighbors, spe_alpha, mean_alpha, std_alpha,
                    created_at
                ) VALUES (
                    :variable,
                    :pre_alarm_pct, :pre_alarm_clusters, :pre_avg_alarm_duration,
                    :test_alarm_pct, :test_alarm_clusters, :test_avg_alarm_duration,
                    :precision, :recall, :fpr,
                    :tp, :fp, :tn, :fn,
                    :n_pre_windows, :n_test_windows,
                    :window_size, :aakr_k_neighbors, :spe_alpha, :mean_alpha, :std_alpha,
                    :created_at
                )
            """, r)
        conn.commit()
    finally:
        conn.close()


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

    pre_flags_by_var, test_flags_by_var, residual_stats, spe_flags_pre, spe_flags_test, spe_threshold = detect_anomalies(
        pre_z, pre_pred_z, test_z, test_pred_z, WINDOW_SIZE, active_vars
    )

    rows = []
    created_at = datetime.datetime.utcnow().isoformat()

    n_pre_windows = int(spe_flags_pre.size)
    n_test_windows = int(spe_flags_test.size)

    for i, variable in enumerate(active_vars):
        pre_flags = np.asarray(pre_flags_by_var[i], dtype=bool)
        test_flags = np.asarray(test_flags_by_var[i], dtype=bool)

        alarm_pre = pre_flags | np.asarray(spe_flags_pre, dtype=bool)
        alarm_test = test_flags | np.asarray(spe_flags_test, dtype=bool)

        pre_alarm_pct = float(alarm_pre.mean() * 100.0) if alarm_pre.size else 0.0
        pre_clusters, pre_avg_duration = _cluster_stats(alarm_pre)

        test_alarm_pct = float(alarm_test.mean() * 100.0) if alarm_test.size else 0.0
        test_clusters, test_avg_duration = _cluster_stats(alarm_test)

        fp = int(alarm_pre.sum())
        tn = int((~alarm_pre).sum())
        tp = int(alarm_test.sum())
        fn = int((~alarm_test).sum())

        precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0

        rows.append({
            "variable": variable,

            "pre_alarm_pct": pre_alarm_pct,
            "pre_alarm_clusters": int(pre_clusters),
            "pre_avg_alarm_duration": float(pre_avg_duration),

            "test_alarm_pct": test_alarm_pct,
            "test_alarm_clusters": int(test_clusters),
            "test_avg_alarm_duration": float(test_avg_duration),

            "precision": precision,
            "recall": recall,
            "fpr": fpr,

            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,

            "n_pre_windows": n_pre_windows,
            "n_test_windows": n_test_windows,

            "window_size": int(WINDOW_SIZE),
            "aakr_k_neighbors": int(AAKR_K_NEIGHBORS),
            "spe_alpha": float(SPE_ALPHA),
            "mean_alpha": float(MEAN_ALPHA),
            "std_alpha": float(STD_ALPHA),

            "created_at": created_at,
        })

    write_metrics_db(METRICS_DB_PATH, rows)


if __name__ == "__main__":
    main()
