import collections, datetime, sqlite3, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from aakr import AAKR
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.neighbors import NearestNeighbors

OUTPUT_PATH = "graphs/aakr_model_hicons_6-2_rxtrue_KNN_TMP/"
STEALTH_ATTACK_PATH = "values/attack_sg_hicons_6_rxtrue_2.db"

VARIABLES = {
    "RX_ReactorPower",
    "SG1_Press", 
    "SG2_Press", 
    "SG1_Level", 
    "SG2_Level",
}

WINDOW_SIZE = 100
AAKR_K_NEIGHBORS = 50  # use k-NN reconstruction if > 0, else use standard AAKR transform
SPE_ALPHA = 0.995  # quantile for SPE threshold
MEAN_ALPHA = 0.995  # quantile for mean threshold
STD_ALPHA = 0.995  # quantile for std threshold

PHASE_ORDER = ("pre", "attack", "recovery", "rest", "post")
PHASE_COLORS = {
    "pre": "#d0e6ff",
    "attack": "#ffc2c2",
    "recovery": "#fff3b0",
    "rest": "#e8d5f2",
    "post": "#d1ffd6",
}

PHASE_LABELS = {
    "pre": "Pre",
    "attack": "Attack",
    "recovery": "Recovery",
    "rest": "Rest",
    "post": "Post",
}

VARIABLE_NORM = {
    "CTRL_SG1PressSetpoint": 1e6,
    "CTRL_SG2PressSetpoint": 1e6,
    "SG1_Press": 1e6,
    "SG2_Press": 1e6,
}


def load_data_from_stealth_attack(filepath: str):
    conn = sqlite3.connect(filepath)
    cursor = conn.cursor()
    
    cursor.execute("SELECT ts, phase, rx_power, " \
    "ctrl_sg1_set, ctrl_sg2_set, " \
    "sg1_press, sg2_press, " \
    "sg1_level, sg2_level " \
    "FROM samples ORDER BY ts")
    rows = cursor.fetchall()
    conn.close()
    
    observations = []
    available_vars = set()
    for row in rows:
        ts = row[0]
        phase = row[1]
        rx_power_val = float(row[2])
        ctrl_sg1_set_val = float(row[3])
        ctrl_sg2_set_val = float(row[4])
        sg1_press_real_val = float(row[5])
        sg2_press_real_val = float(row[6])
        sg1_level_real_val = float(row[7])
        sg2_level_real_val = float(row[8])

        dt = datetime.datetime.fromtimestamp(ts)
        observations.append((dt, "RX_ReactorPower", rx_power_val, phase))
        observations.append((dt, "CTRL_SG1PressSetpoint", ctrl_sg1_set_val, phase))
        observations.append((dt, "CTRL_SG2PressSetpoint", ctrl_sg2_set_val, phase))
        observations.append((dt, "SG1_Press", sg1_press_real_val, phase))
        observations.append((dt, "SG2_Press", sg2_press_real_val, phase))
        observations.append((dt, "SG1_Level", sg1_level_real_val, phase))
        observations.append((dt, "SG2_Level", sg2_level_real_val, phase))

        available_vars.update([
            "RX_ReactorPower", "CTRL_SG1PressSetpoint", "CTRL_SG2PressSetpoint",
            "SG1_Press", "SG2_Press", "SG1_Level", "SG2_Level",
        ])
    
    return observations, available_vars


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


def _get_norm(variable: str) -> float:
    if variable in VARIABLE_NORM:
        return VARIABLE_NORM[variable]
    if variable.startswith("ns="):
        short_name = variable.split(";s=")[-1]
        return VARIABLE_NORM.get(short_name, 1)
    return 1


def denormalize_array(arr: np.ndarray, variables: list[str]):
    denorm_arr = arr.copy()
    for i, variable in enumerate(variables):
        denorm_arr[:, i] = denorm_arr[:, i] * _get_norm(variable)
    
    return denorm_arr


def _build_phase_segments(phase_lengths: dict[str, int]):
    segments = []
    start = 0
    for phase in PHASE_ORDER:
        length = int(phase_lengths.get(phase, 0))
        end = start + length
        segments.append((phase, start, end))
        start = end
    return segments


def _draw_phase_regions(ax, segments):
    used_labels = set()
    for phase, start, end in segments:
        if end <= start:
            continue
        color = PHASE_COLORS.get(phase, "#e0e0e0")
        label = PHASE_LABELS.get(phase, phase.title())
        legend_label = label if phase not in used_labels else None
        ax.axvspan(start, end, color=color, alpha=0.12, label=legend_label)
        used_labels.add(phase)
    for _phase, _start, _end in segments[1:]:
        ax.axvline(x=_start, color="#666", linestyle=":", alpha=0.5)


def plot_results(all_phases_data, predicted_data, phase_lengths, variables=None):
    if variables is None:
        variables = VARIABLES
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    segments = _build_phase_segments(phase_lengths)
    
    
    for i, variable in enumerate(variables):            
        fig, ax = plt.subplots(figsize=(12, 5))
        
        x = np.arange(len(all_phases_data))
        values = all_phases_data[:, i]
        ax.plot(x, values, label='Real Observations', alpha=0.7, linewidth=1)
        ax.plot(x, predicted_data[:, i], label='AAKR Expected', color='m', alpha=0.5, linewidth=1, linestyle='--')
        
        _draw_phase_regions(ax, segments)

        # Y-axis formatting: avoid scientific/offset and set limits to cover baseline band and extremes.
        pre_end_idx = phase_lengths.get('pre', len(values))
        pre_slice = values[:pre_end_idx] if pre_end_idx > 0 else values
        if pre_slice.size == 0:
            pre_slice = values
        baseline = float(np.median(pre_slice)) if pre_slice.size else 0.0
        std = float(np.std(pre_slice)) if pre_slice.size else 0.0
        margin = max(3.0 * std, 1e-3)
        zoom_low = baseline - margin
        zoom_high = baseline + margin
        vmin = float(np.min(values)) if values.size else 0.0
        vmax = float(np.max(values)) if values.size else 0.0
        pad = (vmax - vmin) * 0.05
        if pad == 0.0:
            pad = 1e-3
        final_low = min(zoom_low, vmin - pad)
        final_high = max(zoom_high, vmax + pad)
        ax.set_ylim(final_low, final_high)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        ax.yaxis.set_major_formatter(fmt)
        
        ax.set_xlabel('Observation Index')
        ax.set_ylabel('Value')
        ax.set_title(f'{variable}')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        safe_name = variable.replace(';', '_').replace('=', '_')
        plt.savefig(f'{OUTPUT_PATH}aakr_analysis_{safe_name}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)


def plot_anomaly_detection(anomalies, residual_stats, phase_lengths, window_size=30, variables=None):
    if variables is None:
        variables = VARIABLES
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    segments = _build_phase_segments(phase_lengths)
    
    for i, variable in enumerate(variables):  
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        print(f'{variable}')
        
        stats = residual_stats[i]
        anomaly_mask = anomalies[i]
        
        x = np.arange(window_size - 1, len(anomaly_mask) + window_size - 1)
        
        ax_mean = axes[0]
        ax_mean.plot(x, stats['residual_window_mean'], label='Window Mean', linewidth=1)
        ax_mean.axhline(y=stats['mean_threshold'], color='red', linestyle='--', label=f'Threshold ({stats["mean_threshold"]:.4f})', alpha=0.7)
        ax_mean.axhline(y=-stats['mean_threshold'], color='red', linestyle='--', alpha=0.7)
        ax_mean.scatter(x[anomaly_mask], stats['residual_window_mean'][anomaly_mask], color='red', s=20, alpha=0.5, label='Anomaly')
        _draw_phase_regions(ax_mean, segments)
        ax_mean.set_xlabel('Observation Index')
        ax_mean.set_ylabel('Residual Mean')
        ax_mean.set_title(f'{variable} - Mean')
        ax_mean.legend(loc='best')
        ax_mean.grid(True, alpha=0.3)
        
        ax_std = axes[1]
        ax_std.plot(x, stats['residual_window_std'], label='Window Std', linewidth=1)
        ax_std.axhline(y=stats['std_threshold'], color='red', linestyle='--', label=f'Threshold ({stats["std_threshold"]:.4f})', alpha=0.7)
        ax_std.scatter(x[anomaly_mask], stats['residual_window_std'][anomaly_mask], color='red', s=20, alpha=0.5, label='Anomaly')
        _draw_phase_regions(ax_std, segments)
        ax_std.set_xlabel('Observation Index')
        ax_std.set_ylabel('Residual Std')
        ax_std.set_title(f'{variable} - Std')
        ax_std.legend(loc='best')
        ax_std.grid(True, alpha=0.3)
        
        plt.tight_layout()
        safe_name = variable.replace(';', '_').replace('=', '_')
        plt.savefig(f'{OUTPUT_PATH}anomaly_detection_{safe_name}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)


def detect_anomalies(normal_bv, all_phases_bv, predicted_all_bv, window_size=30, variables=None):
    if variables is None:
        variables = VARIABLES

    vars = [v for v in variables]
    indices = [i for i, v in enumerate(variables)]
    
    normal_residual = normal_bv[:, indices] - predicted_all_bv[:len(normal_bv), indices]
    all_residual = all_phases_bv[:, indices] - predicted_all_bv[:, indices]
    
    anomalies = []
    residual_stats = []
    
    spe_normal = np.sum(normal_residual ** 2, axis=1)
    spe_threshold = float(np.quantile(spe_normal, SPE_ALPHA))
    
    for i, variable in enumerate(vars):
        residual_window = sliding_window_view(all_residual[:, i], window_size)
        residual_window_mean = residual_window.mean(axis=1)
        residual_window_std = residual_window.std(axis=1)
        
        # Compute thresholds from normal phase only
        normal_window = sliding_window_view(normal_residual[:, i], window_size)
        mean_th = float(np.quantile(np.abs(normal_window.mean(axis=1)), MEAN_ALPHA))
        std_th = float(np.quantile(normal_window.std(axis=1), STD_ALPHA))
        
        # Flag windows that exceed thresholds
        per_var_flag = (np.abs(residual_window_mean) > mean_th) | (residual_window_std > std_th)
        
        anomalies.append(per_var_flag)
        residual_stats.append({
            'variable': variable,
            'residual_window_mean': residual_window_mean,
            'residual_window_std': residual_window_std,
            'std_threshold': std_th,
            'mean_threshold': mean_th
        })
    
    # SPE-based flags
    spe_all = np.sum(all_residual ** 2, axis=1)
    spe_windowed = spe_all[window_size - 1:]
    spe_flags = spe_windowed > spe_threshold
    
    # Combine per-variable and SPE flags
    per_var_matrix = np.vstack(anomalies)
    combined = spe_flags | np.any(per_var_matrix, axis=0)
    
    return anomalies, residual_stats, combined, spe_threshold


def main():
    all_obs, stealth_vars = load_data_from_stealth_attack(STEALTH_ATTACK_PATH)
    active_vars = sorted(list(VARIABLES & stealth_vars))
    
    pre_obs = [(t, v, val) for (t, v, val, p) in all_obs if p == "pre"]
    attack_obs = [(t, v, val) for (t, v, val, p) in all_obs if p == "attack"]
    recovery_obs = [(t, v, val) for (t, v, val, p) in all_obs if p == "recovery"]
    rest_obs = [(t, v, val) for (t, v, val, p) in all_obs if p == "rest"]
    post_obs = [(t, v, val) for (t, v, val, p) in all_obs if p == "post"]
    
    pre_bv = to_array(pre_obs, active_vars)
    attack_bv = to_array(attack_obs, active_vars)
    recovery_bv = to_array(recovery_obs, active_vars)
    rest_bv = to_array(rest_obs, active_vars) if rest_obs else np.empty((0, len(active_vars)))
    post_bv = to_array(post_obs, active_vars)
    
    all_phases_bv = np.vstack([pre_bv, attack_bv, recovery_bv, rest_bv, post_bv])

    mu = pre_bv.mean(axis=0)
    sigma = pre_bv.std(axis=0)

    # avoid divide-by-zero if any channel is constant in pre
    sigma = np.where(sigma < 1e-12, 1.0, sigma)

    pre_z = (pre_bv - mu) / sigma
    attack_z = (attack_bv - mu) / sigma
    recovery_z = (recovery_bv - mu) / sigma
    rest_z = (rest_bv - mu) / sigma if len(rest_bv) else rest_bv
    post_z = (post_bv - mu) / sigma

    all_phases_z = np.vstack([pre_z, attack_z, recovery_z, rest_z, post_z])

    aakr = AAKR()
    print("[aakr] fitting model...")
    aakr.fit(pre_z)  # fit in z-space
    print("[aakr] fit complete")

    if AAKR_K_NEIGHBORS > 0:
        print(f"[aakr] using k-NN reconstruction (k={AAKR_K_NEIGHBORS})...")

        # +1 so we can drop "self" for PRE points
        n_neighbors = min(AAKR_K_NEIGHBORS + 1, len(pre_z))
        nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(pre_z)

        dists, idxs = nbrs.kneighbors(all_phases_z)
        predicted_all_z = np.zeros_like(all_phases_z)

        for i, (ds, ids) in enumerate(zip(dists, idxs)):
            # ---- Minimal change #2: leave-one-out for PRE ----
            if i < len(pre_z):
                mask = (ids != i)
                ds = ds[mask]
                ids = ids[mask]

            # keep at most k neighbors after dropping self
            if len(ids) > AAKR_K_NEIGHBORS:
                ds = ds[:AAKR_K_NEIGHBORS]
                ids = ids[:AAKR_K_NEIGHBORS]

            w = 1.0 / (ds + 1e-8)
            w = w / w.sum()
            predicted_all_z[i] = (pre_z[ids] * w[:, None]).sum(axis=0)

    else:
        if AAKR_K_NEIGHBORS > 0 and len(pre_z) <= 1:
            print("[aakr] not enough PRE points for kNN leave-one-out; falling back to transform...")
        print("[aakr] using standard AAKR transform...")
        predicted_all_z = aakr.transform(all_phases_z)

    # convert prediction back to your original (normed) space for plotting/denorm
    predicted_all_bv = predicted_all_z * sigma + mu
    
    print("[aakr] prediction complete")
    
    all_phases_denorm = denormalize_array(all_phases_bv, active_vars)
    predicted_all_denorm = denormalize_array(predicted_all_bv, active_vars)
    
    phase_lengths = {
        'pre': len(pre_bv),
        'attack': len(attack_bv),
        'recovery': len(recovery_bv),
        'rest': len(rest_bv),
        'post': len(post_bv)
    }
    
    real_vars = [v for v in active_vars]
    
    anomalies, residual_stats, combined, spe_threshold = detect_anomalies(pre_z, all_phases_z, predicted_all_z, WINDOW_SIZE, active_vars)

    total_flagged = int(np.sum(combined))
    total_windows = len(combined)
    print(f"[aakr] total flagged windows: {total_flagged}/{total_windows}, SPE threshold: {spe_threshold:.4e}")
    
    real_vars = [v for v in active_vars]
    for i, variable in enumerate(real_vars):
        anomaly_count = np.sum(anomalies[i])
        total_var_windows = len(anomalies[i])
        print(f"{variable}: {anomaly_count}/{total_var_windows} windows flagged as anomalous")
    
    plot_results(all_phases_denorm, predicted_all_denorm, phase_lengths, active_vars)
    plot_anomaly_detection(anomalies, residual_stats, phase_lengths, WINDOW_SIZE, active_vars)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted, exiting")
