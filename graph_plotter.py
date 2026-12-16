import sqlite3
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

DB_PATH = "values/attack_steam_generator_overwrite.db"
OUTPUT_DIR = "graphs/CW_lab_attack/"
TABLE = "samples"

VARIABLES = [
    "RX_ReactorPower",
    "CTRL_SG1PressSetpoint",
    "CTRL_SG2PressSetpoint",
    "SG1_Press",
    "SG2_Press",
    "SG1_Level",
    "SG2_Level",
]

COLUMN_MAP = {
    "RX_ReactorPower": "rx_power",
    "CTRL_SG1PressSetpoint": "ctrl_sg1_set",
    "CTRL_SG2PressSetpoint": "ctrl_sg2_set",
    "SG1_Press": "sg1_press",
    "SG2_Press": "sg2_press",
    "SG1_Level": "sg1_level",
    "SG2_Level": "sg2_level",
}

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

def get_available_columns(conn, table):
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in cur.fetchall()}

def normalize_phase(p):
    if p is None:
        return None
    s = str(p).strip().lower()
    return s if s else None

def get_phase_segments(phases):
    if phases is None or len(phases) == 0:
        return []
    segments = []
    cur = phases[0]
    start = 0
    for i in range(1, len(phases)):
        if phases[i] != cur:
            segments.append((cur, start, i))
            cur = phases[i]
            start = i
    segments.append((cur, start, len(phases)))
    return segments

def draw_phase_regions(ax, segments):
    used = set()
    for phase, start, end in segments:
        if end <= start:
            continue
        key = phase if phase is not None else "unknown"
        color = PHASE_COLORS.get(key, "#e0e0e0")
        label = PHASE_LABELS.get(key, "Unknown" if key == "unknown" else key.title())
        ax.axvspan(start, end, color=color, alpha=0.12, label=(label if key not in used else None))
        used.add(key)
    for _, start, _ in segments[1:]:
        ax.axvline(x=start, color="#666", linestyle=":", alpha=0.5)

def get_baseline_slice(values, phases):
    if phases is not None and len(phases) > 0:
        segs = get_phase_segments(phases)
        for ph, s, e in segs:
            if ph == "pre" and e > s:
                return values[s:e]
    n = len(values)
    k = max(1, n // 10)
    return values[:k]

def safe_float(x):
    try:
        if x is None:
            return None
        v = float(x)
        if np.isfinite(v):
            return v
        return None
    except Exception:
        return None

def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cols = get_available_columns(conn, TABLE)

    phase_col = "phase" if "phase" in cols else None
    time_col = "ts" if "ts" in cols else None
    order_expr = time_col if time_col is not None else "rowid"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for variable in VARIABLES:
        db_col = COLUMN_MAP.get(variable, variable)
        if db_col not in cols:
            continue

        select_cols = []
        if time_col is not None:
            select_cols.append(time_col)
        if phase_col is not None:
            select_cols.append(phase_col)
        select_cols.append(db_col)

        q = f"SELECT {', '.join(select_cols)} FROM {TABLE} ORDER BY {order_expr}"
        cur.execute(q)
        rows = cur.fetchall()
        if not rows:
            continue

        raw_phases = []
        raw_vals = []

        for r in rows:
            val = safe_float(r[-1])
            if val is None:
                continue
            raw_vals.append(val)
            if phase_col is not None:
                raw_phases.append(normalize_phase(r[-2]))
            else:
                raw_phases.append(None)

        if len(raw_vals) == 0:
            continue

        values = np.asarray(raw_vals, dtype=float)
        phases = None
        if phase_col is not None:
            phases = np.asarray(raw_phases, dtype=object)

        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(values))
        ax.plot(x, values, alpha=0.7, linewidth=1)

        if phases is not None:
            segments = get_phase_segments(phases)
            if segments:
                draw_phase_regions(ax, segments)

        baseline_slice = get_baseline_slice(values, phases)
        baseline = float(np.median(baseline_slice))
        std = float(np.std(baseline_slice))
        margin = max(3.0 * std, 1e-3)
        zoom_low = baseline - margin
        zoom_high = baseline + margin

        vmin = float(np.min(values))
        vmax = float(np.max(values))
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
        ax.set_title(variable)
        ax.grid(True, alpha=0.3)

        if phases is not None and get_phase_segments(phases):
            ax.legend(loc="best")

        plt.tight_layout()
        safe_name = variable.replace(";", "_").replace("=", "_").replace("/", "_")
        plt.savefig(os.path.join(OUTPUT_DIR, f"plot_{safe_name}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    conn.close()

if __name__ == "__main__":
    main()
