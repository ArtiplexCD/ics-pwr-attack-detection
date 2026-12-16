# ICS attack and detection on a simulated reactor

A study of a **stealthy false-data-injection attack** against a simulated pressurised water reactor, and an **anomaly-based detector** that catches it. The target is a steam-generator control loop exposed over **OPC UA**; the detector is a kNN reconstruction model (AAKR-style) that learns normal multivariate behaviour and flags observations that break the learned relationships.

> I built this for a third-year secure cyber-physical systems module at Lancaster University (late 2025). The plant is a **teaching simulator**, not a real facility, and the work is defensive: the point is to show that a detector can catch an attack designed to hide from the operator. It's shared as a portfolio piece, so please don't reuse it for assessed work.

## The scenario

An insider who can read and write OPC UA variables wants to **degrade plant output without tripping the plant or alarming the operator**. The attack ramps the steam-generator (SG) pressure setpoints away from nominal while **overwriting the operator-facing SG pressure and level readings** with baseline-centred noise, so the control room keeps seeing normal values while the physical process drifts. Reactor power falls to about 95.7% while the observed state looks stable. This follows the stealthy-attack model of Amin et al. (2010) and Teixeira et al. (2012).

## The detector

A simple range check fails here, because each spoofed value stays individually plausible. Instead the detector models **consistency between variables**. For the monitored vector `[RX_ReactorPower, SG1_Press, SG2_Press, SG1_Level, SG2_Level]`:

1. Standardise each variable using baseline mean and standard deviation.
2. Reconstruct the expected value in z-space with an inverse-distance-weighted **k-nearest-neighbour** model (k = 50) built from baseline data.
3. Take residuals (observed minus reconstructed) over a sliding window of 100 samples.
4. Raise an alarm when a per-variable mean/std residual, or the multivariate squared prediction error (SPE), exceeds a baseline-derived threshold (the 0.995 quantile).

The idea: spoofing each tag with independent noise breaks the normal co-variation between reactor power and the SG readings, and also makes the variance unnaturally low, both of which the reconstruction picks up.

## What the results showed

- **Noisy (obvious) attack:** detected reliably, about 99% precision and 96% recall, with alarms lined up with the attack window.
- **Stealthy attack:** the SG pressure and level channels were detected well even though each value stayed in range. Reactor power was only flagged in the post-attack phase, a genuine weakness: its spoofed residual stayed within tolerance until the attack stopped.
- **Honest limitation found in the detector:** on normal data the water-level channel had a high false-alarm rate (about 84%), and a legitimate setpoint transition (reactor power moved 100% → 90%) set off alarms across all channels. The model is strongly single-state, so it reads a legitimate change of operating point as an anomaly. Modelling multiple normal states would be the fix.
- **Honest limitation found in the attack:** the spoofing used independent Gaussian noise per tag, so its variance was too low and its cross-variable structure was wrong. That's exactly what let the reconstruction detector catch it.

## Files

**Needs the OPC UA simulator** (reads/writes the live server):

| File | Purpose |
|---|---|
| `attack_sg_stealthy.py` | The main phased stealthy attack (baseline → chill → attack with a 400 s ramp → recovery → rest → post), with data collection built in |
| `attack_steam_generator.py` | A simpler setpoint attack from the lab sessions |
| `overwrite_attack.py` | A basic measurement-overwrite attack from the lab sessions |
| `selected_collector.py` | Collects a chosen set of OPC UA nodes to SQLite |
| `historian.py` | Collects every node to SQLite |

**Runs offline** on the collected SQLite databases (no simulator needed):

| File | Purpose |
|---|---|
| `aakr_model_hicons_1.py` | The detector on a single phased dataset, with per-phase plots |
| `aakr_model_hicons_1_metrics.py` | Same, plus precision/recall/F1 written to SQLite |
| `aakr_model_no_phases.py` | The detector with separate baseline and test datasets |
| `aakr_model_no_phases_metrics.py` | Same, with metrics output |
| `graph_plotter.py` | Plots raw tags from a database |

Each script's parameters are globals at the top (database paths, phase durations, window size, k, threshold quantiles, attack biases).

## Running it

```bash
pip install -r requirements.txt
```

The attack and collector scripts talk to the module's **Asherah Nuclear Simulator API** and a running OPC UA server, which were provided for the course and **aren't included here**. They connect to a lab OPC UA endpoint that's hard-coded near the top of each script. Without that environment, the attack and collection scripts won't run.

The detector and plotting scripts only need a SQLite database of collected samples, so they run anywhere once you have one: point `STEALTH_ATTACK_PATH` (or `PRE_PATH` / `TEST_PATH`) at your database and run the script.

## References

- Amin, Litrico, Sastry and Bayen (2010), *Stealthy deception attacks on water SCADA systems*.
- Teixeira, Pérez, Sandberg and Johansson (2012), *Attack models and scenarios for networked control systems*.
- Kim et al. (2025), *Fault Detection Using Auto-Associative Shared Nearest Neighbor Kernel Regression for Industrial Processes*.
