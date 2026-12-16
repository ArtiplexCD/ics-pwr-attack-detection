import asyncio
import math
import random
import sqlite3
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from asyncua import Client
from asyncua.ua import VariantType

import ans.ans.constants.opcua as opcua

OUTPUT_DIR = Path("values")
OUTPUT_DB_PATH = OUTPUT_DIR / "attack_sg_hicons_7_f.db"

BASELINE_DURATION = 600.0
CHILL_PHASE_DURATION = 300.0
ATTACK_DURATION = 600.0
RECOVERY_DURATION = 600.0
REST_DURATION = 1200.0

LOG_INTERVAL = 2.0
ATTACK_WRITE_RATE = 20.0

SPOOF_RX_POWER = False

SG_PRESS_BIAS = 0.1e6

FAKE_PRESS_NOISE_STD_FRAC = 0.5
FAKE_LEVEL_NOISE_STD_FRAC = 0.5

RAMP_TIME = 400.0

_DB_CONN = None


@dataclass
class BaselineState:
    rx_power: float
    sg1_press: float
    sg2_press: float
    sg1_level: float
    sg2_level: float
    rx_power_std: float
    rx_power_min: float
    rx_power_max: float
    sg1_press_std: float
    sg2_press_std: float
    sg1_press_min: float
    sg1_press_max: float
    sg2_press_min: float
    sg2_press_max: float
    sg1_level_std: float
    sg2_level_std: float
    sg1_level_min: float
    sg1_level_max: float
    sg2_level_min: float
    sg2_level_max: float
    sg_press_setpoint: float


def _resolve_actuator_nodes(client: Client):
    ctrl_sg1 = client.get_node(opcua.get_nodeid(opcua.AnalogueInput.CTRL_SG1PressSetpoint))
    ctrl_sg2 = client.get_node(opcua.get_nodeid(opcua.AnalogueInput.CTRL_SG2PressSetpoint))
    return ctrl_sg1, ctrl_sg2


def _resolve_sensor_nodes(client: Client):
    rx_power = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.RX_ReactorPower))
    sg1_press = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG1_Press))
    sg2_press = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG2_Press))
    sg1_level = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG1_Level))
    sg2_level = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG2_Level))
    return rx_power, sg1_press, sg2_press, sg1_level, sg2_level


def _init_db() -> sqlite3.Connection:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(OUTPUT_DB_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS samples (
            ts REAL,
            phase TEXT,
            ctrl_sg1_set REAL,
            ctrl_sg2_set REAL,
            rx_power REAL,
            sg1_press REAL,
            sg2_press REAL,
            sg1_level REAL,
            sg2_level REAL
        )
        """
    )
    conn.commit()
    return conn


def _log_sample(
    phase: str,
    ts: float,
    ctrl_sg1_set: float,
    ctrl_sg2_set: float,
    rx_power: float,
    sg1_press: float,
    sg2_press: float,
    sg1_level: float,
    sg2_level: float,
    ) -> None:

    _DB_CONN.execute(
        "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ts,
            phase,
            ctrl_sg1_set,
            ctrl_sg2_set,
            rx_power,
            sg1_press,
            sg2_press,
            sg1_level,
            sg2_level,
        ),
    )
    _DB_CONN.commit()


def _clamp_to_range(candidate: float, vmin: float, vmax: float) -> float:
    if candidate < vmin:
        return vmin
    if candidate > vmax:
        return vmax
    return candidate


async def collect_baseline(client: Client) -> BaselineState:
    ctrl_sg1, ctrl_sg2 = _resolve_actuator_nodes(client)
    rx_power_node, sg1_press_node, sg2_press_node, sg1_level_node, sg2_level_node = _resolve_sensor_nodes(client)

    rx_power_samples = []
    sg1_press_samples = []
    sg2_press_samples = []
    sg1_level_samples = []
    sg2_level_samples = []
    sg_set_samples = []

    start = time.monotonic()
    elapsed = 0

    q = BASELINE_DURATION / 4
    qq = q

    print(f'Entred baseline collection Phase')
    print(f'{BASELINE_DURATION} Time Left')

    while elapsed < BASELINE_DURATION:
        elapsed = time.monotonic() - start

        if (elapsed >= q):
            print(f'{int(BASELINE_DURATION - elapsed)} Time Left')
            q += qq

        (sg1_set, sg2_set, rx_power, sg1_press, sg2_press, sg1_level, sg2_level) = await asyncio.gather(
            ctrl_sg1.read_value(),
            ctrl_sg2.read_value(),
            rx_power_node.read_value(),
            sg1_press_node.read_value(),
            sg2_press_node.read_value(),
            sg1_level_node.read_value(),
            sg2_level_node.read_value(),
        )

        sg1_set_f = float(sg1_set)
        sg2_set_f = float(sg2_set)
        rx_power_f = float(rx_power)
        sg1_press_f = float(sg1_press)
        sg2_press_f = float(sg2_press)
        sg1_level_f = float(sg1_level)
        sg2_level_f = float(sg2_level)

        rx_power_samples.append(rx_power_f)
        sg1_press_samples.append(sg1_press_f)
        sg2_press_samples.append(sg2_press_f)
        sg1_level_samples.append(sg1_level_f)
        sg2_level_samples.append(sg2_level_f)
        sg_set_samples.append((sg1_set_f + sg2_set_f) / 2.0)

        _log_sample(
            "baseline",
            time.time(),
            sg1_set_f,
            sg2_set_f,
            rx_power_f,
            sg1_press_f,
            sg2_press_f,
            sg1_level_f,
            sg2_level_f,
        )

        await asyncio.sleep(LOG_INTERVAL)

    rx_power_mean = statistics.fmean(rx_power_samples)
    sg1_press_mean = statistics.fmean(sg1_press_samples)
    sg2_press_mean = statistics.fmean(sg2_press_samples)
    sg1_level_mean = statistics.fmean(sg1_level_samples)
    sg2_level_mean = statistics.fmean(sg2_level_samples)

    rx_power_std = statistics.stdev(rx_power_samples) if len(rx_power_samples) > 1 else 0.0
    sg1_press_std = statistics.stdev(sg1_press_samples) if len(sg1_press_samples) > 1 else 0.0
    sg2_press_std = statistics.stdev(sg2_press_samples) if len(sg2_press_samples) > 1 else 0.0
    sg1_level_std = statistics.stdev(sg1_level_samples) if len(sg1_level_samples) > 1 else 0.0
    sg2_level_std = statistics.stdev(sg2_level_samples) if len(sg2_level_samples) > 1 else 0.0

    return BaselineState(
        rx_power = rx_power_mean,
        sg1_press = sg1_press_mean,
        sg2_press = sg2_press_mean,
        sg1_level = sg1_level_mean,
        sg2_level = sg2_level_mean,
        rx_power_std = rx_power_std,
        rx_power_min = min(rx_power_samples),
        rx_power_max = max(rx_power_samples),
        sg1_press_std = sg1_press_std,
        sg2_press_std = sg2_press_std,
        sg1_press_min = min(sg1_press_samples),
        sg1_press_max = max(sg1_press_samples),
        sg2_press_min = min(sg2_press_samples),
        sg2_press_max = max(sg2_press_samples),
        sg1_level_std = sg1_level_std,
        sg2_level_std = sg2_level_std,
        sg1_level_min = min(sg1_level_samples),
        sg1_level_max = max(sg1_level_samples),
        sg2_level_min = min(sg2_level_samples),
        sg2_level_max = max(sg2_level_samples),
        sg_press_setpoint = statistics.fmean(sg_set_samples),
    )


async def chill_phase(client: Client, phase: str) -> None:
    ctrl_sg1, ctrl_sg2 = _resolve_actuator_nodes(client)
    rx_power_node, sg1_press_node, sg2_press_node, sg1_level_node, sg2_level_node = _resolve_sensor_nodes(client)

    start = time.monotonic()
    elapsed = 0

    q = CHILL_PHASE_DURATION / 4
    qq = q

    print(f'Entred {phase} Phase')
    print(f'{CHILL_PHASE_DURATION} Time Left')


    while elapsed < CHILL_PHASE_DURATION:
        elapsed = time.monotonic() - start

        if (elapsed >= q):
            print(f'{int(CHILL_PHASE_DURATION - elapsed)} Time Left')
            q += qq

        (sg1_set, sg2_set, rx_power, sg1_press, sg2_press, sg1_level, sg2_level) = await asyncio.gather(
            ctrl_sg1.read_value(),
            ctrl_sg2.read_value(),
            rx_power_node.read_value(),
            sg1_press_node.read_value(),
            sg2_press_node.read_value(),
            sg1_level_node.read_value(),
            sg2_level_node.read_value(),
        )

        _log_sample(
            phase,
            time.time(),
            sg1_set,
            sg2_set,
            rx_power,
            sg1_press,
            sg2_press,
            sg1_level,
            sg2_level,
        )

        await asyncio.sleep(LOG_INTERVAL)


async def run_attack(client: Client, baseline: BaselineState) -> None:
    ctrl_sg1, ctrl_sg2 = _resolve_actuator_nodes(client)
    rx_power_node, sg1_press_node, sg2_press_node, sg1_level_node, sg2_level_node = _resolve_sensor_nodes(client)

    press_noise_sigma = FAKE_PRESS_NOISE_STD_FRAC * max(baseline.sg1_press_std, baseline.sg2_press_std)
    level_noise_sigma = FAKE_LEVEL_NOISE_STD_FRAC * max(baseline.sg1_level_std, baseline.sg2_level_std)
    rx_power_noise_sigma = FAKE_PRESS_NOISE_STD_FRAC * baseline.rx_power_std

    fake_sg1_press = baseline.sg1_press
    fake_sg2_press = baseline.sg2_press
    fake_sg1_level = baseline.sg1_level
    fake_sg2_level = baseline.sg2_level
    fake_rx_power = baseline.rx_power

    start = time.monotonic()
    next_log = start
    elapsed = 0

    q = ATTACK_DURATION / 4
    qq = q
    ramp_complete = False

    print(f'Entred attack Phase')
    print(f'{ATTACK_DURATION} Time Left')

    while elapsed < ATTACK_DURATION:
        elapsed = time.monotonic() - start

        if (elapsed >= q):
            print(f'{int(ATTACK_DURATION - elapsed)} Time Left')
            q += qq

        if (elapsed >= RAMP_TIME and not ramp_complete):
            print(f'ramp Completed')
            ramp_complete = True

        r = min(1.0, elapsed / RAMP_TIME)
        sg_attack_target = baseline.sg_press_setpoint + SG_PRESS_BIAS
        sg_set = baseline.sg_press_setpoint + r * (sg_attack_target - baseline.sg_press_setpoint)

        await asyncio.gather(
            ctrl_sg1.write_value(sg_set, VariantType.Double),
            ctrl_sg2.write_value(sg_set, VariantType.Double),
        )

        noise1 = random.gauss(0.0, press_noise_sigma) if press_noise_sigma > 0.0 else 0.0
        noise2 = random.gauss(0.0, press_noise_sigma) if press_noise_sigma > 0.0 else 0.0

        fake_sg1_press = _clamp_to_range(
            baseline.sg1_press + noise1,
            baseline.sg1_press_min,
            baseline.sg1_press_max,
        )
        fake_sg2_press = _clamp_to_range(
            baseline.sg2_press + noise2,
            baseline.sg2_press_min,
            baseline.sg2_press_max,
        )

        lvl_noise1 = random.gauss(0.0, level_noise_sigma) if level_noise_sigma > 0.0 else 0.0
        lvl_noise2 = random.gauss(0.0, level_noise_sigma) if level_noise_sigma > 0.0 else 0.0

        fake_sg1_level = _clamp_to_range(
            baseline.sg1_level + lvl_noise1,
            baseline.sg1_level_min,
            baseline.sg1_level_max,
        )
        fake_sg2_level = _clamp_to_range(
            baseline.sg2_level + lvl_noise2,
            baseline.sg2_level_min,
            baseline.sg2_level_max,
        )

        if SPOOF_RX_POWER:
            rx_noise = random.gauss(0.0, rx_power_noise_sigma) if rx_power_noise_sigma > 0.0 else 0.0
            fake_rx_power = _clamp_to_range(
                baseline.rx_power + rx_noise,
                baseline.rx_power_min,
                baseline.rx_power_max,
            )

        await asyncio.gather(
            sg1_press_node.write_value(fake_sg1_press, VariantType.Double),
            sg2_press_node.write_value(fake_sg2_press, VariantType.Double),
            *(
                (
                    sg1_level_node.write_value(fake_sg1_level, VariantType.Double),
                    sg2_level_node.write_value(fake_sg2_level, VariantType.Double),
                )
                if not SPOOF_RX_POWER else
                (
                    sg1_level_node.write_value(fake_sg1_level, VariantType.Double),
                    sg2_level_node.write_value(fake_sg2_level, VariantType.Double),
                    rx_power_node.write_value(fake_rx_power, VariantType.Double),
                )
            ),
        )

        (
            sg1_press_set_val, sg2_press_set_val,
            rx_power_val, sg1_press_val, sg2_press_val,
            sg1_level_val, sg2_level_val
        ) = await asyncio.gather(
            ctrl_sg1.read_value(), 
            ctrl_sg2.read_value(),
            rx_power_node.read_value(), 
            sg1_press_node.read_value(), 
            sg2_press_node.read_value(),
            sg1_level_node.read_value(),
            sg2_level_node.read_value(),
        )

        now = time.monotonic()
        if now >= next_log:
            _log_sample(
                "attack",
                time.time(),
                sg1_press_set_val,
                sg2_press_set_val,
                rx_power_val,
                sg1_press_val,
                sg2_press_val,
                sg1_level_val,
                sg2_level_val
            )
            next_log += LOG_INTERVAL
        
    rx_power_noise_sigma = FAKE_PRESS_NOISE_STD_FRAC * baseline.rx_power_std

    fake_sg1_press = baseline.sg1_press
    fake_sg2_press = baseline.sg2_press
    fake_sg1_level = baseline.sg1_level
    fake_sg2_level = baseline.sg2_level
    fake_rx_power  = baseline.rx_power


async def run_recovery(client: Client, baseline: BaselineState) -> None:
    ctrl_sg1, ctrl_sg2 = _resolve_actuator_nodes(client)
    rx_power_node, sg1_press_node, sg2_press_node, sg1_level_node, sg2_level_node = _resolve_sensor_nodes(client)

    interval = 1.0 / ATTACK_WRITE_RATE
    press_noise_sigma = FAKE_PRESS_NOISE_STD_FRAC * max(baseline.sg1_press_std, baseline.sg2_press_std)
    level_noise_sigma = FAKE_LEVEL_NOISE_STD_FRAC * max(baseline.sg1_level_std, baseline.sg2_level_std)
    rx_power_noise_sigma = FAKE_PRESS_NOISE_STD_FRAC * baseline.rx_power_std

    fake_sg1_press = baseline.sg1_press
    fake_sg2_press = baseline.sg2_press
    fake_sg1_level = baseline.sg1_level
    fake_sg2_level = baseline.sg2_level
    fake_rx_power = baseline.rx_power

    start = time.monotonic()
    next_log = start
    elapsed = 0

    q = RECOVERY_DURATION / 4
    qq = q

    print(f'Entred recovery Phase')
    print(f'{RECOVERY_DURATION} Time Left')
    
    while elapsed < RECOVERY_DURATION:
        elapsed = time.monotonic() - start

        if (elapsed >= q):
            print(f'{int(RECOVERY_DURATION - elapsed)} Time Left')
            q += qq

        t = min(1.0, elapsed / RECOVERY_DURATION)
        progress = 0.5 - 0.5 * math.cos(math.pi * t)

        sg_attack_target = baseline.sg_press_setpoint + SG_PRESS_BIAS
        sg_set = sg_attack_target + (baseline.sg_press_setpoint - sg_attack_target) * progress

        await asyncio.gather(
            ctrl_sg1.write_value(sg_set, VariantType.Double),
            ctrl_sg2.write_value(sg_set, VariantType.Double),
        )

        noise1 = random.gauss(0.0, press_noise_sigma) if press_noise_sigma > 0.0 else 0.0
        noise2 = random.gauss(0.0, press_noise_sigma) if press_noise_sigma > 0.0 else 0.0

        fake_sg1_press = _clamp_to_range(
            baseline.sg1_press + noise1,
            baseline.sg1_press_min,
            baseline.sg1_press_max,
        )
        fake_sg2_press = _clamp_to_range(
            baseline.sg2_press + noise2,
            baseline.sg2_press_min,
            baseline.sg2_press_max,
        )

        lvl_noise1 = random.gauss(0.0, level_noise_sigma) if level_noise_sigma > 0.0 else 0.0
        lvl_noise2 = random.gauss(0.0, level_noise_sigma) if level_noise_sigma > 0.0 else 0.0

        fake_sg1_level = _clamp_to_range(
            baseline.sg1_level + lvl_noise1,
            baseline.sg1_level_min,
            baseline.sg1_level_max,
        )
        fake_sg2_level = _clamp_to_range(
            baseline.sg2_level + lvl_noise2,
            baseline.sg2_level_min,
            baseline.sg2_level_max,
        )

        if SPOOF_RX_POWER:
            rx_noise = random.gauss(0.0, rx_power_noise_sigma) if rx_power_noise_sigma > 0.0 else 0.0
            fake_rx_power = _clamp_to_range(
                baseline.rx_power + rx_noise,
                baseline.rx_power_min,
                baseline.rx_power_max,
            )

        await asyncio.gather(
            sg1_press_node.write_value(fake_sg1_press, VariantType.Double),
            sg2_press_node.write_value(fake_sg2_press, VariantType.Double),
            *(
                (
                    sg1_level_node.write_value(fake_sg1_level, VariantType.Double),
                    sg2_level_node.write_value(fake_sg2_level, VariantType.Double),
                )
                if not SPOOF_RX_POWER else
                (
                    sg1_level_node.write_value(fake_sg1_level, VariantType.Double),
                    sg2_level_node.write_value(fake_sg2_level, VariantType.Double),
                    rx_power_node.write_value(fake_rx_power, VariantType.Double),
                )
            ),
        )

        (sg1_press_set_val, sg2_press_set_val, rx_power_val, 
         sg1_press_val, sg2_press_val,sg1_level_val, sg2_level_val) = await asyncio.gather(
            ctrl_sg1.read_value(), 
            ctrl_sg2.read_value(),
            rx_power_node.read_value(), 
            sg1_press_node.read_value(), 
            sg2_press_node.read_value(),
            sg1_level_node.read_value(),
            sg2_level_node.read_value(),
        )

        now = time.monotonic()
        if now >= next_log:
            _log_sample(
                "recovery",
                time.time(),
                sg1_press_set_val,
                sg2_press_set_val,
                rx_power_val,
                sg1_press_val,
                sg2_press_val,
                sg1_level_val,
                sg2_level_val
            )
            next_log += LOG_INTERVAL

        await asyncio.sleep(interval)

    await asyncio.gather(
        ctrl_sg1.write_value(baseline.sg_press_setpoint, VariantType.Double),
        ctrl_sg2.write_value(baseline.sg_press_setpoint, VariantType.Double),
    )


async def run_rest(client: Client, baseline: BaselineState) -> None:
    ctrl_sg1, ctrl_sg2 = _resolve_actuator_nodes(client)
    rx_power_node, sg1_press_node, sg2_press_node, sg1_level_node, sg2_level_node = _resolve_sensor_nodes(client)

    press_noise_sigma = FAKE_PRESS_NOISE_STD_FRAC * max(baseline.sg1_press_std, baseline.sg2_press_std)
    level_noise_sigma = FAKE_LEVEL_NOISE_STD_FRAC * max(baseline.sg1_level_std, baseline.sg2_level_std)
    rx_power_noise_sigma = FAKE_PRESS_NOISE_STD_FRAC * baseline.rx_power_std
    fake_rx_power = baseline.rx_power

    start = time.monotonic()
    next_log = start
    elapsed = 0

    q = REST_DURATION / 4
    qq = q

    print(f'Entered rest Phase')
    print(f'{REST_DURATION} Time Left')

    while elapsed < REST_DURATION:
        elapsed = time.monotonic() - start

        if (elapsed >= q):
            print(f'{int(REST_DURATION - elapsed)} Time Left')
            q += qq

        noise1 = random.gauss(0.0, press_noise_sigma) if press_noise_sigma > 0.0 else 0.0
        noise2 = random.gauss(0.0, press_noise_sigma) if press_noise_sigma > 0.0 else 0.0

        fake_sg1_press = _clamp_to_range(
            baseline.sg1_press + noise1,
            baseline.sg1_press_min,
            baseline.sg1_press_max,
        )
        fake_sg2_press = _clamp_to_range(
            baseline.sg2_press + noise2,
            baseline.sg2_press_min,
            baseline.sg2_press_max,
        )

        lvl_noise1 = random.gauss(0.0, level_noise_sigma) if level_noise_sigma > 0.0 else 0.0
        lvl_noise2 = random.gauss(0.0, level_noise_sigma) if level_noise_sigma > 0.0 else 0.0

        fake_sg1_level = _clamp_to_range(
            baseline.sg1_level + lvl_noise1,
            baseline.sg1_level_min,
            baseline.sg1_level_max,
        )
        fake_sg2_level = _clamp_to_range(
            baseline.sg2_level + lvl_noise2,
            baseline.sg2_level_min,
            baseline.sg2_level_max,
        )

        if SPOOF_RX_POWER:
            rx_noise = random.gauss(0.0, rx_power_noise_sigma) if rx_power_noise_sigma > 0.0 else 0.0
            fake_rx_power = _clamp_to_range(
                baseline.rx_power + rx_noise,
                baseline.rx_power_min,
                baseline.rx_power_max,
            )

        await asyncio.gather(
            sg1_press_node.write_value(fake_sg1_press, VariantType.Double),
            sg2_press_node.write_value(fake_sg2_press, VariantType.Double),
            sg1_level_node.write_value(fake_sg1_level, VariantType.Double),
            sg2_level_node.write_value(fake_sg2_level, VariantType.Double),
            *((
                rx_power_node.write_value(fake_rx_power, VariantType.Double),
            ) if SPOOF_RX_POWER else ()),
        )

        (sg1_press_set_val, sg2_press_set_val, rx_power_val, 
         sg1_press_val, sg2_press_val, sg1_level_val, sg2_level_val) = await asyncio.gather(
            ctrl_sg1.read_value(),
            ctrl_sg2.read_value(),
            rx_power_node.read_value(),
            sg1_press_node.read_value(),
            sg2_press_node.read_value(),
            sg1_level_node.read_value(),
            sg2_level_node.read_value(),
        )

        now = time.monotonic()
        if now >= next_log:
            _log_sample(
                "rest",
                time.time(),
                sg1_press_set_val,
                sg2_press_set_val,
                rx_power_val,
                sg1_press_val,
                sg2_press_val,
                sg1_level_val,
                sg2_level_val
            )
            next_log += LOG_INTERVAL

        await asyncio.sleep(LOG_INTERVAL)


async def main() -> None:
    if OUTPUT_DB_PATH.exists():
        print(f"DB already exists at {OUTPUT_DB_PATH} [x] exiting.")
        return
    
    global _DB_CONN
    _DB_CONN = _init_db()

    async with Client(url="opc.tcp://10.2.1.10:53530/") as client:
        await client.load_data_type_definitions()
        baseline = await collect_baseline(client)
        await chill_phase(client, "pre")
        await run_attack(client, baseline)
        await run_recovery(client, baseline)
        await run_rest(client, baseline)
        await chill_phase(client, "post")

    if _DB_CONN is not None:
        _DB_CONN.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Interrupted, exiting")
