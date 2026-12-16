import asyncio
import sqlite3
import time
from pathlib import Path

from asyncua import Client
import ans.ans.constants.opcua as opcua

SELECT_KEYS = [
    "RX_ReactorPower",
    "CTRL_SG2PressSetpoint",
    "CTRL_SG1PressSetpoint",
    "SG1_Press",
    "SG2_Press",
    "SG1_Level",
    "SG2_Level",
]

POLL_INTERVAL_SECONDS = 2
COLLECTION_DURATION_SECONDS = 1800

OUTPUT_DIR = Path("values")
OUTPUT_DB_PATH = OUTPUT_DIR / "selected_collections_nb.db"

_DB_CONN: sqlite3.Connection | None = None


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
    if _DB_CONN is None:
        return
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


async def main():
    global _DB_CONN
    _DB_CONN = _init_db()

    url = "opc.tcp://10.2.1.10:53530/"
    async with Client(url=url) as client:
        try:
            await client.load_data_type_definitions()
        except Exception:
            pass

        ctrl_sg1_node = client.get_node(opcua.get_nodeid(opcua.AnalogueInput.CTRL_SG1PressSetpoint))
        ctrl_sg2_node = client.get_node(opcua.get_nodeid(opcua.AnalogueInput.CTRL_SG2PressSetpoint))
        rx_power_node = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.RX_ReactorPower))
        sg1_press_node = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG1_Press))
        sg2_press_node = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG2_Press))
        sg1_level_node = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG1_Level))
        sg2_level_node = client.get_node(opcua.get_nodeid(opcua.AnalogueOutput.SG2_Level))

        start = time.monotonic()
        elapsed = 0
        t1 = True
        t2 = True
        while elapsed < COLLECTION_DURATION_SECONDS:
            elapsed = time.monotonic() - start

            if elapsed >= (COLLECTION_DURATION_SECONDS/3) and t1:
                print(f"{COLLECTION_DURATION_SECONDS - elapsed} time Left 1/3") 
                t1 = False
            
            if elapsed >= (COLLECTION_DURATION_SECONDS/3)*2 and t2:
                print(f"{COLLECTION_DURATION_SECONDS - elapsed} time Left 2/3") 
                t2 = False

            (
                ctrl_sg1,
                ctrl_sg2,
                rx_power,
                sg1_press,
                sg2_press,
                sg1_level,
                sg2_level,
            ) = await asyncio.gather(
                ctrl_sg1_node.read_value(),
                ctrl_sg2_node.read_value(),
                rx_power_node.read_value(),
                sg1_press_node.read_value(),
                sg2_press_node.read_value(),
                sg1_level_node.read_value(),
                sg2_level_node.read_value(),
            )

            _log_sample(
                "collect",
                time.time(),
                float(ctrl_sg1) if ctrl_sg1 is not None else 0.0,
                float(ctrl_sg2) if ctrl_sg2 is not None else 0.0,
                float(rx_power) if rx_power is not None else 0.0,
                float(sg1_press) if sg1_press is not None else 0.0,
                float(sg2_press) if sg2_press is not None else 0.0,
                float(sg1_level) if sg1_level is not None else 0.0,
                float(sg2_level) if sg2_level is not None else 0.0,
            )

            await asyncio.sleep(POLL_INTERVAL_SECONDS)

    if _DB_CONN is not None:
        _DB_CONN.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Interrupted")
