import asyncio
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from asyncua import Client, ua
import ans.ans.constants.opcua as opcua

POLL_INTERVAL_SECONDS = 2
COLLECTION_DURATION_SECONDS = 600
DB_PATH = Path(__file__).resolve().parent / "values" / "full_collections(10min-2sec)2.db"


def write_row(db_path: str, ts: float, node: str, value: str):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("INSERT INTO observations (timestamp, node, value) VALUES (?, ?, ?)",
                     (ts, node, value))
        conn.commit()
    finally:
        conn.close()


async def collector(node, nodeid: str, stop_event: asyncio.Event):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH.as_posix())
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                timestamp TEXT,
                node TEXT,
                value TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    loop = asyncio.get_event_loop()
    while not stop_event.is_set():
        try:
            val = await node.read_value()
        except Exception:
            val = None

        try:
            try:
                fval = float(val)
                if abs(fval - round(fval)) < 1e-9:
                    val_str = str(int(round(fval)))
                else:
                    val_str = str(fval)
            except Exception:
                val_str = repr(val)
            ts = round(datetime.now(timezone.utc).timestamp(), 2)
            await loop.run_in_executor(None, write_row, DB_PATH.as_posix(), ts, nodeid, val_str)
        except Exception:
            pass

        await asyncio.sleep(POLL_INTERVAL_SECONDS)


async def main():
    if DB_PATH.exists():
        print(f"DB already exists at {DB_PATH} [x]exiting.")
        return

    url = "opc.tcp://10.2.1.10:53530/"
    async with Client(url=url) as client:
        try:
            await client.load_data_type_definitions()
        except Exception:
            pass

        attack_sources = []
        for enum_cls in (opcua.AnalogueInput, opcua.AnalogueOutput):
            for member in enum_cls:
                try:
                    nid = opcua.get_nodeid(member)
                except Exception:
                    nid = f"ns=5;s={member.name}"
                attack_sources.append(nid)
        nodeids = list(dict.fromkeys(attack_sources))
        nodes = [(nid, client.get_node(nid)) for nid in nodeids]

        stop_event = asyncio.Event()
        tasks = [asyncio.create_task(collector(node, nid, stop_event)) for nid, node in nodes]

        # Wait for the specified duration, then stop
        await asyncio.sleep(COLLECTION_DURATION_SECONDS)
        stop_event.set()

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Interrupted")
