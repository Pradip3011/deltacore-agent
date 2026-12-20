from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal

from app.memory.db import DeltaCoreDB
from app.workers.continual_loop import AutonomousLearningWorker


def _parse_targets(raw: str) -> list[tuple[str, str, str]]:
    # Format: "domain:env_id:regime_sig,domain2:env2:regime2"
    targets: list[tuple[str, str, str]] = []
    for chunk in raw.split(","):
        parts = [p.strip() for p in chunk.split(":")]
        if len(parts) == 3 and all(parts):
            targets.append((parts[0], parts[1], parts[2]))
    if not targets:
        raise ValueError("Expected at least one domain:env_id:regime_signature target.")
    return targets


async def _main(args: argparse.Namespace) -> None:
    db = DeltaCoreDB(args.db_url)
    worker = AutonomousLearningWorker(
        db,
        poll_interval_sec=args.poll_interval,
        min_support=args.min_support,
        min_pass_rate=args.min_pass_rate,
        min_retention_score=args.min_retention,
        min_ood_delta=args.min_ood_delta,
    )
    targets = _parse_targets(args.targets)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    task = asyncio.create_task(worker.serve_forever(targets))
    try:
        await stop_event.wait()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-url", default=os.getenv("DELTACORE_DB_URL", "sqlite:///./workspace/deltacore.db"))
    parser.add_argument("--targets", required=True)
    parser.add_argument("--poll-interval", type=float, default=300.0)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    parser.add_argument("--min-retention", type=float, default=0.90)
    parser.add_argument("--min-ood-delta", type=float, default=-0.05)
    parsed = parser.parse_args()
    try:
        asyncio.run(_main(parsed))
    except KeyboardInterrupt:
        pass