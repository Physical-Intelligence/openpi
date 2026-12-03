"""Replay two observation streams against an OpenPI WebSocket server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
from statistics import median
import time

import numpy as np
from openpi_client import websocket_client_policy


class ScriptedPolicy:
    def infer(self, obs):
        time.sleep(0.045)
        return {"actions": np.full((10, 7), obs["stream"], dtype=np.float32)}

    def infer_batch(self, observations):
        time.sleep(0.055)
        return [{"actions": np.full((10, 7), obs["stream"], dtype=np.float32)} for obs in observations]


def serve(args):
    from openpi.serving import websocket_policy_server

    if args.checkpoint:
        import jax

        from openpi.policies import policy_config
        from openpi.training import config

        assert jax.default_backend() == "gpu", jax.devices()
        print(jax.devices(), flush=True)
        policy = policy_config.create_trained_policy(config.get_config("pi05_libero"), args.checkpoint)
    else:
        policy = ScriptedPolicy()

    server = websocket_policy_server.WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port)
    server.serve_forever()


def make_observations():
    rng = np.random.default_rng(2389)
    return [
        {
            "stream": stream,
            "observation/state": np.zeros(8, dtype=np.float32),
            "observation/image": rng.integers(256, size=(224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": rng.integers(256, size=(224, 224, 3), dtype=np.uint8),
            "prompt": "pick up the cup",
        }
        for stream in range(2)
    ]


def sleep_until(target):
    time.sleep(max(0.0, target - time.monotonic()))


def query(client, observations, stream_ids, ready_at, mode, scripted):
    sleep_until(max(ready_at))
    sent_at = time.monotonic()
    replies = client.infer_batch(observations) if mode == "batch" else [client.infer(observations[0])]
    received_at = time.monotonic()
    assert len(replies) == len(stream_ids)
    rows = []
    for stream, ready, reply in zip(stream_ids, ready_at, replies, strict=True):
        actions = reply["actions"]
        assert actions.ndim == 2
        assert actions.shape[1] == 7
        assert actions.shape[0] > 0
        assert np.isfinite(actions).all()
        if scripted:
            assert np.all(actions == stream)
        rows.append(
            {
                "stream": stream,
                "ready": ready,
                "sent": sent_at,
                "received": received_at,
                "server_infer_ms": reply["server_timing"]["infer_ms"],
            }
        )
    return rows


def missed_deadline(received_at, due_at):
    return received_at > due_at


def summarize(rows, deadline):
    latencies = sorted((row["received"] - row["ready"]) * 1000 for row in rows)
    return {
        "count": len(latencies),
        "p50_ms": round(median(latencies), 2),
        "p95_ms": round(latencies[math.ceil(0.95 * len(latencies)) - 1], 2),
        "on_time": sum(not missed_deadline(row["received"], row["ready"] + deadline) for row in rows),
    }


def replay(args):
    observations = make_observations()
    period = args.period_ms / 1000
    stagger = args.stagger_ms / 1000
    deadline = args.deadline_ms / 1000
    batch = args.mode == "batch"
    if batch and not callable(getattr(websocket_client_policy.WebsocketClientPolicy, "infer_batch", None)):
        raise SystemExit("Batch mode requires a client and server with infer_batch support (OpenPI PR #1103).")
    with ExitStack() as connections, ThreadPoolExecutor(max_workers=2) as pool:
        clients = []
        for _ in range(1 if batch else 2):
            client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
            clients.append(client)
            # The upstream client has no public close method.
            connections.callback(client._ws.close)  # noqa: SLF001

        def submit_pair(start):
            if batch:
                return [
                    pool.submit(
                        query, clients[0], observations, [0, 1], [start, start + stagger], args.mode, args.scripted
                    )
                ]
            return [
                pool.submit(
                    query,
                    client,
                    [observations[stream]],
                    [stream],
                    [start + stream * stagger],
                    args.mode,
                    args.scripted,
                )
                for stream, client in enumerate(clients)
            ]

        for _ in range(args.warmup):
            for future in submit_pair(time.monotonic()):
                future.result()
        start = time.monotonic() + 0.05
        rows = []
        spill_pair = None
        for pair in range(args.pairs):
            pair_start = start + pair * period
            for future in submit_pair(pair_start):
                rows.extend(future.result())
            if max(row["received"] for row in rows[-2:]) > pair_start + period:
                spill_pair = pair + 1
                break

    for row in rows:
        row["queue_ms"] = round((row["sent"] - row["ready"]) * 1000, 3)
    streams = [summarize([row for row in rows if row["stream"] == stream], deadline) for stream in range(2)]
    print(
        f"{args.mode}: stagger {args.stagger_ms:g} ms, deadline {args.deadline_ms:g} ms, "
        f"offered load {2 / period:.2f} observations/s"
    )
    for name, stats in zip(("A", "B"), streams, strict=True):
        print(
            f"{name}: p50 {stats['p50_ms']:.2f} ms, p95 {stats['p95_ms']:.2f} ms, "
            f"on time {stats['on_time']}/{stats['count']} ({stats['on_time'] / stats['count']:.1%})"
        )
    if args.output:
        args.output.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "deadline_ms": args.deadline_ms,
                    "stagger_ms": args.stagger_ms,
                    "period_ms": args.period_ms,
                    "warmup_pairs": args.warmup,
                    "requested_pairs": args.pairs,
                    "completed_pairs": len(rows) // 2,
                    "spill_pair": spill_pair,
                    "offered_observations_per_s": 2 / period,
                    "scripted": args.scripted,
                    "streams": streams,
                    "rows": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if spill_pair is not None:
        raise SystemExit(
            f"Pair {spill_pair} of {args.pairs} spilled into the next period. "
            "The results cover only the pairs measured so far. Increase --period-ms."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serve", "single", "batch"))
    parser.add_argument("--host", default="127.0.0.1", help="Server host for replay.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, help="Optional JSON output with individual timestamps.")
    parser.add_argument("--checkpoint")
    parser.add_argument("--scripted", action="store_true")
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--period-ms", type=float, default=500)
    parser.add_argument("--stagger-ms", type=float, default=0)
    parser.add_argument("--deadline-ms", type=float, default=70)
    args = parser.parse_args()
    durations = (args.stagger_ms, args.period_ms, args.deadline_ms)
    if (
        not all(map(math.isfinite, durations))
        or args.pairs < 1
        or args.warmup < 0
        or not 0 <= args.stagger_ms < args.period_ms
        or args.deadline_ms <= 0
    ):
        parser.error("require positive pairs and deadline, nonnegative warmup and stagger shorter than period")
    if args.mode == "serve":
        serve(args)
    else:
        replay(args)
