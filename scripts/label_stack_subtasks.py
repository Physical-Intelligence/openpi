"""Generate semantic annotations for XLeRobot stacking demos from their recorded stages."""

import argparse
import itertools
import json
from pathlib import Path
import tempfile
import time

import numpy as np

# These are the nominal base material RGBs used by the ordinary tabletop generator.
COLORS = {
    "red": (0.78, 0.15, 0.11),
    "orange": (0.95, 0.47, 0.06),
    "blue": (0.11, 0.42, 0.83),
    "green": (0.16, 0.57, 0.27),
    "purple": (0.66, 0.23, 0.68),
    "yellow": (0.83, 0.72, 0.12),
    "teal": (0.14, 0.67, 0.65),
}
STACK_INSTRUCTION = "Stack all the blocks on the table into one tower."


def block_color(rgb):
    candidates = [name for name, base in COLORS.items() if np.max(np.abs(np.asarray(rgb) - base)) <= 0.03501]
    if len(candidates) != 1:
        raise ValueError(f"Material RGB {rgb} is outside the known randomized palette; review its color.")
    return candidates[0]


def segment_label(phase, level, arm, color, support, *, retry=False):
    if arm not in {"left", "right"}:
        raise ValueError(f"Unknown arm {arm!r}")
    if phase in {"approach", "close"}:
        if retry:
            return f"Reacquire the {color} block with the {arm} gripper."
        return f"Pick up the {color} block with the {arm} gripper."
    if phase in {"transfer", "hover", "seat", "release"}:
        if level == 1:
            return f"Place the {color} block on the table with the {arm} gripper to start the stack."
        if support is None:
            raise ValueError(f"No verified support for layer {level}.")
        return f"Place the {color} block on the {support} block with the {arm} gripper."
    if phase in {"retreat", "settle"}:
        return f"Withdraw the {arm} gripper and let the block settle."
    raise ValueError(f"Unknown robot stage {phase!r}.")


def frame_labels(manifest, colors, phases, levels):
    from bisect import bisect_left

    disturbance = manifest.get("disturbance")
    if disturbance is None:
        placements = {s["layer"]: (s["arm"], colors[s["block_index"]]) for s in manifest["layers"]}
        for p, level in zip(phases, levels, strict=True):
            if p == "home":
                yield "Return both arms to their mechanical home position.", True
            else:
                arm, color = placements[level]
                support = placements[level - 1][1] if level > 1 else None
                yield segment_label(p, level, arm, color, support), True
        return

    # Each attempt ends at a recorded placement or an interruption during pickup.
    # The same layer may be attempted with a different arm or block after a collapse.
    events = disturbance["events"]
    starts = {e["frame_start"]: e for e in events}
    excluded = np.zeros(len(phases), dtype=bool)
    for event in events:
        first, last = event["frame_start"], event["frame_end"]
        if not 0 <= first <= last < len(excluded):
            raise ValueError(f"Invalid perturbation interval {first}..{last}.")
        excluded[first : last + 1] = True
    completions = {s["at_frame"]: s for s in manifest["layers"]}
    owners = {i: (s["arm"], s["block_index"]) for i, s in completions.items()}
    for start, event in starts.items():
        if event["name"] in {"disturbance_push", "disturbance_slip"}:
            owners[start] = event["trigger"]["arm"], event["block"]
    deadlines = sorted(owners)
    tower = {}
    displaced = set()
    skipped = {int(k): s["frame"] for k, s in disturbance["skipped"].items()}
    for i, (p, level) in enumerate(zip(phases, levels, strict=True)):
        if i in starts:
            event = starts[i]
            displaced.add(event["block"])
            if event["name"] == "disturbance_collapse":
                retained = event["remaining_stable_layers"]
                displaced.update(block for layer, block in tower.items() if layer > retained)
                tower = {layer: block for layer, block in tower.items() if layer <= retained}
        if excluded[i] or p.startswith("disturbance_") or p == "fault_grip_open":
            yield "External perturbation.", False
        elif p == "home":
            blocked = [colors[k] for k, frame in skipped.items() if frame <= i]
            if blocked:
                yield f"Leave the unreachable {blocked[-1]} block and return both arms home.", True
            else:
                yield "Return both arms to their mechanical home position.", True
        elif p == "watch_tower":
            yield "Watch the stack until it is stable.", True
        elif p == "recovery_observe":
            yield "Move the arms to the observation pose and inspect the workspace.", True
        else:
            j = bisect_left(deadlines, i)
            if j == len(deadlines):
                raise ValueError(f"No logged arm and block for frame {i} in phase {p}.")
            arm, block = owners[deadlines[j]]
            support = colors[tower[level - 1]] if level > 1 and level - 1 in tower else None
            yield segment_label(p, level, arm, colors[block], support, retry=block in displaced), True
        if i in completions:
            block = completions[i]["block_index"]
            tower[level] = block
            displaced.discard(block)


def episode_rows(root: Path, frames: int, index: int):
    manifest = json.loads((root / "manifest.json").read_text())
    recording = json.loads((root / "episode.json").read_text())
    if recording["task"] != "把桌面上的方块叠起来" or "resumed_from" in manifest:
        raise ValueError(f"{root}: expected an uninterrupted tabletop stacking demonstration.")
    colors = [block_color(b["rgb"]) for b in recording["domain_randomization"]["blocks"]]
    with np.load(root / "trajectory.npz", allow_pickle=False) as data:
        phases, levels = data["phase"].tolist(), data["layer"].tolist()
    if not len(phases) == len(levels) == frames == recording["frames"]:
        raise ValueError(f"Episode length mismatch at {root}")
    rows = []
    start = 0
    for (label, train), group in itertools.groupby(frame_labels(manifest, colors, phases, levels)):
        end = start + sum(1 for _ in group)
        row = {
            "episode_index": index,
            "start_frame": start,
            "end_frame": end,
            "subtask": label,
            "instruction": STACK_INSTRUCTION,
        }
        if not train:
            row["train"] = False
        rows.append(row)
        start = end
    return rows


def write_labels(output, rows):
    if not rows:
        raise ValueError("No segments to annotate.")
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if output.exists():
        if output.read_text() != payload:
            raise FileExistsError(f"{output} contains different annotations. Choose a new output.")
        return
    with tempfile.NamedTemporaryFile(dir=output.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        f.write(payload)
    try:
        output.hardlink_to(tmp)
    except FileExistsError:
        if output.read_text() != payload:
            raise
    finally:
        tmp.unlink(missing_ok=True)


def generate(dataset: Path, output: Path):
    meta = dataset / "meta"
    entries = json.loads((meta / "collection.json").read_text())["episodes"]
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    rows = []
    for i, (entry, episode) in enumerate(zip(entries, episodes, strict=True)):
        root = Path(entry["source"])
        if episode["episode_index"] != i or episode["length"] != entry["frames"]:
            raise ValueError(f"Episode identity or length mismatch at {root}")
        sidecar = root / "subtasks.jsonl"
        if sidecar.exists():
            # Preserve reviewed edits when re-indexing multiple raw collections.
            raw = [json.loads(line) for line in sidecar.read_text().splitlines()]
            if not raw or raw[-1]["end_frame"] != entry["frames"]:
                raise ValueError(f"Invalid raw annotation coverage at {root}")
            rows.extend({**row, "episode_index": i} for row in raw)
        else:
            rows.extend(episode_rows(root, entry["frames"], i))
    write_labels(output, rows)
    print(f"{len(rows)} intervals for {len(episodes)} episodes -> {output}", flush=True)


def label_raw(collection: Path, seen: set):
    entries = json.loads((collection / "dataset.json").read_text())["episodes"]
    new = 0
    for entry in entries:
        root = (collection / entry["path"]).resolve(strict=True)
        if not root.is_relative_to(collection.resolve()):
            raise ValueError(f"Episode outside collection: {root}")
        if root in seen:
            continue
        write_labels(root / "subtasks.jsonl", episode_rows(root, entry["frames"], 0))
        seen.add(root)
        new += 1
    if new:
        print(f"{collection.name}: {len(seen)} accepted episodes labeled (+{new})", flush=True)
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, help="Destination for a converted LeRobot dataset.")
    parser.add_argument(
        "--follow-until", type=int, help="Follow a live raw collection until this many accepted episodes."
    )
    args = parser.parse_args()
    if (args.dataset / "dataset.json").is_file():
        if args.output is not None:
            parser.error("Raw collections write a subtasks.jsonl next to each trajectory.")
        seen = set()
        while True:
            count = label_raw(args.dataset, seen)
            if args.follow_until is None or count >= args.follow_until:
                break
            time.sleep(30)
    else:
        if args.follow_until is not None:
            parser.error("--follow-until requires a raw collection.")
        generate(args.dataset, args.output or args.dataset / "meta" / "subtasks.jsonl")
