"""Join half-open language annotation intervals to LeRobot frames at training time."""

from bisect import bisect_right
import json
from pathlib import Path

import numpy as np


class SubtaskAnnotations:
    def __init__(self, path: Path, episodes: dict, horizon: int):
        if not path.is_file():
            raise ValueError(f"Hierarchical training requires {path}. See docs/pi05_subtasks.md.")
        self.horizon = horizon
        self.ends = {}
        self.labels = {}
        self.instructions = {}
        self.excluded = {}
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                episode = row["episode_index"]
                start, end, label = row["start_frame"], row["end_frame"], row["subtask"]
                ends = self.ends.setdefault(episode, [])
                if (
                    episode not in episodes
                    or not isinstance(start, int)
                    or not isinstance(end, int)
                    or start != (ends[-1] if ends else 0)
                    or end <= start
                    or not isinstance(label, str)
                    or not label.strip()
                ):
                    raise ValueError(f"Invalid or noncontiguous subtask interval: {row}")
                train = row.get("train", True)
                if not isinstance(train, bool):
                    raise ValueError("Annotation field train must be a boolean.")
                if not train:
                    self.excluded.setdefault(episode, []).append((start, end))
                instruction = row.get("instruction")
                if instruction is not None and (not isinstance(instruction, str) or not instruction.strip()):
                    raise ValueError(f"Invalid overall instruction in episode {episode}.")
                if self.instructions.setdefault(episode, instruction) != instruction:
                    raise ValueError(f"The overall instruction changed within episode {episode}.")
                ends.append(end)
                self.labels.setdefault(episode, []).append(label.strip())
        if set(self.ends) != set(episodes) or any(self.ends[k][-1] != v["length"] for k, v in episodes.items()):
            raise ValueError("Subtask annotations must cover every frame of each episode exactly once.")

    def training_indices(self, offsets, length):
        allowed = np.ones(length, dtype=bool)
        for episode, spans in self.excluded.items():
            offset = int(offsets[episode])
            for start, end in spans:
                allowed[offset + start : offset + end] = False
        if not allowed.any():
            raise ValueError("All annotated frames are excluded from training.")
        return np.flatnonzero(allowed).tolist()

    def __call__(self, sample: dict) -> dict:
        episode, frame = int(sample["episode_index"]), int(sample["frame_index"])
        ends = self.ends[episode]
        if not 0 <= frame < ends[-1]:
            raise ValueError(f"Frame {frame} outside annotated episode {episode}.")
        segment = bisect_right(ends, frame)
        return {
            **sample,
            **({"prompt": self.instructions[episode]} if self.instructions[episode] is not None else {}),
            "subtask": self.labels[episode][segment],
            "action_loss_mask": np.arange(self.horizon) < ends[segment] - frame,
        }
