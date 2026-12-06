"""Compute weighted, train-only Panthera mixture stats without decoding images."""

import dataclasses
import json
import pathlib

from lerobot.common.constants import HF_LEROBOT_HOME
import numpy as np
import pyarrow.parquet as pq
import tyro

from openpi.shared import normalize
from openpi.training import config as training_config
from openpi.training import panthera_data as panthera


def main(
    config_name: str = "pi05_panthera_sim_real_rtc",
    mapping_path: str | None = None,
    real_fraction: float | None = None,
    samples: int = 20000,
    seed: int = 42,
):
    cfg = training_config.get_config(config_name)
    mix = cfg.data.mixture
    if mapping_path is not None:
        mix = dataclasses.replace(mix, mapping_path=mapping_path)
    if real_fraction is not None:
        mix = dataclasses.replace(mix, real_fraction=real_fraction)
    if mix.split != "train" or samples < 100:
        raise ValueError("Statistics require the train split and at least 100 samples")
    mapping = panthera.ActionMapping(mix.mapping_path)
    real = panthera.CleanRealDataset(mix, mapping=mapping)
    sim_root = pathlib.Path(HF_LEROBOT_HOME) / mix.sim_repo_id
    if (sim_root / "INCOMPLETE").exists():
        raise ValueError("Simulation export is INCOMPLETE")
    info = json.loads((sim_root / "meta/info.json").read_text())
    if info["fps"] != 30:
        raise ValueError("Expected 30 Hz simulation")
    episodes = [json.loads(line) for line in (sim_root / "meta/episodes.jsonl").read_text().splitlines()]
    allowed = panthera.split_groups([ep["episode_index"] for ep in episodes], mix)
    arrays, starts = {}, []
    for ep in episodes:
        index = ep["episode_index"]
        if index not in allowed:
            continue
        path = info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        table = pq.read_table(sim_root / path, columns=["state", "actions"])
        arrays[index] = {key: np.asarray(table[key].to_pylist(), dtype=np.float32) for key in ("state", "actions")}
        starts.extend((index, t) for t in range(len(arrays[index]["state"]) if mix.sim_pad_tail else max(0, len(arrays[index]["state"]) - 49)))
    if not starts:
        raise ValueError("No full simulation chunks")
    output = pathlib.Path(cfg.data.assets.assets_dir or cfg.assets_dirs) / (
        cfg.data.assets.asset_id or cfg.data.repo_id
    )
    if (output / "norm_stats.json").exists():
        raise FileExistsError(f"Stats already exist at {output}; archive the old stats before recomputing")
    rng = np.random.default_rng(seed)
    real_count = round(samples * mix.real_fraction)
    counts = {"simulation": samples - real_count, "real": real_count}
    if min(counts.values()) < 2:
        raise ValueError("Statistics must include at least two samples from each domain")
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for domain, count in counts.items():
        pool_size = len(starts) if domain == "simulation" else len(real)
        indices = rng.integers(pool_size, size=count)
        for offset in range(0, count, 256):
            states, actions = [], []
            for index in indices[offset : offset + 256]:
                if domain == "simulation":
                    ep, start = starts[index]
                    state = arrays[ep]["state"][start]
                    chunk = arrays[ep]["actions"][np.minimum(np.arange(start, start + 50), len(arrays[ep]["actions"]) - 1)].copy()
                else:
                    item = real.read(int(index), images=False)
                    state, chunk = item["state"], item["actions"].copy()
                chunk[:, :6] -= state[None, :6]
                if not np.isfinite(state).all() or not np.isfinite(chunk).all():
                    raise ValueError("Nonfinite statistics sample")
                states.append(state)
                actions.append(chunk)
            stats["state"].update(np.asarray(states, dtype=np.float64))
            stats["actions"].update(np.asarray(actions, dtype=np.float64))
    output.mkdir(parents=True, exist_ok=True)
    (output / "mixture_provenance.json").write_text(json.dumps(panthera.provenance(mix, sim_root), indent=2) + "\n")
    report = {
        "config": config_name,
        "seed": seed,
        "sample_counts": counts,
        "method": "seeded per-domain sampling with replacement, mixture-weighted approximation",
        "simulation_original_episodes": sorted(allowed),
        "real_original_episodes": sorted({r["original_episode"] for r in real.samples}),
        "real_segments": sorted({r["segment_episode"] for r in real.samples}),
        "simulation_valid_starts": len(starts),
        "real_valid_starts": len(real),
        "mapping": mapping.document,
    }
    (output / "generation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    export_manifest = sim_root / "meta/dataset_provenance.json"
    if export_manifest.exists():
        import shutil
        shutil.copy2(export_manifest, output / "dataset_provenance.json")
    normalize.save(output, {key: value.get_statistics() for key, value in stats.items()})
    print(f"Saved mixed training statistics to {output}")


if __name__ == "__main__":
    tyro.cli(main)
