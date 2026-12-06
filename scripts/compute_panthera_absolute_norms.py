"""Absolute-action statistics over every episode start and terminal-padded 50-step chunk."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tqdm

from openpi.shared import normalize
from openpi.training.config import get_config


def main():
    cfg = get_config('pi05_panthera_full_blog')
    root = Path(os.environ['HF_LEROBOT_HOME']) / cfg.data.repo_id
    output = cfg.assets_dirs / cfg.data.repo_id
    if (output / 'norm_stats.json').exists():
        raise FileExistsError(output)
    info = json.loads((root / 'meta/info.json').read_text())
    files = sorted(root.glob('data/chunk-*/episode_*.parquet'))
    assert len(files) == info['total_episodes']
    stats = {key: normalize.RunningStats() for key in ['state', 'actions']}
    total_frames = 0
    sources = []
    for path in tqdm.tqdm(files, desc='Absolute action normalization'):
        table = pq.read_table(path, columns=['state', 'actions'])
        states = np.asarray(table['state'].to_pylist(), dtype=np.float64)
        actions = np.asarray(table['actions'].to_pylist(), dtype=np.float64)
        assert states.shape == actions.shape and states.shape[1] == 7
        assert np.isfinite(states).all() and np.isfinite(actions).all()
        total_frames += len(states)
        for start in range(0, len(states), 64):
            idx = np.arange(start, min(start + 64, len(states)))
            targets = actions[np.minimum(idx[:, None] + np.arange(cfg.model.action_horizon), len(actions) - 1)]
            stats['state'].update(states[idx])
            stats['actions'].update(targets)
        sources.append({'path': str(path.relative_to(root)), 'frames': len(states),
                        'state_action_sha256': hashlib.sha256(states.tobytes() + actions.tobytes()).hexdigest()})
    assert total_frames == info['total_frames']
    normalize.save(output, {k: v.get_statistics() for k, v in stats.items()})
    report = dict(config=cfg.name, dataset=str(root.resolve()), episodes=len(files), frames=total_frames,
                  action_horizon=cfg.model.action_horizon, action_space='absolute joints and gripper',
                  padding='repeat terminal action within each episode', sources=sources)
    (output / 'dataset_provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Saved statistics for {len(files)} episodes / {total_frames} frames to {output}')


if __name__ == '__main__':
    main()
