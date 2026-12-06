"""Versioned Panthera export with explicit image, language and time semantics."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import random

import h5py
import numpy as np
from PIL import Image


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_color(dataset, requested):
    """Never infer legacy encoding from pixels or swap marked RGB twice."""
    marked = dataset.attrs.get('color_space')
    if isinstance(marked, bytes):
        marked = marked.decode()
    if marked == 'RGB':
        if requested == 'legacy-rb-swapped':
            raise ValueError('Refusing to swap a dataset already marked RGB')
        return 'rgb'
    if marked is not None:
        raise ValueError(f'Unsupported color_space: {marked}')
    if requested == 'auto':
        raise ValueError('Unmarked source: explicitly select rgb or legacy-rb-swapped after auditing')
    return requested


def decode(blob, source_color):
    rgb = np.array(Image.open(io.BytesIO(bytes(blob))).convert('RGB'))
    return rgb[..., ::-1].copy() if source_color == 'legacy-rb-swapped' else rgb


def align_commands(commands, timing):
    commands = np.asarray(commands, dtype=np.float32)
    if commands.ndim != 2 or commands.shape[1] != 7 or len(commands) < 1 or not np.isfinite(commands).all():
        raise ValueError('Expected nonempty finite commands with shape [T, 7]')
    if timing == 'current-next':
        # LeRobot adds the remaining horizon by clipping within this episode.
        return commands.copy(), np.concatenate([commands[1:], commands[-1:]])
    if timing == 'legacy-previous-current':
        return np.concatenate([commands[:1], commands[:-1]]), commands.copy()
    raise ValueError(timing)


def choose_prompt(seen, seed, episode, source):
    if not seen or any(not isinstance(s, str) or not s.strip() for s in seen):
        raise ValueError(f'Missing valid seen instructions for episode {episode}')
    # Stable under subset exports, independent of iteration order.
    return random.Random(f'{seed}:{episode}').choice(seen) if source == 'episode-seen' else seen[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--source-color', choices=['auto', 'rgb', 'legacy-rb-swapped'], default='auto')
    parser.add_argument('--timing', choices=['current-next', 'legacy-previous-current'], default='current-next')
    parser.add_argument('--instruction-source', choices=['episode-seen', 'episode-first-seen'], default='episode-seen')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f'Export destination must be new: {args.out}')
    if args.episodes < 1 or args.start < 0:
        raise ValueError('episodes must be positive; start must be nonnegative')
    eps = sorted(int(p.stem.removeprefix('episode')) for p in (args.raw / 'instructions').glob('episode*.json'))
    eps = eps[args.start : args.start + args.episodes]
    if len(eps) != args.episodes:
        raise ValueError('Requested episode count is not available')
    scene_path = args.raw / 'scene_info.json'
    scenes = json.loads(scene_path.read_text()) if scene_path.exists() else {}
    records, unseen = [], set()
    for output_ep, ep in enumerate(eps):
        instructions_path = args.raw / f'instructions/episode{ep}.json'
        instructions = json.loads(instructions_path.read_text())
        prompt = choose_prompt(instructions['seen'], args.seed, ep, args.instruction_source)
        unseen.update(instructions.get('unseen', []))
        source = args.raw / f'data/episode{ep}.hdf5'
        with h5py.File(source) as stream:
            commands = stream['joint_action/vector'][:]
            align_commands(commands, args.timing)
            colors = {}
            for camera in ('head_camera', 'wrist_camera'):
                dataset = stream[f'observation/{camera}/rgb']
                if len(dataset) != len(commands):
                    raise ValueError(f'Camera/action length mismatch: episode {ep}')
                colors[camera] = resolve_color(dataset, args.source_color)
        records.append({
            'episode_index': output_ep, 'source_episode': ep, 'frames': len(commands),
            'bottle': scenes.get(f'episode_{ep}', {}).get('info', {}).get('{A}'),
            'prompt': prompt, 'source_color': colors,
            'source_path': str(source.resolve()), 'source_sha256': sha256(source),
            'instructions_path': str(instructions_path.resolve()), 'instructions_sha256': sha256(instructions_path),
        })
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds = LeRobotDataset.create(
        repo_id=args.repo_id, fps=30, root=args.out, robot_type='panthera', use_videos=False,
        features={
            'image': {'dtype': 'image', 'shape': (240, 320, 3), 'names': ['height', 'width', 'channel']},
            'wrist_image': {'dtype': 'image', 'shape': (360, 640, 3), 'names': ['height', 'width', 'channel']},
            'state': {'dtype': 'float32', 'shape': (7,), 'names': ['state']},
            'actions': {'dtype': 'float32', 'shape': (7,), 'names': ['actions']},
        },
    )
    incomplete = args.out / 'INCOMPLETE'
    incomplete.write_text('Do not train until conversion and provenance complete.\n')
    ds.start_image_writer(num_processes=0, num_threads=12)
    for record in records:
        with h5py.File(record['source_path']) as stream:
            state, targets = align_commands(stream['joint_action/vector'][:], args.timing)
            head = stream['observation/head_camera/rgb'][:]
            wrist = stream['observation/wrist_camera/rgb'][:]
            for t in range(len(state)):
                ds.add_frame({
                    'image': decode(head[t], record['source_color']['head_camera']),
                    'wrist_image': decode(wrist[t], record['source_color']['wrist_camera']),
                    'state': state[t], 'actions': targets[t], 'task': record['prompt'],
                })
            ds.save_episode()
        ep = record['episode_index']
        path = args.out / f'data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet'
        record['parquet_path'] = str(path.relative_to(args.out))
        record['parquet_sha256'] = sha256(path)
        if ep == 0 or (ep + 1) % 20 == 0:
            print(f'Completed {ep + 1}/{len(records)}', flush=True)
    manifest = args.raw / 'collection_manifest.json'
    report = {
        'schema': 'panthera-export-v2', 'repo_id': args.repo_id, 'raw_root': str(args.raw.resolve()),
        'source_manifest_sha256': sha256(manifest) if manifest.exists() else None,
        'converter_sha256': sha256(__file__), 'seed': args.seed,
        'instruction_source': args.instruction_source, 'timing': args.timing,
        'color_space': 'RGB', 'state_semantics': 'command state, not measured feedback',
        'action_semantics': 'q[min(t+1+k,T-1)]' if args.timing == 'current-next' else 'q[min(t+k,T-1)]',
        'nominal_index_fps': 30, 'physical_timestamps_available': False,
        'time_note': '30 Hz is an indexing convention, not physical sampling frequency. Source normally samples every 15 physics steps (0.06 s), plus stage boundaries. No physical resampling performed.',
        'episodes': records,
    }
    (args.out / 'meta/dataset_provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.out / 'meta/unseen_instructions.json').write_text(json.dumps(sorted(unseen), indent=2) + '\n')
    incomplete.unlink()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
