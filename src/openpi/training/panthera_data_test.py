import dataclasses
import importlib.util
import io
import json
import pathlib
from types import SimpleNamespace

import h5py
import numpy as np
from PIL import Image
import pytest

from openpi import transforms
from openpi.training import panthera_data as p


@pytest.fixture
def mapping(tmp_path):
    doc = {
        "schema": "panthera-affine-v1",
        "verified": True,
        "evidence": "synthetic test fixture only",
        "arm_indices": [1, 0, 2, 3, 4, 5],
        "arm_scale": [-1, 2, 1, 1, 1, 1],
        "arm_offset": [0.3, 0, 0, 0, 0, 0],
        "gripper_state_closed_open": [2, 0.5],
        "gripper_action_closed_open": [3, 1],
    }
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(doc))
    return p.ActionMapping(path)


def test_mapping_roundtrip_and_delta_once(mapping):
    state = np.arange(7, dtype=np.float32) / 10
    actions = np.tile(state + 0.2, (50, 1))
    canonical = mapping.forward(actions, kind="action")
    np.testing.assert_allclose(mapping.inverse_actions(canonical), actions, atol=1e-6)
    state_c = mapping.forward(state, kind="state")
    result = transforms.DeltaActions(transforms.make_bool_mask(6, -1))({"state": state_c, "actions": canonical.copy()})
    np.testing.assert_allclose(result["actions"][:, :6], np.tile([-0.2, 0.4, 0.2, 0.2, 0.2, 0.2], (50, 1)), atol=1e-6)
    np.testing.assert_array_equal(result["actions"][:, 6], canonical[:, 6])


def test_unverified_mapping_is_rejected(tmp_path):
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps({"schema": "panthera-affine-v1", "verified": False}))
    with pytest.raises(ValueError, match="verified"):
        p.ActionMapping(path)


def test_ddp_sampling_reconstructs_global_stream_and_advances_epochs():
    cfg = p.PantheraMixtureConfig(epoch_samples=20000)
    a = p.MixtureSampler(100, 3, cfg, seed=17, rank=0, world_size=2)
    b = p.MixtureSampler(100, 3, cfg, seed=17, rank=1, world_size=2)
    global_sampler = p.MixtureSampler(100, 3, cfg, seed=17)
    first = np.array(list(global_sampler))
    rebuilt = np.stack([list(a), list(b)], axis=1).reshape(-1)
    np.testing.assert_array_equal(first, rebuilt)
    assert abs((first >= 100).mean() - 0.5) < 0.02
    assert first.min() >= 0
    assert first.max() < 103
    second = np.array(list(global_sampler))
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(second, np.stack([list(a), list(b)], axis=1).reshape(-1))


def test_split_groups_and_sim_end_boundaries():
    cfg = p.PantheraMixtureConfig()
    groups = list(range(20)) * 2
    train = p.split_groups(groups, cfg)
    val = p.split_groups(groups, dataclasses.replace(cfg, split="validation"))
    assert not train & val
    assert train | val == set(range(20))
    meta = SimpleNamespace(episodes={i: {"length": 51} for i in range(20)}, tasks={0: "test"})
    ds = p.SimDataset([], meta, cfg)
    assert len(ds) == 2 * len(train)
    assert all(index % 51 in (0, 1) for index in ds.indices)


@pytest.fixture
def clean_root(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "instructions").mkdir()
    (tmp_path / "validation_report.json").write_text('{"passed": true}')
    episodes = {str(i): {"original_episode": i, "length": 51} for i in range(5)}
    (tmp_path / "collection_manifest.json").write_text(
        json.dumps({"schema": "panthera-real-feedback-split-v2", "episodes": episodes})
    )
    (tmp_path / "training_samples.csv").write_text(
        "segment_episode,start_frame,action_end_exclusive,original_episode\n"
        + "".join(f"{i},1,51,{i}\n" for i in range(5))
    )
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buf, format="PNG")
    encoded = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    for i in range(5):
        (tmp_path / f"instructions/episode{i}.json").write_text('{"seen": ["move bottle"]}')
        with h5py.File(tmp_path / f"data/episode{i}.hdf5", "w") as f:
            f["frame_index"] = np.arange(51)
            f["valid_sample_start"] = np.array([True, True] + [False] * 49)
            f["observation/state"] = np.full((51, 7), 0.3)
            f["joint_action/vector"] = np.full((51, 7), 0.5)
            for name in ("head_camera", "wrist_camera"):
                f[f"observation/{name}/rgb"] = np.tile(encoded, (51, 1))
    return tmp_path


def test_clean_reader_returns_absolute_actions_and_validates_boundaries(clean_root, mapping):
    cfg = p.PantheraMixtureConfig(real_root=str(clean_root))
    ds = p.CleanRealDataset(cfg)
    raw = ds[0]
    np.testing.assert_allclose(raw["actions"], 0.5)
    assert raw["image"].shape == (8, 8, 3)
    mapped = p.CleanRealDataset(cfg, mapping=mapping)[0]
    np.testing.assert_allclose(mapped["actions"], mapping.forward(raw["actions"], kind="action"))
    ep = ds.samples[0]["segment_episode"]
    with h5py.File(clean_root / f"data/episode{ep}.hdf5", "r+") as f:
        f["valid_sample_start"][1] = False
    with pytest.raises(ValueError, match="boundary"):
        ds[0]


def test_mixed_loader_uses_both_domains_and_same_delta_transform(monkeypatch):
    import torch

    from openpi.models.pi0_config import Pi0Config
    from openpi.shared.normalize import NormStats
    from openpi.training import config
    from openpi.training import data_loader

    class Domain:
        def __init__(self, marker):
            self.marker = marker

        def __len__(self):
            return 16

        def __getitem__(self, index):
            return {
                "image": np.zeros((224, 224, 3), dtype=np.uint8),
                "wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
                "state": np.full(7, self.marker, dtype=np.float32),
                "actions": np.full((50, 7), self.marker + 0.25, dtype=np.float32),
                "prompt": "move bottle",
            }

    mix = p.MixtureDataset(Domain(0.0), Domain(1.0))
    monkeypatch.setattr(data_loader, "create_torch_dataset", lambda *args: mix)
    model_cfg = Pi0Config(pi05=True, action_horizon=50)
    dc = config.PantheraMixedDataConfig().create(__import__("pathlib").Path("/tmp/no-panthera-stats"), model_cfg)
    identity = NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7), q99=np.ones(7))
    dc = dataclasses.replace(dc, norm_stats={"state": identity, "actions": identity})
    loader = data_loader.create_torch_data_loader(dc, model_cfg, 50, 8, num_batches=2, framework="pytorch")
    batches = list(loader)
    grippers = []
    for obs, actions in batches:
        assert actions.shape == (8, 50, 32)
        assert obs.tokenized_prompt.shape == (8, 200)
        assert torch.isfinite(actions).all()
        torch.testing.assert_close(actions[..., :6], torch.full_like(actions[..., :6], 0.25), atol=1e-5, rtol=1e-5)
        grippers.extend(actions[:, 0, 6].tolist())
    assert min(grippers) < 0.3
    assert max(grippers) > 1.2


def test_statistics_use_training_split_weights_and_mapping(clean_root, mapping, monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from openpi.shared import normalize

    spec = importlib.util.spec_from_file_location(
        "mixture_stats_script",
        pathlib.Path(__file__).resolve().parents[3] / "scripts/compute_panthera_mixture_norms.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    sim_home = tmp_path / "sim_home"
    sim = sim_home / "local/sim"
    (sim / "meta").mkdir(parents=True)
    (sim / "data").mkdir()
    info = {"fps": 30, "chunks_size": 1000, "data_path": "data/{episode_index}.parquet"}
    (sim / "meta/info.json").write_text(json.dumps(info))
    eps = [{"episode_index": i, "length": 51} for i in range(5)]
    (sim / "meta/episodes.jsonl").write_text("\n".join(map(json.dumps, eps)))
    mapping_path = tmp_path / "mapping.json"
    mix = p.PantheraMixtureConfig(sim_repo_id="local/sim", real_root=str(clean_root), mapping_path=str(mapping_path))
    selected = p.split_groups(range(5), mix)
    for i in range(5):
        # Held-out episodes are deliberately extreme: leaking them changes the stats.
        value = 0.0 if i in selected else 1000.0
        pq.write_table(
            pa.table({"state": [[value] * 7] * 51, "actions": [[value + 0.2] * 7] * 51}), sim / f"data/{i}.parquet"
        )
        if i not in selected:
            with h5py.File(clean_root / f"data/episode{i}.hdf5", "r+") as f:
                f["observation/state"][:] = 1000
                f["joint_action/vector"][:] = 2000
    cfg = SimpleNamespace(
        data=SimpleNamespace(mixture=mix, assets=SimpleNamespace(assets_dir=None, asset_id=None), repo_id="mixed"),
        assets_dirs=tmp_path / "assets",
    )
    monkeypatch.setattr(script.training_config, "get_config", lambda _: cfg)
    monkeypatch.setattr(script, "HF_LEROBOT_HOME", sim_home)
    script.main(samples=100, seed=42)
    output = cfg.assets_dirs / "mixed"
    stats = normalize.load(output)
    real_state = mapping.forward(np.full(7, 0.3), kind="state")
    np.testing.assert_allclose(stats["state"].mean, real_state / 2, atol=1e-6)
    real_action = mapping.forward(np.full(7, 0.5), kind="action")
    real_action[:6] -= real_state[:6]
    np.testing.assert_allclose(stats["actions"].mean, (real_action + 0.2) / 2, atol=1e-6)
    provenance = json.loads((output / "mixture_provenance.json").read_text())
    assert provenance == p.provenance(dataclasses.replace(mix, split="validation"), sim)
    assert provenance != p.provenance(dataclasses.replace(mix, real_fraction=0.7), sim)
    with pytest.raises(FileExistsError, match="already exist"):
        script.main(samples=100)


def test_full_sim_tails_and_reviewed_real_selection(clean_root, tmp_path):
    import hashlib

    cfg = p.PantheraMixtureConfig(sim_pad_tail=True, real_root=str(clean_root))
    meta = SimpleNamespace(episodes={i: {"length": 51} for i in range(20)}, tasks={0: "test"})
    ds = p.SimDataset([], meta, cfg)
    assert len(ds) == 51 * 16
    assert any(index % 51 == 50 for index in ds.indices)
    selected = sorted(p.split_groups(range(5), cfg))[:2]
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "source_manifest_sha256": hashlib.sha256((clean_root / "collection_manifest.json").read_bytes()).hexdigest(),
        "selected_segments": selected,
    }))
    filtered = p.CleanRealDataset(dataclasses.replace(cfg, real_selection_path=str(selection)))
    assert {r['segment_episode'] for r in filtered.samples} == set(selected)
    assert all(r['action_end_exclusive'] == 51 for r in filtered.samples)
    doc = json.loads(selection.read_text())
    doc['source_manifest_sha256'] = 'wrong'
    selection.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='manifest changed'):
        p.CleanRealDataset(dataclasses.replace(cfg, real_selection_path=str(selection)))


def test_export_semantics_change_invalidates_statistics(clean_root, mapping, tmp_path):
    sim=tmp_path/'sim'
    (sim/'meta').mkdir(parents=True)
    (sim/'meta/info.json').write_text('{}')
    (sim/'meta/episodes.jsonl').write_text('{}\n')
    cfg=p.PantheraMixtureConfig(real_root=str(clean_root),mapping_path=str(tmp_path/'mapping.json'))
    legacy=p.provenance(cfg,sim)
    assert str((sim/'meta/dataset_provenance.json').resolve()) not in legacy['file_sha256']
    (sim/'meta/tasks.jsonl').write_text('{}\n')
    manifest=sim/'meta/dataset_provenance.json'
    manifest.write_text('{"timing":"current-next","color_space":"RGB"}')
    repaired=p.provenance(cfg,sim)
    assert repaired!=legacy
    manifest.write_text('{"timing":"legacy-previous-current","color_space":"RGB"}')
    assert p.provenance(cfg,sim)!=repaired
    (sim/'INCOMPLETE').write_text('pending')
    with pytest.raises(ValueError,match='INCOMPLETE'):
        p.provenance(cfg,sim)


def test_full_episodes_keep_tail_and_exclude_validation():
    episodes = {0: {"length": 3}, 1: {"length": 2}, 2: {"length": 4}}
    assert p.episode_frame_indices(episodes, [0, 2]) == [0, 1, 2, 5, 6, 7, 8]
    with pytest.raises(ValueError, match="Selected training episodes"):
        p.episode_frame_indices(episodes, [3])


def test_real_root_required_when_unset(monkeypatch):
    monkeypatch.delenv("PANTHERA_REAL_ROOT", raising=False)
    with pytest.raises(ValueError, match="real_root"):
        p.CleanRealDataset(p.PantheraMixtureConfig())

