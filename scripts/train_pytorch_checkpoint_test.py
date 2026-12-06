import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from openpi.training.config import get_config

spec = importlib.util.spec_from_file_location('train_pytorch_checkpoint_target', Path(__file__).with_name('train_pytorch.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_wall_clock_overrides_steps_but_keeps_final_save():
    cfg=SimpleNamespace(save_interval_seconds=3600,save_interval=2000,num_train_steps=4000)
    assert not m.checkpoint_due(2000,cfg,100)
    assert not m.checkpoint_due(100,cfg,3599.9)
    assert m.checkpoint_due(101,cfg,3600)
    assert m.checkpoint_due(4000,cfg,0)
    assert not m.checkpoint_due(0,cfg,3600)
    cfg.save_interval_seconds=None
    assert m.checkpoint_due(2000,cfg)
    assert not m.checkpoint_due(1999,cfg,7200)
    assert m.checkpoint_due(4000,cfg)


def test_checkpoint_atomic_save_includes_optimizer_and_metadata(tmp_path):
    cfg=dataclasses.replace(get_config('pi05_panthera_lora'),
                            save_interval_seconds=3600,
                            checkpoint_base_dir=str(tmp_path),exp_name='tiny',wandb_enabled=False)
    model=torch.nn.Linear(2,1)
    optim=torch.optim.AdamW(model.parameters())
    model(torch.ones(1,2)).sum().backward();optim.step()
    dc=SimpleNamespace(norm_stats=None,asset_id=None,training_episodes=None,panthera_mixture=None)
    m.save_checkpoint(model,optim,17,cfg,False,dc,force=True)
    assert not cfg.checkpoint_dir.exists()
    m.save_checkpoint(model,optim,17,cfg,True,dc)
    assert not cfg.checkpoint_dir.exists()
    m.save_checkpoint(model,optim,17,cfg,True,dc,force=True)
    saved=cfg.checkpoint_dir/'17'
    assert all((saved/name).is_file() for name in ['model.safetensors','optimizer.pt','metadata.pt'])
    assert not (cfg.checkpoint_dir/'tmp_17').exists()
    meta=torch.load(saved/'metadata.pt',weights_only=False)
    assert meta['global_step']==17 and meta['config']['save_interval_seconds']==3600
    assert torch.load(saved/'optimizer.pt',weights_only=False)['state']


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf')])
def test_invalid_checkpoint_interval(value):
    with pytest.raises(ValueError,match='finite and positive'):
        dataclasses.replace(get_config('pi05_panthera_lora'),save_interval_seconds=value)
