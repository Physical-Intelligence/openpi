"""Public absolute actions must round-trip through the current observation frame."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi import transforms as t
from openpi.policies.policy import Policy


class FakeModel:
    config = SimpleNamespace(action_horizon=5, action_dim=4, pytorch_rtc_config=SimpleNamespace(max_delay=3))

    def to(self, device):
        return self

    def eval(self):
        pass

    def sample_actions(self, device, observation, **kwargs):
        self.kwargs = kwargs
        return kwargs.get("prev_actions", torch.zeros((1, 5, 4))).clone()


def make_policy():
    model = FakeModel()
    stats = {"actions": t.NormStats(mean=np.array([1.0, 2.0]), std=np.array([2.0, 3.0]))}
    return model, Policy(
        model,
        is_pytorch=True,
        transforms=[
            t.DeltaActions([True, False]),
            t.Normalize(stats),
            t.PadStatesAndActions(4),
        ],
        output_transforms=[t.Unnormalize(stats), t.AbsoluteActions([True, False])],
    )


def observation(state=10.0):
    return {
        "state": np.array([state, 0.0]),
        "image": {"base": np.zeros((2, 2, 3), dtype=np.uint8)},
        "image_mask": {"base": np.True_},
    }


def test_absolute_prefix_rebased_and_input_not_mutated():
    model, policy = make_policy()
    previous = np.array([[12.0, 0.3], [13.0, 0.7]], dtype=np.float32)
    original = previous.copy()
    for state in [10.0, 11.0]:
        result = policy.infer({**observation(state), "rtc_prefix_len": 2, "rtc_prev_actions": previous})
        np.testing.assert_allclose(result["actions"][:2, :2], original, atol=1e-6)
        expected = (12 - state - 1) / (2 + 1e-6)
        assert model.kwargs["prev_actions"][0, 0, 0].item() == pytest.approx(expected)
        assert model.kwargs["prefix_len"] == 2
    np.testing.assert_array_equal(previous, original)


def test_disabled_path():
    model, policy = make_policy()
    policy.infer(observation())
    assert "prev_actions" not in model.kwargs


@pytest.mark.parametrize(
    ("length", "actions"),
    [(3, [[1.0, 2.0]] * 3), (2, [[1.0, 2.0]]), (1, [[float("nan"), 0.0]]), (-1, None), (True, [[1.0, 2.0]])],
)
def test_invalid_prefix(length, actions):
    _, policy = make_policy()
    with pytest.raises(ValueError, match=r"RTC|rtc_"):
        policy.infer({**observation(), "rtc_prefix_len": length, "rtc_prev_actions": actions})


def test_robotwin_prefix_shift_and_episode_reset():
    repo_parent = Path(__file__).resolve().parents[4]
    path = os.environ.get(
        "PANTHERA_ROBOTWIN_DEPLOY_POLICY",
        str(repo_parent / "Panthera-HT_RoboTwin/RoboTwin/policy/openpi_panthera/deploy_policy.py"),
    )
    if not Path(path).exists():
        pytest.skip("Local RoboTwin checkout is unavailable")
    spec = importlib.util.spec_from_file_location("rtc_bridge", path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    class Client:
        action_steps = 10
        rtc_prefix_len = 2
        pending_actions = None
        inference_seed = 0
        calls = 0

        def __init__(self):
            self.requests = []

        def infer(self, request):
            self.requests.append(request)
            actions = np.arange(350, dtype=np.float32).reshape(50, 7)
            if "rtc_prev_actions" in request:
                actions[:2] = request["rtc_prev_actions"]
            return {"actions": actions}

        def reset(self):
            pass

    class Environment:
        eval_seed = 100000
        eval_success = False
        take_action_cnt = 0
        step_lim = 400

        def get_instruction(self):
            return "move bottle"

        def take_action(self, action, action_type):
            self.take_action_cnt += 1

        def get_obs(self):
            pass

    obs = {
        "joint_action": {"vector": np.zeros(7)},
        "observation": {
            "head_camera": {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)},
            "wrist_camera": {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)},
        },
    }
    client, env = Client(), Environment()
    bridge.eval(env, client, obs)
    assert "rtc_prev_actions" not in client.requests[0]
    bridge.eval(env, client, obs)
    np.testing.assert_array_equal(client.requests[1]["rtc_prev_actions"], np.arange(350).reshape(50, 7)[10:12])
    bridge.reset_model(client)
    assert client.pending_actions is None
    bridge.eval(env, client, obs)
    assert "rtc_prev_actions" not in client.requests[2]
