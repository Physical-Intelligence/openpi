from unittest import mock

import pytest

from openpi_client.runtime import agent as _agent
from openpi_client.runtime import environment as _environment
from openpi_client.runtime import runtime as _runtime
from openpi_client.runtime import subscriber as _subscriber


@pytest.mark.parametrize(
    ("step_limit", "environment_limit", "expected_steps"), [(1, 5, 1), (3, 8, 3), (5, 2, 2), (0, 4, 4)]
)
def test_run_respects_episode_step_limit(step_limit, environment_limit, expected_steps):
    environment = mock.Mock(spec=_environment.Environment)
    agent = mock.Mock(spec=_agent.Agent)
    subscriber = mock.Mock(spec=_subscriber.Subscriber)

    actions_per_reset = []
    environment.reset.side_effect = lambda: actions_per_reset.append(0)

    def apply_action(_action):
        actions_per_reset[-1] += 1

    environment.apply_action.side_effect = apply_action
    environment.is_episode_complete.side_effect = lambda: actions_per_reset[-1] >= environment_limit
    runtime = _runtime.Runtime(environment, agent, [subscriber], num_episodes=2, max_episode_steps=step_limit)

    runtime.run()

    assert actions_per_reset == [expected_steps, expected_steps, 0]
    assert subscriber.on_step.call_count == 2 * expected_steps
    assert subscriber.on_episode_end.call_count == 2
