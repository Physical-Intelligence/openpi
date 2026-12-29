from unittest import mock

from openpi_client.runtime import agent
from openpi_client.runtime import environment
from openpi_client.runtime import runtime
from openpi_client.runtime import subscriber


def test_subscriber_can_complete_episode_before_first_action():
    env = mock.Mock(spec=environment.Environment)
    env.is_episode_complete.return_value = True
    policy = mock.Mock(spec=agent.Agent)
    observer = mock.Mock(spec=subscriber.Subscriber)
    runner = runtime.Runtime(env, policy, [observer], num_episodes=2)

    def skip_first_episode():
        if observer.on_episode_start.call_count == 1:
            runner.mark_episode_complete()

    observer.on_episode_start.side_effect = skip_first_episode
    runner.run()

    # The skipped episode still has a matching end callback. The next runs normally.
    assert observer.method_calls == [
        mock.call.on_episode_start(),
        mock.call.on_episode_end(),
        mock.call.on_episode_start(),
        mock.call.on_step(env.get_observation.return_value, policy.get_action.return_value),
        mock.call.on_episode_end(),
    ]
    env.get_observation.assert_called_once_with()
    policy.get_action.assert_called_once_with(env.get_observation.return_value)
    env.apply_action.assert_called_once_with(policy.get_action.return_value)
