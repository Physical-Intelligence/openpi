from deadlines import summarize


def test_action_deadlines_use_each_observation_ready_time():
    # Both replies arrive at 250 ms. Only the second is on time, exactly at its deadline.
    first = {"ready": 0.0, "received": 0.25}
    second = {"ready": 0.125, "received": 0.25}

    assert summarize([first], 0.125) == {"count": 1, "p50_ms": 250.0, "p95_ms": 250.0, "on_time": 0}
    assert summarize([second], 0.125) == {"count": 1, "p50_ms": 125.0, "p95_ms": 125.0, "on_time": 1}
