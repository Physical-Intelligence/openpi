# Simple Client

A minimal client that sends observations to the server and prints the inference rate.

You can specify which runtime environment to use using the `--env` flag. You can see the available options by running:

```bash
uv run examples/simple_client/main.py --help
```

## With Docker

```bash
export SERVER_ARGS="--env ALOHA_SIM"
docker compose -f examples/simple_client/compose.yml up --build
```

## Without Docker

Terminal window 1:

```bash
uv run examples/simple_client/main.py --env DROID
```

Terminal window 2:

```bash
uv run scripts/serve_policy.py --env DROID
```

## Measure action-chunk deadlines

The deadline replay sends two streams of synthetic LIBERO observations. It
measures each stream from its scheduled ready time until the client decodes
the action chunk. It prints the median, p95, and fraction of chunks ready by
the deadline.

Start a scripted policy in one terminal.

```bash
uv run examples/simple_client/deadlines.py serve
```

Run the CPU replay in another terminal.

```bash
uv run examples/simple_client/deadlines.py single --scripted --stagger-ms 20 --deadline-ms 70 --pairs 10
```

For model timing, start a LIBERO policy server, pass its port with `--port`, and
omit `--scripted`. The two streams use separate connections in `single` mode.
With the server and client library from [PR #1103](https://github.com/Physical-Intelligence/openpi/pull/1103),
you can also run `batch` to wait for both observations and send one request.
Use the same `--stagger-ms`, `--deadline-ms`, and `--period-ms` in both runs.

Use `--output timing.json` to save ready, send, and reply timestamps. Set a pair
period long enough for both requests to finish, including the observation
offset. The offered load is the scheduled number of observations per second.
If a pair runs past its period, the replay stops after that pair, prints the
results measured so far, and exits with an error. When using `--output`, the JSON
includes the measured rows and the one-based `spill_pair` number (`null` on
a complete run).
