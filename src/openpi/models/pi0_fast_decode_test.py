from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as _model
from openpi.models import pi0_fast


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        ([[1, 3, 3, 3], [2, 2, 1, 3]], [[1, 0, 0, 0], [2, 2, 1, 0]]),
        ([[2, 1, 3, 3], [3, 2, 3, 2]], [[2, 1, 0, 0], [3, 2, 3, 2]]),
        ([[2, 1, 3, 3]], [[2, 1, 0, 0]]),
    ],
)
def test_sample_actions_stops_each_sequence_at_eos(predictions, expected):
    # Script the next-token logits so rows can emit EOS (1) on different steps.
    tokens = jnp.asarray(predictions)
    batch_size, steps = tokens.shape
    # The final decode call also produces logits for an unused next token.
    tokens = jnp.pad(tokens, ((0, 0), (0, 1)))

    def llm(ids=None, *, embed_only=False, kv_cache=None, **kwargs):
        if embed_only:
            return ids[..., None].astype(jnp.float32)
        step = 0 if kv_cache is None else kv_cache
        logits = jax.nn.one_hot(tokens[:, step], 4)
        return logits[:, None, :], step + 1, None

    def embed_inputs(obs):
        return (
            jnp.zeros((batch_size, 1, 1)),
            jnp.ones((batch_size, 1), dtype=bool),
            jnp.zeros((batch_size, 1), dtype=int),
        )

    model = SimpleNamespace(PaliGemma=SimpleNamespace(llm=llm), embed_inputs=embed_inputs)
    obs = _model.Observation(images={}, image_masks={}, state=jnp.zeros((batch_size, 1)))
    result = pi0_fast.Pi0FAST.sample_actions(model, jax.random.key(0), obs, max_decoding_steps=steps)
    np.testing.assert_array_equal(result, expected)
