import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

spec = importlib.util.spec_from_file_location('panthera_converter', Path(__file__).with_name('convert_to_lerobot.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_current_observation_predicts_next_commands_and_terminal_hold():
    q = np.arange(21, dtype=np.float32).reshape(3, 7)
    state, actions = m.align_commands(q, 'current-next')
    np.testing.assert_array_equal(state, q)
    np.testing.assert_array_equal(actions, q[[1, 2, 2]])
    for t in range(3):
        chunk = actions[np.minimum(t + np.arange(50), 2)]
        np.testing.assert_array_equal(chunk, q[np.minimum(t + 1 + np.arange(50), 2)])
    # Delta -> absolute reconstruction must recover next command, not current one.
    np.testing.assert_array_equal((actions - state) + state, q[[1, 2, 2]])


def test_single_frame_and_invalid_commands():
    q = np.zeros((1, 7), np.float32)
    state, action = m.align_commands(q, 'current-next')
    np.testing.assert_array_equal(state, action)
    for bad in [np.zeros((0, 7)), np.zeros((2, 6)), np.full((2, 7), np.nan)]:
        with pytest.raises(ValueError):
            m.align_commands(bad, 'current-next')


def test_color_marker_prevents_double_swap():
    rgb = SimpleNamespace(attrs={'color_space': 'RGB'})
    assert m.resolve_color(rgb, 'auto') == 'rgb'
    with pytest.raises(ValueError, match='already marked RGB'):
        m.resolve_color(rgb, 'legacy-rb-swapped')
    with pytest.raises(ValueError, match='Unmarked'):
        m.resolve_color(SimpleNamespace(attrs={}), 'auto')
    image = np.full((4, 4, 3), [230, 20, 10], np.uint8)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format='PNG')
    np.testing.assert_array_equal(m.decode(buf.getvalue(), 'legacy-rb-swapped'), image[..., ::-1])
    np.testing.assert_array_equal(m.decode(buf.getvalue(), 'rgb'), image)


def test_episode_language_is_stable_and_never_crosses_pools():
    for ep in range(20):
        seen = [f'bottle {ep}: lift', f'bottle {ep}: place']
        first = m.choose_prompt(seen, 0, ep, 'episode-seen')
        assert first in seen
        assert m.choose_prompt(seen, 0, ep, 'episode-seen') == first
    with pytest.raises(ValueError):
        m.choose_prompt([], 0, 1, 'episode-seen')


def test_export_refuses_existing_directory_before_reading_source(tmp_path, monkeypatch):
    target=tmp_path/'existing'
    target.mkdir()
    sentinel=target/'keep.txt'
    sentinel.write_text('original')
    monkeypatch.setattr('sys.argv',['convert','--raw',str(tmp_path/'missing'),'--out',str(target),'--repo-id','local/test'])
    with pytest.raises(FileExistsError):
        m.main()
    assert sentinel.read_text()=='original'
