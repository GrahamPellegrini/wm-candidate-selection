import pickle
from types import SimpleNamespace

from wm_candidate_selection.world_model.vjepa2_ac.io import load_windows_map


def test_window_map(tmp_path):
    path = tmp_path / "windows.pkl"
    window = SimpleNamespace(task="task", episode_id="episode", t0=3, mp4_path="video.mp4")
    path.write_bytes(pickle.dumps([window]))
    assert load_windows_map(path)["task/episode/3"].t0 == 3
