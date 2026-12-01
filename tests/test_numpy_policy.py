import numpy as np
import pytest

from env import WordChainCore, load_words
from game_session import PRESETS, _load_model


@pytest.mark.parametrize("preset", list(PRESETS))
def test_numpy_policy_matches_torch(preset):
    """배포용 numpy 정책이 학습된 torch 모델과 모든 상태에서 같은 수를 고른다."""
    p = PRESETS[preset]
    npol, dim, used = _load_model(p["run"], backend="numpy")
    tpol, tdim, _ = _load_model(p["run"], backend="torch")
    assert dim == tdim
    core = WordChainCore(load_words(p["words"]), dueum=p["dueum"], used_obs=used)
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(15):
        core.reset_state()
        while True:
            cand = core.candidates()
            if len(cand) == 0:
                break
            obs, mask = core.observe(core.mover)[:dim], core.mask()
            assert npol.best(obs, mask) == tpol.best(obs, mask)
            checked += 1
            core.play_word(int(rng.choice(cand)))
            core.mover = 1 - core.mover
    assert checked > 50


def test_web_uses_numpy_when_exported():
    from game_session import NumpyPolicy
    for p in PRESETS.values():
        assert isinstance(_load_model(p["run"])[0], NumpyPolicy)
