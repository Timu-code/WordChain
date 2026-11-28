import math

import numpy as np
import pytest

from env import TOP_M, WordChainCore, WordChainEnv, load_words


def old_observe(core, player):
    """압축 옵션을 넣기 전의 관측 계산(기존 실험과 같아야 한다)."""
    obs = np.zeros(2 * core.k + 2 + (core.n if core.used_obs else 0), dtype=np.float32)
    if core.req is not None:
        obs[core.req] = 1.0
    obs[core.k:2 * core.k] = np.log1p(np.maximum(core.eff, 0)) / core.norm
    obs[2 * core.k] = core.n_used / core.n
    obs[2 * core.k + 1] = 1.0 if player == 0 else 0.0
    if core.used_obs:
        obs[2 * core.k + 2:] = core.used
    return obs


def random_states(core, rng, games=20):
    for _ in range(games):
        core.reset_state()
        yield
        while True:
            cand = core.candidates()
            if len(cand) == 0:
                break
            core.play_word(int(rng.choice(cand)))
            yield


@pytest.mark.parametrize("used", [False, True])
def test_full_mode_unchanged(used):
    core = WordChainCore(load_words("words_v1.txt"), dueum=True, used_obs=used)
    for _ in random_states(core, np.random.default_rng(0)):
        for p in (0, 1):
            assert np.array_equal(core.observe(p), old_observe(core, p))


def test_compressed_dims_and_values():
    words = load_words("words_v2.txt")
    jamo = WordChainCore(words, dueum=True, obs_mode="jamo")
    topm = WordChainCore(words, dueum=True, obs_mode="topm")
    assert jamo.obs_dim == 117 and topm.obs_dim == 2 * (TOP_M + 1) + 2
    assert topm.obs_dim < 1330 and jamo.obs_dim < 1330            # 기존 1,330차원보다 작다
    assert (topm.slot < topm.m).sum() == TOP_M                     # 상위 M 글자는 각자 칸을 가진다
    rng = np.random.default_rng(1)
    for _ in random_states(jamo, rng, games=5):
        o = jamo.observe(0)
        assert o.shape == (117,) and np.all(o >= 0) and np.all(o <= 1 + 1e-6)
        assert o[:68].sum() == (3 if jamo.req is not None else 0)  # 초성·중성·종성 하나씩
    for _ in random_states(topm, rng, games=5):
        o = topm.observe(1)
        m1 = topm.m + 1
        assert o.shape == (topm.obs_dim,) and np.all(o >= 0) and np.all(o <= 1 + 1e-6)
        assert o[:m1].sum() == (1 if topm.req is not None else 0)


def test_observe_other_mode_and_used():
    core = WordChainCore(load_words("words_v1.txt"), used_obs=True)
    assert core.observe(0, mode="jamo", used=False).shape == (117,)
    assert core.observe(0, mode="jamo", used=True).shape == (117 + core.n,)
    assert core.observe(0, mode="full", used=False).shape == (2 * core.k + 2,)


@pytest.mark.parametrize("mode", ["jamo", "topm"])
def test_env_runs_with_compressed_obs(mode):
    env = WordChainEnv(load_words("words_v1.txt"), dueum=True, obs_mode=mode, seed=0,
                       opponent=__import__("baselines").RandomPolicy(0))
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    for _ in range(30):
        a = int(np.flatnonzero(env.action_masks())[0])
        obs, r, done, _, _ = env.step(a)
        assert obs.shape == env.observation_space.shape and math.isfinite(r)
        if done:
            obs, _ = env.reset()
