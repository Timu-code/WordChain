import time

import numpy as np
import pytest

from baselines import GreedyMin, KillerFirst, RandomPolicy
from env import WordChainCore, WordChainEnv, load_words
from evaluate import play

TOY = ["가방", "방학", "학교", "교사", "사과", "과일", "일기", "기차", "차표", "표범",
       "범인", "인사", "사자", "자동", "동기", "기억", "억지", "지도", "도서", "서리"]


def test_no_single_char_and_chain_rule():
    words = load_words("words_v1.txt")
    assert all(len(w) >= 2 for w in words)
    core = WordChainCore(words)
    rng = np.random.default_rng(0)
    core.reset_state()
    core.play_word(0)
    for _ in range(20):
        cand = core.candidates()
        if len(cand) == 0:
            break
        w = int(cand[rng.integers(len(cand))])
        assert core.words[w][0] == core.words[core.chain[-1]][-1]
        core.play_word(w)


def test_used_word_masked():
    core = WordChainCore(TOY)
    core.play_word(TOY.index("가방"))
    assert not core.mask()[TOY.index("가방")]
    assert core.mask()[TOY.index("방학")]


def test_loser_is_who_cannot_continue():
    core = WordChainCore(["가나", "나다"])
    core.play_word(0)           # 가나 -> 나로 시작해야
    core.mover = 1
    assert core.n_options() == 1
    core.play_word(1)           # 나다 -> 다로 시작: 없음
    core.mover = 0
    assert core.n_options() == 0


def test_episode_finite_and_random_selfplay():
    words = load_words("words_v1.txt")
    env = WordChainEnv(words, opponent=RandomPolicy(1), seed=0)
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, info = env.reset()
        done, steps = False, 0
        while not done:
            cand = np.flatnonzero(env.action_masks())
            obs, r, done, trunc, info = env.step(int(cand[rng.integers(len(cand))]))
            steps += 1
            assert steps <= len(words)
        assert info["result"] in ("win", "loss")
        assert r in (1.0, -1.0)


def test_reset_seed_reproducible():
    words = load_words("words_v1.txt")
    a = WordChainEnv(words, opponent=RandomPolicy(5), seed=0)
    b = WordChainEnv(words, opponent=RandomPolicy(5), seed=0)
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    assert np.array_equal(oa, ob) and a.core.chain == b.core.chain


def test_count_vectorization_matches_bruteforce():
    for dueum in (False, True):
        words = load_words("words_v2.txt")[:800]
        core = WordChainCore(words, dueum=dueum)
        rng = np.random.default_rng(1)
        core.reset_state()
        core.play_word(int(rng.integers(core.n)))
        for _ in range(60):
            for c in range(core.k):
                brute = sum(
                    1 for i in range(core.n)
                    if not core.used[i] and core.first[i] in core.allowed[c])
                assert core.eff[c] == brute
            cand = core.candidates()
            if len(cand) == 0:
                break
            core.play_word(int(cand[rng.integers(len(cand))]))


def test_first_second_balance():
    words = load_words("words_v1.txt")
    env = WordChainEnv(words, opponent=RandomPolicy(2), seed=3)
    firsts = sum(env.reset()[1]["agent_first"] for _ in range(1000))
    assert 440 <= firsts <= 560


def test_shaping_reward_is_small_and_terminal_dominates():
    words = load_words("words_v1.txt")
    env = WordChainEnv(words, opponent=RandomPolicy(2), shaping_lambda=0.05, seed=0)
    rng = np.random.default_rng(0)
    env.reset()
    total, done = 0.0, False
    while not done:
        cand = np.flatnonzero(env.action_masks())
        _, r, done, _, info = env.step(int(cand[rng.integers(len(cand))]))
        total += r
    assert (total > 0) == (info["result"] == "win")
    assert abs(total) < 1.5


def test_dueum_mask_allows_both_letters():
    core = WordChainCore(["가리", "리본", "이모", "모자"], dueum=True)
    core.play_word(0)  # 가리 -> 리 or 이
    m = core.mask()
    assert m[1] and m[2] and not m[3]


def test_baselines_play_legal_and_greedy_beats_random():
    words = load_words("words_v1.txt")
    r = play(GreedyMin(0), RandomPolicy(1), words, n_games=400, seed=0)
    assert r["win_rate"] > 0.55
    r = play(KillerFirst(0), RandomPolicy(1), words, n_games=400, seed=0)
    assert r["win_rate"] > 0.5


def test_speed_recorded():
    words = load_words("words_v2.txt")
    env = WordChainEnv(words, opponent=RandomPolicy(0), seed=0)
    rng = np.random.default_rng(0)
    steps = 0
    t0 = time.time()
    while time.time() - t0 < 2.0:
        env.reset()
        done = False
        while not done:
            cand = np.flatnonzero(env.action_masks())
            _, _, done, _, _ = env.step(int(cand[rng.integers(len(cand))]))
            steps += 1
    sps = steps / (time.time() - t0)
    print(f"\nsteps/s (v2, N={len(words)}): {sps:.0f}")
    assert sps > 1000
