"""학습한 정책을 소규모 어휘(v1_mini)에서 minimax 최적 정책과 비교한다.

사용: python src/eval_minimax.py <run이름> <seed> [체크포인트 이름=final]
지표: (1) minimax 상대 승률, (2) 이길 수 있는 상태에서 승리 수를 고른 비율.
"""
import os
import sys

import numpy as np
from sb3_contrib import MaskablePPO

from env import ROOT, WordChainCore, load_words
from evaluate import play
from minimax import Minimax
from selfplay import ModelPolicy

name, seed = sys.argv[1], int(sys.argv[2])
ckpt = sys.argv[3] if len(sys.argv) > 3 else "final"
words = load_words("words_v1_mini.txt")
import json
cfg = json.load(open(os.path.join(ROOT, "runs", name, f"seed{seed}", "config.json"), encoding="utf-8"))
core = WordChainCore(words, dueum=False, used_obs=cfg.get("used_obs", False))
mm = Minimax(core, node_limit=80_000_000, seed=0)
model = MaskablePPO.load(os.path.join(ROOT, "runs", name, f"seed{seed}", ckpt), device="cpu")
me = ModelPolicy(model.policy, deterministic=True)

r = play(me, mm, words, n_games=1000, seed=0, core=core)
print(f"vs Minimax 승률 {r['win_rate']:.3f} CI[{r['ci'][0]:.3f},{r['ci'][1]:.3f}] "
      f"선 {r['first_win_rate']:.3f} 후 {r['second_win_rate']:.3f}")

# 무작위 진행 중 '이기는 수가 존재하는 상태'에서 정책이 승리 수를 고른 비율
rng = np.random.default_rng(1)
hit = tot = 0
for g in range(2000):
    core.reset_state()
    while True:
        w = int(rng.integers(core.n))
        if core.eff[core.last[w]] - core.self_follow[w] >= 1:
            break
    core.play_word(w)
    mover = 0
    while core.n_options() > 0:
        core.mover = mover
        cand = [int(x) for x in core.candidates()]
        used = mm._used_mask()
        win = {x for x in cand if not mm.wins(mm.last[x], used | (1 << x))}
        a = me.act(core)
        if win:
            tot += 1
            hit += a in win
        # 진행은 무작위로(다양한 상태 방문)
        core.play_word(int(rng.choice(cand)))
        mover = 1 - mover
print(f"승리 수가 있는 상태 {tot}개 중 정책이 승리 수 선택: {hit / max(1, tot):.3f}")
