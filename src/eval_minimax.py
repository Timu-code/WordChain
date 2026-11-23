"""학습한 정책을 minimax 최적 정책과 비교한다. 어휘·관측 설정은 실행 폴더의 config.json을 따른다.

사용: python src/eval_minimax.py <run이름> <seed> [체크포인트 이름=final]
지표: (1) minimax 상대 승률(선공/후공 분리), (2) 이길 수 있는 상태에서 승리 수를 고른 비율.
여러 모델을 한 번에 평가하려면 eval_minimax_batch.py를 쓴다.
"""
import json
import os
import sys

import numpy as np
from sb3_contrib import MaskablePPO

from env import ROOT, WordChainCore, load_words
from evaluate import play
from minimax import Minimax
from selfplay import ModelPolicy


class _PerGame:
    """게임이 시작될 때마다 minimax 기억(메모)을 비운다.

    어휘가 43단어 이상이면 게임마다 처음 보는 상태가 대부분이라 메모를 공유해도 거의 재사용되지 않고
    메모리만 계속 늘어난다. 비우면 메모리가 게임 하나 분량으로 일정하다. 노드 한도도 게임당 한도가 된다.
    """

    def __init__(self, mm, clear=True):
        self.mm, self.total, self.clear = mm, 0, clear

    def reset(self):
        if not self.clear:   # 35단어 이하에서는 상태가 반복돼 메모를 공유하는 편이 훨씬 빠르다
            return
        self.total += self.mm.nodes
        self.mm.nodes = 0
        self.mm.memo.clear()

    def act(self, core):
        if core.n_used <= 2:   # minimax의 첫 차례(시작 단어 직후 또는 상대가 한 수 둔 직후) = 새 게임
            self.reset()
        return self.mm.act(core)


def evaluate_policy(me, words, used_obs=False, dueum=False, games=1000, pos_games=300,
                    node_limit=20_000_000, share_memo=False):
    """me: act(core) 인터페이스를 가진 정책. node_limit은 게임 하나(또는 판정 대상 상태 하나)당 minimax 노드 한도."""
    core = WordChainCore(words, dueum=dueum, used_obs=used_obs)
    mm = Minimax(core, node_limit=node_limit, seed=0)
    pg = _PerGame(mm, clear=not share_memo)
    r = play(me, pg, words, n_games=games, seed=0, core=core)

    # 무작위 진행 중 '이기는 수가 존재하는 상태'에서 정책이 승리 수를 고른 비율
    rng = np.random.default_rng(1)
    hit = tot = 0
    for _ in range(pos_games):
        pg.reset()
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
            core.play_word(int(rng.choice(cand)))   # 진행은 무작위로(다양한 상태 방문)
            mover = 1 - mover
    pg.reset()
    return dict(win_rate=r["win_rate"], ci_lo=r["ci"][0], ci_hi=r["ci"][1],
                first=r["first_win_rate"], second=r["second_win_rate"],
                hit=hit / max(1, tot), n_pos=tot, n_games=games, n_pos_games=pos_games, nodes=pg.total + mm.nodes)


def evaluate_run(name, seed, ckpt="final", **kw):
    run = os.path.join(ROOT, "runs", name, f"seed{seed}")
    with open(os.path.join(run, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    words = load_words(cfg["words"])
    model = MaskablePPO.load(os.path.join(run, ckpt), device="cpu")
    me = ModelPolicy(model.policy, deterministic=True)
    res = evaluate_policy(me, words, used_obs=cfg.get("used_obs", False),
                          dueum=cfg.get("dueum", False), **kw)
    res.update(name=name, seed=seed, words=cfg["words"], n_words=len(words),
               used_obs=cfg.get("used_obs", False))
    return res


if __name__ == "__main__":
    r = evaluate_run(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "final")
    print(f"vs Minimax 승률 {r['win_rate']:.3f} CI[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] "
          f"선 {r['first']:.3f} 후 {r['second']:.3f}")
    print(f"승리 수가 있는 상태 {r['n_pos']}개 중 정책이 승리 수 선택: {r['hit']:.3f}")
