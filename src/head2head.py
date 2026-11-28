"""학습한 모델끼리 직접 대전시켜 총당 승률표를 만든다(minimax·기준선 불필요).

사용: python src/head2head.py exp1_R exp1_B exp1_P exp1_M [--games 200] [--out results/h2h.md]

- 같은 어휘·같은 두음법칙 설정인 실행 이름들만 한 번에 비교한다. 관측 설계(집계/사용 여부 포함)는 섞어도 된다.
- 설정마다 시드 3개씩의 모든 시드 쌍(최대 9쌍)에서, 두 모델이 결정적으로(argmax) 두고 선공/후공을 번갈아 대결한다.
- 표의 값은 '행 설정이 열 설정을 이긴 비율'의 시드 쌍 평균 ± 표준편차이다. 무승부가 없으므로 반대편은 100에서 뺀 값이다.
"""
import argparse
import glob
import itertools
import json
import os
import re

import numpy as np
from sb3_contrib import MaskablePPO

from env import ROOT, WordChainCore, load_words
from evaluate import play
from selfplay import ModelPolicy


class TruncPolicy(ModelPolicy):
    """사용 여부 벡터가 덧붙은 관측에서 앞부분(집계 관측)만 잘라 쓰는 모델."""

    def __init__(self, policy, dim, mode="full", used=False):
        super().__init__(policy, deterministic=True)
        self.dim, self.mode, self.used = dim, mode, used

    def act(self, core):
        import torch
        obs = core.observe(core.mover, mode=self.mode, used=self.used)[: self.dim]   # 모델마다 자기 관측 방식으로
        with torch.no_grad():
            a, _ = self.policy.predict(obs, action_masks=core.mask(), deterministic=True)
        return int(a)


def h2h_matrix(pols, words, dueum=False, games=200, seed=0):
    """pols: {이름: [정책, ...]}(이름마다 시드별 정책). 모든 정책은 관측 앞부분이 같은 core에서 act(core)로 동작해야 한다."""
    core = WordChainCore(words, dueum=dueum, used_obs=True)
    names = list(pols)
    cell = {}
    for a, b in itertools.combinations(names, 2):
        vals = [play(pa, pb, words, n_games=games, seed=seed, core=core)["win_rate"]
                for pa in pols[a] for pb in pols[b]]
        cell[(a, b)] = vals
        cell[(b, a)] = [1 - v for v in vals]
    return names, cell


def load_group(names):
    pols, cfgs = {}, {}
    for n in names:
        paths = sorted(glob.glob(os.path.join(ROOT, "runs", n, "seed*", "final.zip")),
                       key=lambda p: int(re.search(r"seed(\d+)", p).group(1)))
        assert paths, f"{n}: final.zip 없음"
        cfg = json.load(open(os.path.join(os.path.dirname(paths[0]), "config.json"), encoding="utf-8"))
        cfgs[n] = cfg
        pols[n] = []
        for p in paths:
            model = MaskablePPO.load(p[:-4], device="cpu")
            pols[n].append(TruncPolicy(model.policy, model.observation_space.shape[0], cfg.get("obs_mode", "full"), cfg.get("used_obs", False)))
    first = cfgs[names[0]]
    for n in names:
        assert cfgs[n]["words"] == first["words"] and cfgs[n].get("dueum", False) == first.get("dueum", False), \
            f"{n}: 어휘/두음법칙 설정이 다릅니다"
    return pols, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--out", default=os.path.join("results", "h2h.md"))
    args = ap.parse_args()
    pols, cfg = load_group(args.names)
    words = load_words(cfg["words"])
    names, cell = h2h_matrix(pols, words, cfg.get("dueum", False), args.games)
    f = lambda v: f"{100 * np.mean(v):.1f} ± {100 * np.std(v):.1f}"
    L = [f"# 모델끼리 직접 대전 ({cfg['words']}, {len(words)}단어, 두음법칙 {'켬' if cfg.get('dueum') else '끔'})", "",
         f"행 설정이 열 설정을 이긴 비율(%). 시드 쌍 평균 ± 표준편차, 쌍마다 {args.games}판(선공/후공 반반), 두 모델 모두 argmax.", "",
         "| 행 \\ 열 | " + " | ".join(names) + " | 평균 |", "|---|" + "---|" * (len(names) + 1)]
    for a in names:
        row = [("-" if a == b else f(cell[(a, b)])) for b in names]
        avg = np.mean([np.mean(cell[(a, b)]) for b in names if b != a])
        L.append(f"| {a} | " + " | ".join(row) + f" | {100 * avg:.1f} |")
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("저장:", out)


if __name__ == "__main__":
    main()
