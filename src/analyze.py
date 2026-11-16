"""학습 곡선 그래프와 체크포인트 승률 행렬 (명세 6.3, 9.3).

사용:
  python src/analyze.py curves ppo_v1_random ppo_v1_selfplay      # runs/<name>/seed*/eval.jsonl
  python src/analyze.py matrix ppo_v1_selfplay 0 words_v1.txt      # 체크포인트 간 전체 쌍 대결
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sb3_contrib import MaskablePPO

from env import ROOT, WordChainCore, load_words
from evaluate import play
from selfplay import ModelPolicy

RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def read_eval(name):
    runs = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", name, "seed*", "eval.jsonl"))):
        with open(p, encoding="utf-8") as f:
            runs[p] = [json.loads(line) for line in f]
    return runs


def curves(names):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for name in names:
        runs = read_eval(name)
        if not runs:
            continue
        for ax, opp in zip(axes, ("random", "greedy", "killer")):
            steps = [r["steps"] for r in next(iter(runs.values()))]
            ys = np.array([[r[opp] for r in rs] for rs in runs.values()])
            m, s = ys.mean(0), ys.std(0)
            ax.plot(steps, m, label=f"{name} (시드 {len(runs)})")
            ax.fill_between(steps, m - s, m + s, alpha=0.2)
            ax.set_title(f"vs {opp}")
            ax.set_xlabel("steps")
            ax.grid(alpha=0.3)
    axes[0].set_ylabel("승률")
    axes[0].legend(fontsize=8)
    out = os.path.join(RES, "curves_" + "_".join(names) + ".png")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print("saved", out)


def matrix(name, seed, words_name, games=200):
    words = load_words(words_name)
    cfg = json.load(open(os.path.join(ROOT, "runs", name, f"seed{seed}", "config.json"), encoding="utf-8"))
    core = WordChainCore(words, dueum=cfg["dueum"], used_obs=cfg.get("used_obs", False))
    paths = sorted(glob.glob(os.path.join(ROOT, "runs", name, f"seed{seed}", "ckpt_*.zip")),
                   key=lambda p: int(re.search(r"ckpt_(\d+)", p).group(1)))
    paths = paths[:: max(1, len(paths) // 8)] + [os.path.join(ROOT, "runs", name, f"seed{seed}", "final.zip")]
    labels = [re.search(r"(ckpt_\d+|final)", p).group(1) for p in paths]
    pols = [ModelPolicy(MaskablePPO.load(p, device="cpu").policy, deterministic=False) for p in paths]
    n = len(pols)
    M = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                M[i, j] = play(pols[i], pols[j], words, n_games=games, seed=5, core=core)["win_rate"]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="RdBu")
    ax.set_xticks(range(n), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_title(f"{name} seed{seed}: 행 정책의 열 정책 상대 승률")
    fig.colorbar(im)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.tight_layout()
    out = os.path.join(RES, f"matrix_{name}_seed{seed}.png")
    fig.savefig(out, dpi=140)
    np.savetxt(os.path.join(RES, f"matrix_{name}_seed{seed}.csv"), M, delimiter=",", fmt="%.3f")
    print("saved", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "curves":
        curves(sys.argv[2:])
    elif cmd == "matrix":
        matrix(sys.argv[2], int(sys.argv[3]), sys.argv[4])
