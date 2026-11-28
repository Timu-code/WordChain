"""MaskablePPO 학습 (PPO + 불가능한 행동 마스킹).

사용: python src/train.py --config configs/ppo_v1_random.json [--set key=JSON값 ...]
설정 파일의 키가 기본값을 덮어쓴다. 결과: runs/<name>/seed<n>/
"""
import argparse
import json
import os
import time

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from baselines import GreedyMin, KillerFirst, RandomPolicy, make_baseline
from env import ROOT, WordChainCore, WordChainEnv, load_words
from evaluate import play
from selfplay import MixedOpponent, ModelPolicy, PolicyPool

# 행동이 수천 개면 float32 확률 합의 미세한 오차가 PyTorch 검증 허용치(1e-6)를 넘어 학습이 멈출 수 있다
# (ext_daily_on 시드 1, 6,981단어). 가중치와 확률에는 NaN이 없었고 학습 계산에는 영향이 없다.
torch.distributions.Distribution.set_default_validate_args(False)

DEFAULT = dict(
    name="ppo_v1_random", words="words_v1.txt", dueum=False, used_obs=False, obs_mode="full",
    opponent="random",          # random | greedy | killer | selfplay
    shaping_lambda=0.0, total_steps=300_000, n_envs=8, n_steps=256,
    batch_size=256, n_epochs=10, lr=3e-4, lr_floor=3e-5, gamma=0.99, gae_lambda=0.95,
    clip_range=0.2, ent_coef=0.01, net_arch=[256, 256],
    eval_every=50_000, eval_games=200, snapshot_every=50_000, pool_size=20, seed=0,
    p_latest=0.5, p_past=0.3,   # opponent=selfplay일 때 상대 비율. 나머지(1-합)는 기준선
)


class EvalCallback(BaseCallback):
    """주기적으로 기준선 상대 고정 평가를 하고 풀에 스냅샷을 추가한다."""

    def __init__(self, cfg, words, run_dir, pool=None):
        super().__init__()
        self.cfg, self.run_dir, self.pool = cfg, run_dir, pool
        self.core = WordChainCore(words, dueum=cfg["dueum"], used_obs=cfg["used_obs"], obs_mode=cfg["obs_mode"])
        self.words = words
        self.next_eval = cfg["eval_every"]
        self.next_snap = cfg["snapshot_every"]
        self.log_path = os.path.join(run_dir, "eval.jsonl")
        self.t0 = time.time()

    def evaluate(self):
        me = ModelPolicy(self.model.policy, deterministic=True)
        rec = {"steps": int(self.num_timesteps), "time": round(time.time() - self.t0, 1)}
        for nm, pol in (("random", RandomPolicy(11)), ("greedy", GreedyMin(12)), ("killer", KillerFirst(13))):
            r = play(me, pol, self.words, n_games=self.cfg["eval_games"], seed=123, core=self.core)
            rec[nm] = round(r["win_rate"], 3)
            rec[nm + "_first"] = round(r["first_win_rate"], 3)
            rec[nm + "_second"] = round(r["second_win_rate"], 3)
            self.logger.record(f"eval/win_vs_{nm}", r["win_rate"])
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(rec, flush=True)
        self.logger.dump(self.num_timesteps)

    def _on_step(self):
        if self.pool is not None and self.num_timesteps >= self.next_snap:
            self.pool.add(self.model.policy)
            self.next_snap += self.cfg["snapshot_every"]
            self.model.save(os.path.join(self.run_dir, f"ckpt_{self.num_timesteps}"))
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval += self.cfg["eval_every"]
        return True

    def _on_training_start(self):
        # 같은 폴더에서 다시 시작해도 이전(중단된) 실행의 기록이 섞이지 않도록 평가 기록을 비운다.
        open(self.log_path, "w", encoding="utf-8").close()
        if self.pool is not None:
            self.pool.add(self.model.policy)
        self.evaluate()


def load_config(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[], help="key=JSON값 덮어쓰기")
    args = ap.parse_args(argv)
    cfg = dict(DEFAULT)
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    return cfg


def main():
    cfg = load_config()
    words = load_words(cfg["words"])
    run_dir = os.path.join(ROOT, "runs", cfg["name"], f"seed{cfg['seed']}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)

    pool = PolicyPool(cfg["pool_size"]) if cfg["opponent"] == "selfplay" else None

    def make(i):
        def _f():
            if pool is not None:
                opp = MixedOpponent(pool, seed=cfg["seed"] * 100 + i,
                                  p_latest=cfg["p_latest"], p_past=cfg["p_past"])
            else:
                opp = make_baseline(cfg["opponent"], seed=cfg["seed"] * 100 + i)
            return WordChainEnv(words, opponent=opp, dueum=cfg["dueum"], used_obs=cfg["used_obs"], obs_mode=cfg["obs_mode"],
                                shaping_lambda=cfg["shaping_lambda"], seed=cfg["seed"] * 100 + i)
        return _f

    venv = DummyVecEnv([make(i) for i in range(cfg["n_envs"])])
    lr0, floor = cfg["lr"], cfg["lr_floor"]
    model = MaskablePPO(
        "MlpPolicy", venv, learning_rate=lambda p: max(floor, lr0 * p),
        n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
        gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"], clip_range=cfg["clip_range"],
        ent_coef=cfg["ent_coef"], policy_kwargs=dict(net_arch=list(cfg["net_arch"])),
        seed=cfg["seed"], tensorboard_log=os.path.join(run_dir, "tb"), device="cpu", verbose=0)
    cb = EvalCallback(cfg, words, run_dir, pool)
    t0 = time.time()
    model.learn(cfg["total_steps"], callback=cb, progress_bar=False)
    model.save(os.path.join(run_dir, "final"))
    print(f"done in {time.time() - t0:.0f}s ->", run_dir)


if __name__ == "__main__":
    main()
