"""웹 대전 모델의 정책 신경망을 numpy 파일(policy.npz)로 내보낸다. 배포 서버는 torch 없이 이 파일만 쓴다.

사용: python src/export_policy.py            # 웹 대전 프리셋의 모델 4개
      python src/export_policy.py exp1_M     # 지정한 모델
결과: models/<이름>/seed<시드>/policy.npz  (정책 쪽 층의 가중치와 편향, 활성화 함수 이름)
"""
import argparse
import os

import numpy as np

from env import ROOT


def export(run, seed=0):
    import torch.nn as nn
    from sb3_contrib import MaskablePPO
    d = os.path.join(ROOT, "models", run, f"seed{seed}")
    pol = MaskablePPO.load(os.path.join(d, "final"), device="cpu").policy
    layers = list(pol.mlp_extractor.policy_net) + [pol.action_net]
    acts = {type(m).__name__ for m in layers if not isinstance(m, nn.Linear)}
    assert acts <= {"Tanh", "ReLU"} and len(acts) <= 1, acts
    lin = [m for m in layers if isinstance(m, nn.Linear)]
    arrays = {}
    for i, m in enumerate(lin):
        arrays[f"W{i}"] = m.weight.detach().numpy().T.astype(np.float32)   # x @ W + b
        arrays[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
    path = os.path.join(d, "policy.npz")
    np.savez_compressed(path, n_layers=len(lin), act=(acts or {"Tanh"}).pop(), **arrays)
    print(f"{run}: 층 {len(lin)}개, 입력 {lin[0].in_features}, 출력 {lin[-1].out_features}, "
          f"{os.path.getsize(path) / 2**20:.1f}MB → {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    from game_session import PRESETS
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    for run in a.runs or [p["run"] for p in PRESETS.values()]:
        export(run)
