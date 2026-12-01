"""서버 없이 브라우저에서 도는 웹 대전 사이트를 만든다(GitHub Pages용).

사용: python src/build_site.py [--out _site]     → _site/index.html을 정적 파일 서버로 열면 된다
      로컬 확인: python -m http.server 8000 --directory _site  → http://127.0.0.1:8000

게임 코드(src/*.py)는 브라우저 안의 Python(Pyodide)이 실행한다(web/pyworker.js).
AI 모델은 torch 대신 numpy용 파일(policy.npz, src/export_policy.py)을 쓴다.
"""
import argparse
import json
import os
import shutil

from env import ROOT
from game_session import PRESETS
from web_api import preset_files

# 브라우저에서 import하는 게임 코드. 새 모듈을 game_session이나 web_api에서 import하면 여기에도 넣는다.
PY_SOURCES = ["env.py", "rules.py", "baselines.py", "minimax.py", "game_session.py", "web_api.py"]


def build(out):
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    html = open(os.path.join(ROOT, "web", "index.html"), encoding="utf-8").read()
    tag = '<meta name="wc-mode" content="server">'
    assert html.count(tag) == 1
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html.replace(tag, tag.replace("server", "static")))
    shutil.copy(os.path.join(ROOT, "web", "pyworker.js"), out)
    shutil.copytree(os.path.join(ROOT, "web", "fonts"), os.path.join(out, "fonts"))
    open(os.path.join(out, ".nojekyll"), "w").close()       # GitHub Pages가 파일을 가공하지 않게

    common = [f"src/{f}" for f in PY_SOURCES] + ["data/definitions.json"]
    presets = {k: preset_files(k) for k in PRESETS}
    for rel in common + [f for fs in presets.values() for f in fs]:
        src = os.path.join(ROOT, rel)
        if not os.path.exists(src):
            raise FileNotFoundError(f"{rel}가 없습니다. 모델이면 python src/export_policy.py를 먼저 실행하세요.")
        dst = os.path.join(out, "py", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
    json.dump(dict(common=common, presets=presets), open(os.path.join(out, "py", "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"{os.path.relpath(out)}: 파일 {sum(len(fs) for _, _, fs in os.walk(out))}개, {size / 2**20:.1f}MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "_site"))
    build(ap.parse_args().out)
