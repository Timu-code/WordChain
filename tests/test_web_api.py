import json
import os

import web_api
from game_session import PRESETS


def call(h, path, body=None):
    out = json.loads(h.handle(path, json.dumps(body)))
    return out["status"], out["data"]


def test_static_handler_full_game():
    """브라우저 버전(StaticHandler)으로 한 판을 끝까지 둔다."""
    h = web_api.StaticHandler()
    st, o = call(h, "/api/options")
    assert st == 200 and set(o["presets"]) == set(PRESETS)
    st, s = call(h, "/api/new", dict(preset="v35", opponent="ai", seed="3", human_first=True))
    assert st == 200 and s["seed"] == 3 and s["verdict"]
    while not s["over"]:
        st, hint = call(h, "/api/hints?q=")
        st, s = call(h, "/api/move", dict(word=hint["words"][0]))
        assert st == 200
    assert s["winner"] in ("human", "ai")


def test_static_handler_errors():
    h = web_api.StaticHandler()
    assert call(h, "/api/move", dict(word="x"))[0] == 400            # 게임 전
    assert call(h, "/api/hints?q=")[1] == dict(words=[], total=0)
    st, d = call(h, "/api/new", dict(preset="v35", seed="abc"))
    assert st == 400 and "시드" in d["error"]
    assert call(h, "/api/new", dict(preset="없는목록"))[0] == 400
    call(h, "/api/new", dict(preset="v35", opponent="greedy", seed="1"))
    st, d = call(h, "/api/move", dict(word="없는단어"))
    assert st == 400 and "단어 목록" in d["error"]
    st, d = call(h, "/api/hints?q=%EC%9D%BC")                         # 한글 q("일")도 풀어서 쓴다
    assert st == 200 and all(w.startswith("일") for w in d["words"])


def test_build_site(tmp_path):
    """정적 사이트에 브라우저 실행에 필요한 파일이 모두 들어간다."""
    import build_site
    out = tmp_path / "site"
    build_site.build(str(out))
    html = (out / "index.html").read_text(encoding="utf-8")
    assert '<meta name="wc-mode" content="static">' in html
    assert (out / "pyworker.js").exists() and (out / ".nojekyll").exists()
    man = json.loads((out / "py" / "manifest.json").read_text(encoding="utf-8"))
    files = man["common"] + [f for fs in man["presets"].values() for f in fs]
    assert set(man["presets"]) == set(PRESETS)
    assert all((out / "py" / f).exists() for f in files)
    assert not any(f.endswith(".zip") for f in files)                 # torch 모델 파일은 넣지 않는다
    # 게임 코드가 import하는 모듈이 사이트에 모두 들어 있다
    srcs = {os.path.basename(f)[:-3] for f in man["common"] if f.endswith(".py")}
    for f in man["common"]:
        if f.endswith(".py"):
            for line in (out / "py" / f).read_text(encoding="utf-8").splitlines():
                if line.startswith(("from ", "import ")):
                    mod = line.split()[1].split(".")[0]
                    assert mod in srcs or mod in {"json", "math", "os", "random", "numpy", "gymnasium", "argparse",
                                                  "shutil", "time", "re", "collections", "itertools", "functools",
                                                  "dataclasses", "typing", "urllib", "unicodedata", "sys"}, (f, mod)
