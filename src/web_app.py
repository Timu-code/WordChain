"""웹 서버(사람 대 AI 끝말잇기). 사용: python src/web_app.py [--port 5000] [--host 127.0.0.1]
→ 브라우저에서 http://127.0.0.1:5000

접속자(브라우저 탭)마다 게임을 따로 둔다. 페이지가 처음 열릴 때 만든 게임 ID를 요청 헤더 X-Game-Id로 보낸다
(배포 화면이 iframe 안에 열리면 쿠키가 막힐 수 있어 쿠키를 쓰지 않는다). 오래 쓰지 않은 게임은 지운다.
서버 없이 브라우저에서 돌리는 버전: src/build_site.py
"""
import argparse
import os
import re
import threading
import time
from collections import OrderedDict

from flask import Flask, jsonify, request, send_from_directory

import web_api
from game_session import PRESETS, _load_model
from env import ROOT

app = Flask(__name__)
WEB = os.path.join(ROOT, "web")
MAX_GAMES = 200          # 동시에 들고 있는 게임 수 상한(넘으면 가장 오래 안 쓴 게임부터 지움)
IDLE_SEC = 60 * 60       # 이 시간 동안 안 쓴 게임은 지움
GAMES = OrderedDict()    # 게임 ID -> [GameSession, 잠금, 마지막 사용 시각], 오래 안 쓴 순서
GAMES_LOCK = threading.Lock()
GID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


class GameError(Exception):
    pass


def _gid():
    gid = request.headers.get("X-Game-Id", "")
    if not GID_RE.match(gid):
        raise GameError("게임 ID가 없습니다. 페이지를 새로 고쳐 주세요.")
    return gid


def _evict(now):
    while GAMES and (len(GAMES) > MAX_GAMES or now - next(iter(GAMES.values()))[2] > IDLE_SEC):
        GAMES.popitem(last=False)


def _entry(gid):
    """게임 ID의 [게임, 잠금, 시각]. 없으면 GameError. 쓸 때마다 '최근 사용'으로 옮긴다."""
    with GAMES_LOCK:
        now = time.time()
        _evict(now)
        e = GAMES.get(gid)
        if e is None:
            raise GameError("게임이 없거나 오래되어 정리됐습니다. 새 게임을 시작해 주세요.")
        e[2] = now
        GAMES.move_to_end(gid)
        return e


@app.errorhandler(GameError)
def _game_error(e):
    return jsonify(error=str(e)), 400


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/fonts/<path:name>")
def fonts(name):
    return send_from_directory(os.path.join(WEB, "fonts"), name)


@app.get("/api/options")
def options():
    return jsonify(web_api.options())


@app.post("/api/new")
def new():
    gid = _gid()
    try:
        game = web_api.new_game(request.get_json(force=True) or {})
    except (ValueError, KeyError, FileNotFoundError) as e:
        return jsonify(error=str(e)), 400
    e = [game, threading.Lock(), time.time()]
    with GAMES_LOCK:
        GAMES[gid] = e
        GAMES.move_to_end(gid)
        _evict(e[2])
    with e[1]:
        return jsonify(game.state())


@app.post("/api/move")
def move():
    game, lock, _ = _entry(_gid())
    with lock:      # 같은 게임에 요청이 겹쳐 들어와도 한 수씩 처리
        try:
            game.human_move(request.get_json(force=True).get("word", "").strip())
        except ValueError as e:
            return jsonify(error=str(e)), 400
        return jsonify(game.state())


@app.get("/api/hints")
def hints():
    try:
        game, lock, _ = _entry(_gid())
    except GameError:
        return jsonify(words=[], total=0)
    with lock:
        return jsonify(web_api.hints(game, request.args.get("q", "")))


def preload():
    """첫 게임이 느리지 않도록 모델을 미리 불러온다."""
    for p in PRESETS.values():
        _load_model(p["run"], p.get("model_seed", 0))


if os.environ.get("WC_PRELOAD"):     # gunicorn으로 띄울 때(배포)
    preload()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="준비되면 브라우저를 연다(run.bat·run.sh)")
    args = ap.parse_args()
    import logging

    from flask import cli
    # 내 PC에서 여는 서버라 Flask·Werkzeug의 시작 안내("development server" 경고)와 요청 기록은 숨긴다. 오류는 그대로 보인다.
    cli.show_server_banner = lambda *a, **k: None
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    url = f"http://127.0.0.1:{args.port}"
    print("\nWordChain 웹 대전을 시작합니다. 모델을 불러오는 중입니다(약 10초)...", flush=True)
    preload()
    print(f"\n준비됐습니다: {url}\n\n"
          + ("  - 브라우저가 자동으로 열립니다. 열리지 않으면 위 주소를 직접 여세요.\n" if args.open else "")
          + "  - 끝내려면 이 창을 닫거나 Ctrl+C를 누르세요.\n", flush=True)
    if args.open:   # 모델을 다 불러온 뒤 열어야 빈 화면이 안 뜬다
        import webbrowser
        threading.Timer(1, webbrowser.open, [f"http://127.0.0.1:{args.port}"]).start()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
