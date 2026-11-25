"""웹 서버(사람 대 AI 끝말잇기). 사용: python src/web_app.py [--port 5000]  → 브라우저에서 http://127.0.0.1:5000

한 번에 한 판만 서버에 둔다(동시 접속은 고려하지 않는다).
"""
import argparse
import os

from flask import Flask, jsonify, request, send_from_directory

from game_session import OPPONENTS, PRESETS, GameSession, _load_model, meaning
from env import ROOT

app = Flask(__name__)
WEB = os.path.join(ROOT, "web")
game = None


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/fonts/<path:name>")
def fonts(name):
    return send_from_directory(os.path.join(WEB, "fonts"), name)


@app.get("/api/options")
def options():
    return jsonify(presets={k: v["label"] for k, v in PRESETS.items()}, opponents=OPPONENTS)


def _reply():
    return jsonify(game.state())


@app.post("/api/new")
def new():
    global game
    d = request.get_json(force=True)
    try:
        raw = str(d.get("seed", "")).strip()
        if raw and not (raw.isascii() and raw.isdigit() and len(raw) <= 9):
            raise ValueError("시드는 0 이상 9자리 이하의 숫자로 입력해 주세요. 예: 4")
        seed = int(raw) if raw else None
        game = GameSession(d.get("preset", "v2"), d.get("opponent", "ai"), bool(d.get("human_first", True)),
                        (d.get("start_word") or "").strip() or None, seed)
    except (ValueError, KeyError, FileNotFoundError) as e:
        return jsonify(error=str(e)), 400
    return _reply()


@app.post("/api/move")
def move():
    if game is None:
        return jsonify(error="먼저 새 게임을 시작하세요."), 400
    try:
        game.human_move(request.get_json(force=True).get("word", "").strip())
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return _reply()


@app.get("/api/hints")
def hints():
    if game is None:
        return jsonify(words=[], total=0)
    words, total = game.hints(request.args.get("q", ""))
    return jsonify(words=words, total=total, meanings={w: meaning(w) for w in words})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    print("모델을 불러오는 중입니다(약 10초).", flush=True)
    for p in PRESETS.values():     # 첫 게임이 느리지 않도록 미리 불러온다
        _load_model(p["run"], p.get("model_seed", 0))
    print(f"준비됐습니다. http://127.0.0.1:{args.port}", flush=True)
    app.run(host="127.0.0.1", port=args.port, debug=False)
