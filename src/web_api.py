"""웹 대전 요청 처리. 서버(web_app.py, Flask)와 브라우저(Pyodide, web/pyworker.js)가 같이 쓴다.

브라우저 버전은 서버 없이 이 파일을 브라우저 안의 Python으로 실행한다(StaticHandler).
"""
import json

from game_session import OPPONENTS, PRESETS, GameSession, meaning


def options():
    return dict(presets={k: v["label"] for k, v in PRESETS.items()}, opponents=OPPONENTS)


def new_game(d):
    """요청 값으로 새 게임을 만든다. 잘못된 값이면 ValueError(화면에 보여 줄 문구)."""
    raw = str(d.get("seed", "") or "").strip()
    if raw and not (raw.isascii() and raw.isdigit() and len(raw) <= 9):
        raise ValueError("시드는 0 이상 9자리 이하의 숫자로 입력해 주세요. 예: 4")
    if d.get("preset", "v2") not in PRESETS:
        raise ValueError("알 수 없는 단어 목록입니다.")
    return GameSession(d.get("preset", "v2"), d.get("opponent", "ai"), bool(d.get("human_first", True)),
                       (d.get("start_word") or "").strip() or None, int(raw) if raw else None)


def hints(game, q):
    words, total = game.hints(q)
    return dict(words=words, total=total, meanings={w: meaning(w) for w in words})


def preset_files(preset):
    """브라우저 버전이 이 단어 목록으로 게임하기 전에 받아야 하는 파일(저장소 최상위 기준 경로)."""
    p = PRESETS[preset]
    m = f"models/{p['run']}/seed{p.get('model_seed', 0)}"
    return [f"data/{p['words']}", f"{m}/config.json", f"{m}/policy.npz"]


class StaticHandler:
    """브라우저 한 탭의 게임 하나를 처리한다. 응답은 JSON 문자열 {"status": 200|400, "data": {...}}."""

    def __init__(self):
        self.game = None

    def handle(self, path, body_json="null"):
        body = json.loads(body_json) or {}
        try:
            return json.dumps(dict(status=200, data=self._route(path, body)), ensure_ascii=False)
        except (ValueError, KeyError, FileNotFoundError) as e:
            msg = str(e) if isinstance(e, ValueError) else "요청을 처리하지 못했습니다. 새 게임을 다시 시작해 주세요."
            return json.dumps(dict(status=400, data=dict(error=msg)), ensure_ascii=False)

    def _route(self, path, body):
        route, _, query = path.partition("?")
        if route == "/api/options":
            return options()
        if route == "/api/new":
            self.game = new_game(body)
            return self.game.state()
        if route == "/api/hints":
            if self.game is None:
                return dict(words=[], total=0)
            from urllib.parse import parse_qs
            return hints(self.game, parse_qs(query).get("q", [""])[0])
        if route == "/api/move":
            if self.game is None:
                raise ValueError("먼저 새 게임을 시작하세요.")
            self.game.human_move(str(body.get("word", "")).strip())
            return self.game.state()
        raise ValueError(f"알 수 없는 요청입니다: {route}")
