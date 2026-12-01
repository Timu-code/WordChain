import pytest

from game_session import GameSession


def client(gid="test-game-0001"):
    """게임 ID 헤더(X-Game-Id)를 붙여 보내는 테스트 클라이언트."""
    import web_app
    c = web_app.app.test_client()
    c.environ_base["HTTP_X_GAME_ID"] = gid
    return c


@pytest.mark.parametrize("opp", ["greedy", "random"])
def test_full_game_baseline(opp):
    g = GameSession("v35", opp, human_first=True, seed=3)
    for _ in range(200):
        if g.state()["over"]:
            break
        g.human_move(g.hints()[0][0])
    s = g.state()
    assert s["over"] and s["winner"] in ("human", "ai")
    assert all("opp_after" in m for m in s["log"][1:])
    assert s["verdict"] and s["log"][1]["win"] in (True, False)


def test_invalid_moves_and_ai_first():
    g = GameSession("v35", "greedy", human_first=False, seed=1)
    assert g.state()["log"][1]["by"] == "ai"
    with pytest.raises(ValueError):
        g.human_move("없는단어")
    used = g.state()["log"][0]["word"]
    with pytest.raises(ValueError):
        g.human_move(used)


def test_seed_reported_and_validated():
    c = client()
    a = c.post("/api/new", json=dict(preset="v35", opponent="random", seed="12")).get_json()
    b = c.post("/api/new", json=dict(preset="v35", opponent="random", seed="12")).get_json()
    assert a["seed"] == 12 and a["log"][0] == b["log"][0]
    assert isinstance(c.post("/api/new", json=dict(preset="v35", opponent="random")).get_json()["seed"], int)
    for bad in ("abc", "-3", "1.5", "1234567890"):
        r = c.post("/api/new", json=dict(preset="v35", seed=bad))
        assert r.status_code == 400 and "시드" in r.get_json()["error"]


def test_model_opponent_and_endpoints():
    c = client()
    r = c.post("/api/new", json=dict(preset="v35", opponent="ai", human_first=True, seed="2"))
    assert r.status_code == 200
    w = c.get("/api/hints").get_json()["words"][0]
    r = c.post("/api/move", json=dict(word=w))
    assert r.status_code == 200 and r.get_json()["log"][-1]["by"] in ("ai", "human")
    assert c.post("/api/move", json=dict(word="zzz")).status_code == 400


def test_error_messages_for_unconnectable_and_used_words():
    g = GameSession("v35", "greedy", human_first=True, seed=1)
    legal = set(g.hints(limit=10**6)[0])
    unconnectable = next(w for w in g.words if w not in legal and w != g.log[0]["word"])
    with pytest.raises(ValueError, match="이을 수 없는"):
        g.human_move(unconnectable)
    with pytest.raises(ValueError, match="이미 사용"):
        g.human_move(g.log[0]["word"])


def test_meanings_in_log_and_hints():
    c = client()
    s = c.post("/api/new", json=dict(preset="v35", opponent="greedy", seed="3")).get_json()
    assert all(m["meaning"] for m in s["log"])          # 시작 단어와 AI의 수에 뜻풀이가 붙는다
    h = c.get("/api/hints").get_json()
    assert h["words"] and all(h["meanings"][w] for w in h["words"])


def test_unknown_word_message_mentions_word_list():
    g = GameSession("v35", "greedy", human_first=True, seed=1)
    with pytest.raises(ValueError, match="단어 목록"):
        g.human_move("없는단어")
    with pytest.raises(ValueError, match="단어 목록"):
        GameSession("v35", "greedy", start_word="없는단어")


def test_daily_preset_with_model():
    g = GameSession("daily", "ai", human_first=False, seed=2)
    assert len(g.words) == 6981 and g.state()["log"][1]["by"] == "ai" and g.state()["log"][1]["meaning"]
    w = g.hints(limit=1)[0][0]
    g.human_move(w)
    assert g.state()["log"][-1]["by"] in ("ai", "human")


@pytest.mark.parametrize("preset", ["daily", "v2", "v69", "v35"])
def test_auto_start_never_ends_in_one_move(preset):
    for seed in range(40):
        for first in (True, False):
            g = GameSession(preset, "greedy", human_first=first, seed=seed)
            c = g.core
            if first:                      # 사람이 먼저: 사람의 첫 수에 한방 단어가 없고 선택지가 충분하다
                cand = c.candidates()
                assert len(cand) >= 3 and not (c.opp_options_after(cand) == 0).any()
            else:                          # AI가 먼저: AI가 첫 수에 바로 이기지 못했다
                assert not g.state()["over"] or len(g.state()["log"]) > 2


def test_font_served():
    r = client().get("/fonts/PretendardVariable.woff2")
    assert r.status_code == 200 and r.data[:4] == b"wOF2"


def test_games_are_separate_per_id():
    a, b = client("player-aaaa"), client("player-bbbb")
    sa = a.post("/api/new", json=dict(preset="v35", opponent="greedy", seed="3")).get_json()
    sb = b.post("/api/new", json=dict(preset="v69", opponent="greedy", seed="5")).get_json()
    assert sa["n_words"] == 35 and sb["n_words"] == 69
    w = a.get("/api/hints").get_json()["words"][0]
    assert a.post("/api/move", json=dict(word=w)).status_code == 200
    assert len(b.get("/api/hints").get_json()["words"]) > 0
    assert b.post("/api/new", json=dict(preset="v69", opponent="greedy", seed="5")).get_json()["log"] == sb["log"]
    assert a.get("/api/hints").get_json()["total"] >= 0          # a의 게임은 b가 새 게임을 시작해도 그대로


def test_missing_or_bad_game_id():
    import web_app
    c = web_app.app.test_client()
    r = c.post("/api/new", json=dict(preset="v35", opponent="random"))
    assert r.status_code == 400 and "게임 ID" in r.get_json()["error"]
    assert client("bad id!").post("/api/move", json=dict(word="x")).status_code == 400
    r = client("never-started-01").post("/api/move", json=dict(word="x"))
    assert r.status_code == 400 and "새 게임" in r.get_json()["error"]


def test_old_games_are_evicted(monkeypatch):
    import web_app
    monkeypatch.setattr(web_app, "MAX_GAMES", 2)
    web_app.GAMES.clear()
    for i in range(3):
        client(f"evict-test-{i}").post("/api/new", json=dict(preset="v35", opponent="random", seed="1"))
    assert list(web_app.GAMES) == ["evict-test-1", "evict-test-2"]
    assert client("evict-test-0").post("/api/move", json=dict(word="x")).status_code == 400
