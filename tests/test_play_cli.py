from game_session import GameSession
from play_cli import main, play


def test_play_to_the_end_with_hints_and_errors():
    g = GameSession("v35", "greedy", human_first=True, seed=3)
    inputs = iter(["?", "없는단어"])
    out = []

    def inp(_):
        try:
            return next(inputs)
        except StopIteration:
            return g.hints()[0][0]         # 이후에는 이을 수 있는 첫 단어를 낸다

    winner = play(g, inp, out.append)
    text = "\n".join(out)
    assert winner in ("human", "ai")
    assert "이을 수 있는 단어" in text and "없는 단어입니다" in text
    assert "이기는 수" in text or "지는 수" in text      # 35단어는 최적 판정이 나온다


def test_quit_and_eof():
    g = GameSession("v35", "random", human_first=True, seed=1)
    assert play(g, lambda _: "q", lambda s: None) is None

    def eof(_):
        raise EOFError
    assert play(GameSession("v35", "random", seed=1), eof, lambda s: None) is None


def test_cli_rejects_unknown_start_word():
    import pytest
    with pytest.raises(SystemExit):
        main(["--words", "v35", "--opponent", "random", "--start", "없는단어"])


def test_ai_turn_animation_only_on_terminal(monkeypatch, capsys):
    import play_cli
    m = dict(word="산악", by="ai", kill=False, win=None, opp_after=3)
    monkeypatch.setattr(play_cli.time, "sleep", lambda s: None)
    assert play_cli._animate(m, 1.0) is False                 # 색이 꺼진 출력(파일, 테스트)에서는 연출하지 않는다
    monkeypatch.setattr(play_cli, "COLOR", True)
    assert play_cli._animate(m, 0) is False                   # --delay 0이면 바로 둔다
    assert play_cli._animate(m, 1.0) is True
    out = capsys.readouterr().out
    assert "생각 중" in out and "산악" in out
