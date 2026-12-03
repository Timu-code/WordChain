"""터미널에서 AI와 끝말잇기를 둔다.

    python src/play_cli.py                          # 일상어 목록, 상대 AI, 내가 먼저
    python src/play_cli.py --words v35 --second     # 35단어 연구용(이기는 수 판정), AI가 먼저
    python src/play_cli.py --opponent greedy --seed 7

입력: 단어, ?(이을 수 있는 단어 보기), ?글자(그 글자로 시작하는 단어만), q(그만두기)
"""
import argparse
import html
import os
import shutil
import sys
import time
import unicodedata

from game_session import OPPONENTS, PRESETS, GameSession

HINT_LIMIT = 30
MEANING_LINES = 2           # 뜻풀이는 이 줄 수까지만 보여 준다(AI가 낸 단어와 시작 단어만)
INDENT = 6                  # 단어가 시작하는 칸('  나  ' 다음)
WORD_COLS = 12              # 단어 칸 폭(그 오른쪽에 선택지 수를 맞춰 보여 준다)
COLOR = False               # main()에서 터미널일 때만 켠다
OPP = "AI"                  # play()가 상대에 맞춰 바꾼다: AI 상대면 "AI", 그 밖에는 "상대"
SHOW_COUNT = False          # --stats: 수마다 상대에게 남은 선택지 수를 보여 준다
WIDTH = 54                  # 화면 폭(구분선·줄바꿈). main()에서 터미널 폭에 맞춘다

CODES = dict(me="95", ai="96", good="92", bad="91", warn="93", bold="1", rule="90", label="94")


def paint(kind, text):
    return f"\x1b[{CODES[kind]}m{text}\x1b[0m" if COLOR else text


def _width(text):
    """터미널에서 차지하는 칸 수(한글은 2칸)."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _center(text, visible=None):
    """화면 폭 가운데에 놓는다. 색 코드가 섞인 글은 보이는 칸 수(visible)를 알려 준다."""
    w = visible if visible is not None else _width(text)
    return " " * max((WIDTH - w) // 2, 0) + text


def _pad(text, width):
    return text + " " * max(width - _width(text), 1)


def _with(word):
    """'AI와', '탐욕형과'처럼 받침에 맞는 조사를 붙인다."""
    c = word[-1]
    batchim = "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 != 0
    return word + ("과" if batchim else "와")


def _wrap_tokens(tokens, sep, width):
    """토큰을 칸 수 기준으로 width 안에서 줄바꿈한다."""
    lines, cur = [], ""
    for t in tokens:
        while _width(t) > width:                    # 띄어쓰기 없이 긴 토큰은 글자 단위로 자른다
            k = 1
            while _width(t[:k + 1]) <= width:
                k += 1
            lines, cur = lines + ([cur] if cur else []), ""
            lines.append(t[:k])
            t = t[k:]
        if not cur:
            cur = t
        elif _width(cur + sep + t) <= width:
            cur += sep + t
        else:
            lines.append(cur)
            cur = t
    return lines + ([cur] if cur else [])


def _bar(char="═"):
    return paint("rule", char * WIDTH)


def _rule(label):
    left = f"─── {label} "
    return paint("rule", left + "─" * max(WIDTH - _width(left), 0))


def _meaning(m):
    """뜻풀이 줄(단어 아래, 단어 위치에 맞춰 들여쓴다)."""
    mean = html.unescape(m.get("meaning") or "")
    if not mean:
        return []
    width = WIDTH - INDENT - 4
    lines = _wrap_tokens(mean.split(" "), " ", width)
    if len(lines) > MEANING_LINES:
        lines = lines[:MEANING_LINES]
        lines[-1] = _wrap_tokens([lines[-1]], " ", width - 3)[0] + "..."
    return [" " * INDENT + (paint("label", "뜻") + "  " if i == 0 else "    ") + ln for i, ln in enumerate(lines)]


def _animate(m, delay):
    """AI 차례 연출: '생각 중...'을 보여 준 뒤 단어를 한 글자씩 쓴다(터미널에서만)."""
    if not (delay and COLOR):
        return False
    who = _tag("ai")
    for i in range(3):
        sys.stdout.write("\r\x1b[2K" + who + "생각 중" + "." * (i + 1))
        sys.stdout.flush()
        time.sleep(delay / 3)
    sys.stdout.write("\r\x1b[2K" + who)
    for ch in m["word"]:
        sys.stdout.write(paint("bold", ch))
        sys.stdout.flush()
        time.sleep(0.24)
    sys.stdout.write("\r\x1b[2K" + _move(m) + "\n")
    return True


def _tag(side):
    """줄 맨 앞의 '나'/상대 표시(단어 칸 INDENT에 맞춘다)."""
    return paint("me", "  나  ") if side == "me" else paint("ai", "  AI  " if OPP == "AI" else " 상대 ")


def _move(m):
    """한 수를 한 줄로: 누가, 단어, 그 수를 둔 뒤 상대에게 남은 선택지, 한방·최적 판정."""
    who = _tag("me") if m["by"] == "human" else _tag("ai")
    s = who + paint("bold", _pad(m["word"], WORD_COLS))
    if "opp_after" in m:
        tags = []
        if SHOW_COUNT:
            tags.append(f"상대 선택지 {m['opp_after']}개")
        if m["kill"]:
            tags.append(paint("warn", "한방 단어!"))
        if m["by"] == "human" and m["win"] is not None:
            tags.append(paint("good", "이기는 수") if m["win"] else paint("bad", "지는 수"))
        s += "   ".join(tags)
    return s.rstrip()


def _short(msg):
    """오류 문구의 첫 문장만 보여 준다."""
    return msg.split(". ")[0].rstrip(".") + "."


def play(g, input_fn=input, print_fn=print, delay=0.0):
    """한 판을 둔다. 끝까지 두면 승자('human'/'ai'), 그만두면 None을 돌려 준다."""
    global OPP
    OPP = "AI" if g.opponent_kind == "ai" else "상대"
    st = g.state()
    print_fn("\n" + _bar())
    print_fn(_center(paint("bold", "끝 말 잇 기"), 11))
    print_fn(_center(f"{_with(OPPONENTS[g.opponent_kind])} 대결  |  단어 {st['n_words']:,}개  |  시드 {st['seed']}"))
    print_fn(_bar())
    plain = "?  이을 수 있는 단어 보기     q  그만두기"
    print_fn(_center(plain.replace("?", paint("label", "?")).replace("q", paint("label", "q")), _width(plain)) + "\n")
    first = st["log"][0]
    print_fn("  시작  " + paint("bold", first["word"]))
    for ln in _meaning(first):
        print_fn(ln)
    for m in st["log"][1:]:
        print_fn("\n" + _move(m))
        for ln in _meaning(m):
            print_fn(ln)
    turn = 0
    new_turn = True
    while not g.state()["over"]:
        req = g.state()["required"]
        if new_turn:
            turn += 1
            print_fn("\n" + _rule(f"{turn}턴"))
            print_fn("  이을 글자  " + paint("warn", " / ".join(req)) + "\n")
            new_turn = False
        try:
            line = input_fn(paint("me", "  나  ") + "> ").strip()
        except EOFError:
            return None
        if line in ("q", "quit", "exit", "ㅂ"):
            return None
        if not line:
            continue
        if line.startswith("?"):
            words, total = g.hints(line[1:].strip(), HINT_LIMIT)
            print_fn(" " * INDENT + f"이을 수 있는 단어 {total}개")
            for ln in _wrap_tokens(words + (["..."] if total > len(words) else []), ", ", WIDTH - INDENT):
                print_fn(" " * INDENT + ln)
            continue
        n = len(g.state()["log"])
        try:
            g.human_move(line)
        except ValueError as e:
            print_fn(paint("bad", " " * INDENT + f"! {_short(str(e))}"))
            continue
        if COLOR:                                   # 입력한 줄을 지우고 선택지 수가 붙은 줄로 다시 그린다
            sys.stdout.write("\x1b[1A\x1b[2K")
        new = g.state()["log"][n:]
        for m in new:
            if m["by"] == "human" or not _animate(m, delay):
                print_fn(_move(m))
            for ln in _meaning(m):
                print_fn(ln)
        new_turn = True
    log = g.state()["log"]
    winner = g.state()["winner"]
    last = log[-1]["word"]
    if winner == "human":
        head, kind, who = "승 리 !", "good", OPP + "가"
    else:
        head, kind, who = "패 배 !", "bad", "내가"
    print_fn("\n" + _bar())
    print_fn(_center(paint(kind, paint("bold", head)), _width(head)))
    print_fn(_center(f"{who} 이을 단어가 없습니다.") + "\n")
    print_fn(_center(f"마지막 단어  {last}  |  총 {len(log) - 1}수"))
    print_fn(_center(f"다시 두기  --seed {g.state()['seed']}"))
    print_fn(_bar())
    return winner


def main(argv=None):
    global COLOR, WIDTH, SHOW_COUNT
    ap = argparse.ArgumentParser(description="터미널에서 AI와 끝말잇기")
    ap.add_argument("--words", choices=list(PRESETS), default="daily",
                    help="단어 목록: " + ", ".join(f"{k}={v['label']}" for k, v in PRESETS.items()))
    ap.add_argument("--opponent", choices=list(OPPONENTS), default="ai",
                    help="상대: " + ", ".join(f"{k}={v}" for k, v in OPPONENTS.items()))
    ap.add_argument("--second", action="store_true", help="AI가 먼저 둔다")
    ap.add_argument("--start", default=None, help="시작 단어(비우면 자동)")
    ap.add_argument("--seed", type=int, default=None, help="같은 판을 다시 두려면 지정")
    ap.add_argument("--no-color", action="store_true", help="색을 쓰지 않는다")
    ap.add_argument("--delay", type=float, default=2.0, help="AI가 '생각 중'을 보여 주는 시간(초). 0이면 바로 둔다")
    ap.add_argument("--stats", action="store_true", help="수마다 상대에게 남은 선택지 수를 보여 준다")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    SHOW_COUNT = a.stats
    COLOR = sys.stdout.isatty() and not a.no_color and "NO_COLOR" not in os.environ
    if COLOR and os.name == "nt":
        os.system("")           # Windows 터미널에서 색 코드를 켠다
    WIDTH = max(44, min(shutil.get_terminal_size().columns - 2, 60))
    try:
        g = GameSession(a.words, a.opponent, not a.second, a.start, a.seed)
    except ValueError as e:
        sys.exit(str(e))
    play(g, delay=a.delay)


if __name__ == "__main__":
    main()
