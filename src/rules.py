"""한글 글자 처리와 두음법칙 (한글 맞춤법 제5장 제10~12항)."""

_BASE = 0xAC00
_CHO_N, _CHO_R, _CHO_IEUNG = 2, 5, 11  # ㄴ, ㄹ, ㅇ
# 중성 번호: ㅕ=6 ㅛ=12 ㅠ=17 ㅣ=20 / ㅑ=2 ㅖ=7
_N_TO_IEUNG = {6, 12, 17, 20}            # 녀 뇨 뉴 니 -> 여 요 유 이
_R_TO_IEUNG = {2, 6, 7, 12, 17, 20}      # 랴 려 례 료 류 리 -> 야 여 예 요 유 이


def is_hangul(ch):
    return 0xAC00 <= ord(ch) <= 0xD7A3


def initial_sound_rule(ch):
    """두음법칙이 적용된 글자를 돌려준다. 해당 없으면 입력 글자 그대로."""
    if not is_hangul(ch):
        return ch
    code = ord(ch) - _BASE
    cho, jung, jong = code // 588, (code % 588) // 28, code % 28
    if cho == _CHO_N and jung in _N_TO_IEUNG:
        cho = _CHO_IEUNG
    elif cho == _CHO_R:
        cho = _CHO_IEUNG if jung in _R_TO_IEUNG else _CHO_N
    else:
        return ch
    return chr(_BASE + cho * 588 + jung * 28 + jong)
