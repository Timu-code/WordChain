import pytest

from rules import initial_sound_rule


@pytest.mark.parametrize("src,dst", [
    ("녀", "여"), ("뇨", "요"), ("뉴", "유"), ("니", "이"),
    ("랴", "야"), ("려", "여"), ("례", "예"), ("료", "요"), ("류", "유"), ("리", "이"),
    ("라", "나"), ("래", "내"), ("로", "노"), ("뢰", "뇌"), ("루", "누"), ("르", "느"),
])
def test_table(src, dst):
    assert initial_sound_rule(src) == dst


@pytest.mark.parametrize("ch", ["가", "나", "냐", "다", "이", "여", "A", "1", "ㄱ"])
def test_unchanged(ch):
    assert initial_sound_rule(ch) == ch


def test_final_consonant_kept():
    assert initial_sound_rule("락") == "낙"
    assert initial_sound_rule("력") == "역"
