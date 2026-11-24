import numpy as np

from baselines import GreedyMin, RandomPolicy
from head2head import h2h_matrix

TOY = ["가방", "방학", "학교", "교사", "사과", "과일", "일기", "기차", "차표", "표범",
       "범인", "인사", "사자", "자동", "동기", "기억", "억지", "지도", "도서", "서리"]


def test_matrix_is_complementary_and_greedy_beats_random():
    names, cell = h2h_matrix({"greedy": [GreedyMin(0)], "random": [RandomPolicy(1)]}, TOY, games=80)
    assert np.isclose(cell[("greedy", "random")][0] + cell[("random", "greedy")][0], 1.0)
    assert cell[("greedy", "random")][0] > 0.5
