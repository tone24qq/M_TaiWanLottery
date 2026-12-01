import itertools

import numpy as np

from taiwan_lottery.ml.layout.research.numeric_relations import (
    feature_matrix, feature_names, forced_assignment, research_scores,
)


def test_whole_board_reversal_includes_remote_public_anchor():
    board = [0]*40
    board[0] = 21
    feature = feature_names(8,5).index(("reversal","reverse","mirror_lr"))
    whole = feature_matrix(board,8,5,[12])
    local = feature_matrix(board,8,5,[12],local=True)
    assert whole[0,3,feature] == 1  # R1C5 mirrors R1C1.
    assert local[0,3,feature] == 0


def test_counterfactuals_match_brute_force_and_consider_other_numbers():
    a = np.array([[6,4,0],[10,0,0],[0,1,5]])
    objective,j = forced_assignment(a,0)
    expected = [max(sum(a[i,k] for i,k in enumerate(p))
                    for p in itertools.permutations(range(3)) if p[0]==c)
                for c in range(3)]
    np.testing.assert_allclose(objective,expected)
    assert j == 1


def test_no_relation_weights_leave_research_scores_uniform():
    board = [1,None,3,None,5,None]
    result = research_scores(board,2,3,2,np.zeros(len(feature_names(2,3))))
    assert result["missing"].tolist() == [2,4,6]
    assert result["unknown"].tolist() == [1,3,5]
    np.testing.assert_allclose(result["numeric_relation_research_score"],1/3)
    np.testing.assert_allclose(result["global"],1/3)
