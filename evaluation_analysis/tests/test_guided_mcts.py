import cshogi

from mcts.node import MCTSNode

from evaluation_analysis.search.mcts_search import (
    EvaluationAnalysisMCTS,
)


def make_search(provider=None):

    return EvaluationAnalysisMCTS(
        evaluator=lambda board: 0.0,
        simulations=10,
        max_depth=3,
        exploration_constant=0.3,
        bestmove_provider=provider,
    )


def test_bestmove_is_selected_first():

    board = cshogi.Board()

    search = make_search(
        lambda board: "7g7f"
    )

    root = MCTSNode(board=board)

    search.expand(root)

    selected = search.select_child(root)

    assert cshogi.move_to_usi(
        selected.move
    ) == "7g7f"

    assert search.guided_selections == 1


def test_other_moves_remain_available():

    board = cshogi.Board()

    search = make_search(
        lambda board: "7g7f"
    )

    root = MCTSNode(board=board)

    search.expand(root)

    selected = search.select_child(root)

    selected.update(0.0)

    next_node = search.select_child(root)

    assert next_node.move != selected.move

    assert len(root.children) == len(
        list(board.legal_moves)
    )


def test_invalid_bestmove_falls_back():

    board = cshogi.Board()

    search = make_search(
        lambda board: "resign"
    )

    root = MCTSNode(board=board)

    search.expand(root)

    selected = search.select_child(root)

    assert selected.visits == 0

    assert search.guided_selections == 0


def test_depth_limit():

    search = make_search(
        lambda board: "7g7f"
    )

    root = search.search(
        cshogi.Board()
    )

    assert root.visits == 10

    for variation in search.top_variations(root):

        assert len(variation.moves) <= 3
