from __future__ import annotations

from training.teacher.yaneuraou import (
    YaneuraOuEvaluator,
)


class GuidedSearchEvaluator:
    """
    局面評価値とbestmoveを同時に取得する
    MCTS用評価器。
    """

    def __init__(self, **kwargs):

        self.engine = YaneuraOuEvaluator(
            **kwargs
        )

        self.bestmoves: dict[str, str] = {}

        self.calls = 0

    def __call__(self, board) -> float:

        sfen = board.sfen()

        result = self.engine.evaluate_sfen(
            sfen
        )

        self.calls += 1

        bestmove = result.get("bestmove")

        if bestmove is not None:
            self.bestmoves[sfen] = bestmove

        return float(
            result["score_cp_black"]
        )

    def bestmove(self, board) -> str | None:

        return self.bestmoves.get(
            board.sfen()
        )

    def close(self):

        self.engine.close()

    def __enter__(self):

        self.engine.start()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()
