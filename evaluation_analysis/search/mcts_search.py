from __future__ import annotations

import math

import cshogi

from mcts.search import (
    SimpleMCTS,
    MCTSVariation,
)


class EvaluationAnalysisMCTS(SimpleMCTS):

    def __init__(
        self,
        *args,
        bestmove_provider=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.bestmove_provider = bestmove_provider
        self.guided_selections = 0

    def make_child(self, node, move):
        from mcts.node import MCTSNode

        board = node.board.copy()
        board.push(move)

        return MCTSNode(
            board=board,
            parent=node,
            move=move,
            prior_value=0.0,
        )

    def evaluate(self, board):
        # 合法手が存在しない場合は終局として扱う。
        if not list(board.legal_moves):
            return (
                -1.0
                if board.turn == cshogi.BLACK
                else 1.0
            )

        return super().evaluate(board)

    def select_child(self, node):

        # 評価器が返した有力手を最初に訪問する。
        if self.bestmove_provider is not None:

            preferred = self.bestmove_provider(
                node.board
            )

            if preferred is not None:

                for move, child in node.children.items():

                    if (
                        child.visits == 0
                        and cshogi.move_to_usi(move)
                        == preferred
                    ):
                        self.guided_selections += 1
                        return child

        # 残りの未訪問ノードを探索する。
        for child in node.children.values():

            if child.visits == 0:
                return child

        # 全候補の初回訪問後はUCB1を使用する。
        return super().select_child(node)

    def run_simulation(self, root):
        leaf, path = self.select(root)

        depth = len(path) - 1

        if (
            depth < self.max_depth
            and leaf.board.legal_moves
        ):
            self.expand(leaf)

        value = self.evaluate(leaf.board)

        self.backup(path, value)

    def principal_variation(
        self,
        root,
        max_depth=None,
    ):
        if max_depth is None:
            max_depth = self.max_depth

        moves = []
        node = root

        for _ in range(max_depth):

            visited = [
                child
                for child in node.children.values()
                if child.visits > 0
                and child.move is not None
            ]

            if not visited:
                break

            child = max(
                visited,
                key=lambda item: item.visits,
            )

            moves.append(child.move)
            node = child

        return moves

    def top_variations(
        self,
        root,
        num_variations=5,
        max_depth=None,
    ):
        if num_variations <= 0:
            raise ValueError(
                "num_variations must be positive"
            )

        if max_depth is None:
            max_depth = self.max_depth

        if max_depth <= 0:
            return []

        children = sorted(
            (
                child
                for child in root.children.values()
                if child.visits > 0
                and child.move is not None
            ),
            key=lambda child: child.visits,
            reverse=True,
        )

        result = []

        for child in children[:num_variations]:

            moves = [child.move]

            moves.extend(
                self.principal_variation(
                    child,
                    max_depth=max_depth - 1,
                )
            )

            result.append(
                MCTSVariation(
                    moves=moves,
                    visits=int(child.visits),
                    value=float(child.mean_value),
                )
            )

        return result


class NormalizedEvaluator:

    def __init__(
        self,
        evaluator,
        scale: float = 600.0,
    ):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(
                "scale must be positive and finite"
            )

        self.evaluator = evaluator
        self.scale = scale

    def __call__(
        self,
        board: cshogi.Board,
    ) -> float:

        value = float(self.evaluator(board))

        if not math.isfinite(value):
            raise ValueError(
                "Non-finite evaluation"
            )

        return math.tanh(
            value / self.scale
        )
