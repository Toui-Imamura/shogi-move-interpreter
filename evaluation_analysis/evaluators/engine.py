from __future__ import annotations

from pathlib import Path

import cshogi

from .usi_process import USIProcess
from .kppt import parse_kppt
from .kkpee9 import parse_kkpee9
from .evaluation_terms import PositionEvaluation


class EvaluationEngine:
    def __init__(
        self,
        evaluator: str,
        executable: str | Path,
        *,
        eval_dir: str | Path | None = None,
        cwd: str | Path | None = None,
        timeout: float = 120.0,
    ):
        if evaluator not in ("KPPT", "KKPEE9"):
            raise ValueError(
                f"Unknown evaluator: {evaluator}"
            )

        self.evaluator = evaluator

        options = {
            "Threads": 1,
            "USI_Hash": 64,
            "USI_OwnBook": "false",
            "BookFile": "no_book",
        }

        if evaluator == "KPPT":
            if eval_dir is None:
                raise ValueError(
                    "KPPT requires eval_dir"
                )

            options["EvalDir"] = str(
                Path(eval_dir).resolve()
            )

        self.usi = USIProcess(
            executable,
            cwd=cwd,
            options=options,
            timeout=timeout,
        )

    def start(self):
        self.usi.start()
        return self

    def evaluate(
        self,
        sfen: str,
        moves: tuple[str, ...] = (),
    ) -> PositionEvaluation:

        board = cshogi.Board()
        board.set_sfen(sfen)

        root_sfen = board.sfen()

        for move_usi in moves:
            move = board.move_from_usi(move_usi)

            if not board.is_legal(move):
                raise ValueError(
                    f"Illegal move: {move_usi}"
                )

            board.push(move)

        command = f"position sfen {root_sfen}"

        if moves:
            command += " moves " + " ".join(moves)

        lines = self.usi.evaluate_terms(
            command,
            self.evaluator,
        )

        parser = (
            parse_kppt
            if self.evaluator == "KPPT"
            else parse_kkpee9
        )

        result = parser(lines)

        if result.turn != board.turn:
            raise ValueError(
                "Engine turn mismatch"
            )

        return result

    def close(self):
        self.usi.close()

    def __enter__(self):
        return self.start()

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()
