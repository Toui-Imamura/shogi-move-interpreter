import cshogi

from evaluation_analysis.position.transition import (
    build_transition,
)

from evaluation_analysis.position.board_geometry import (
    analyze_board_geometry,
)

from evaluation_analysis.analysis.geometry_change import (
    analyze_geometry_change,
)


def sq(name):
    return cshogi.SQUARE_NAMES.index(name)


def analyze(move, previous=()):

    board = cshogi.Board()

    for usi in previous:
        board.push_usi(usi)

    transition = build_transition(
        board.sfen(),
        move,
    )

    return analyze_geometry_change(transition)


def test_initial_geometry():

    result = analyze_board_geometry(cshogi.Board())

    assert len(result.pieces) == 40
    assert len(result.black_effects) == 81
    assert len(result.white_effects) == 81


def test_moved_pawn():

    result = analyze("7g7f")

    assert result.moved_piece.before.square == sq("7g")
    assert result.moved_piece.after.square == sq("7f")

    assert result.moved_piece.added_attacks == (sq("7e"),)
    assert result.moved_piece.removed_attacks == (sq("7f"),)


def test_bishop_ray_opening():

    result = analyze("7g7f")

    change = next(
        c for c in result.other_piece_changes
        if c.before.square == sq("8h")
    )

    assert set(change.added_attacks) == {
        sq("6f"),
        sq("5e"),
        sq("4d"),
        sq("3c"),
    }

    assert not change.removed_attacks

    assert len(change.before.movement_targets) == 0
    assert len(change.after.movement_targets) == 5


def test_square_effect_change():

    result = analyze("7g7f")

    changes = {
        c.square: c
        for c in result.square_effect_changes
    }

    assert changes[sq("5e")].black_delta == 1


def test_capture_and_promotion():

    result = analyze(
        "8h2b+",
        ("7g7f", "3c3d"),
    )

    assert result.transition.is_capture
    assert result.transition.is_promotion

    assert result.captured_piece.piece_type == cshogi.BISHOP

    assert result.moved_piece.before.piece_type == cshogi.BISHOP

    assert (
        result.moved_piece.after.piece_type
        == cshogi.PROM_BISHOP
    )


def test_drop():

    result = analyze(
        "B*5e",
        ("7g7f", "3c3d", "8h2b+", "3a2b"),
    )

    assert result.transition.is_drop
    assert result.moved_piece.before is None

    assert result.moved_piece.after.square == sq("5e")

    assert result.moved_piece.after.piece_type == cshogi.BISHOP


def test_white_move():

    result = analyze(
        "3c3d",
        ("7g7f",),
    )

    assert result.transition.mover == cshogi.WHITE

    assert result.moved_piece.added_attacks == (sq("3e"),)
    assert result.moved_piece.removed_attacks == (sq("3d"),)


def test_king_move():

    result = analyze(
        "5a4b",
        ("7g7f", "3c3d", "8h2b+", "3a2b", "B*5e"),
    )

    assert result.before.white_king == sq("5a")
    assert result.after.white_king == sq("4b")

    assert result.moved_piece.after.own_king_distance == 0


def test_effect_counts_consistency():

    result = analyze("7g7f")

    for geometry in (result.before, result.after):

        for color in (cshogi.BLACK, cshogi.WHITE):

            total = sum(
                len(p.attacks)
                for p in geometry.pieces
                if p.color == color
            )

            assert sum(geometry.effects(color)) == total


def test_relative_piece_positions():

    result = analyze("7g7f")

    change = next(
        c for c in result.relative_piece_changes
        if c.square == sq("8h")
    )

    assert change.distance_before == 1
    assert change.distance_after == 2
