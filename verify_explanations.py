"""Audit the Stockfish → legal replay boundary on fixtures and optional PGNs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn

import chess_teacher as ct

CRAFTED = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r2k2nr/ppp2pQp/2npb3/2bNp3/2BqP3/8/PPPP2PP/R1BKNR2 w - - 6 11",
    "rn1qkb1r/ppp2ppp/3pp3/4n3/2B1P1b1/2NP1N2/PPPB1PPP/R2QK2R w KQkq - 0 7",
    "1k5r/1p3pp1/p3p2p/Pn2N3/q7/6QP/5PP1/3R2K1 w - - 0 1",
    "8/4N1pk/8/R7/8/8/8/6K1 w - - 0 1",
    "rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    "k7/4P3/8/8/8/8/8/4K3 w - - 0 1",
]


def positions_from_pgn(paths: list[Path], cap: int):
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8-sig") as fh:
            while (game := chess.pgn.read_game(fh)) is not None:
                if game.errors:
                    raise ValueError(f"Invalid game in {path}: {game.errors[0]}")
                board = game.board()
                for ply, move in enumerate(game.mainline_moves(), 1):
                    board.push(move)
                    fen = board.fen()
                    if ply % 7 == 0 and fen not in seen and not board.is_game_over():
                        yield fen
                        seen.add(fen)
                        if len(seen) == cap:
                            return


def check_line(board: chess.Board, line: ct.LineResult) -> int:
    """Cross-check all returned plies against python-chess without using the narrator."""
    b = board.copy()
    assert 1 <= line.branch_ply <= len(line.moves) == len(line.tags), line
    for i, (san, entry) in enumerate(zip(line.moves, line.tags), 1):
        assert entry["ply"] == i and entry["move"] == san and not b.is_game_over(), (i, entry)
        mv = b.parse_san(san)
        assert b.san(mv) == san and mv in b.legal_moves, (san, b.fen())
        captured = None
        if b.is_capture(mv):
            sq = mv.to_square if not b.is_en_passant(mv) else chess.square(chess.square_file(mv.to_square),
                                                                           chess.square_rank(mv.from_square))
            piece = b.piece_at(sq)
            color, name = chess.COLOR_NAMES[piece.color].title(), chess.piece_name(piece.piece_type)
            captured = f"captures the {color} {name} on {chess.square_name(sq)}"
        capture_notes = [fact for fact in entry["tags"] if fact.startswith("captures")]
        assert len(capture_notes) == bool(captured), entry
        assert not captured or capture_notes[0].startswith(captured), (captured, entry)
        assert ct.ply_label(board, i, san) == f"{b.fullmove_number}{'.' if b.turn else '...'}{san}"
        b.push(mv)
        assert any("checkmate" in fact for fact in entry["tags"]) == b.is_checkmate(), entry
        assert any("double check" in fact for fact in entry["tags"]) == (len(b.checkers()) > 1 and not b.is_checkmate()), entry
        assert any("only one legal reply" in fact for fact in entry["tags"]) == (not b.is_game_over() and b.legal_moves.count() == 1), entry
    return len(line.moves)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fen")
    ap.add_argument("--pgn", type=Path, action="append", default=[])
    ap.add_argument("--fens", type=Path, help="JSON list of FENs or objects with a fen field")
    ap.add_argument("--max", type=int, default=100)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--multipv", type=int, default=3)
    args = ap.parse_args()
    path = ct.find_engine_path()
    if not path:
        ap.error("Stockfish not found (set STOCKFISH_PATH)")
    if args.max <= 0:
        ap.error("--max must be positive")
    corpus = list(positions_from_pgn(args.pgn, args.max)) if args.pgn else []
    if args.pgn and not corpus:
        ap.error("No playable positions sampled from the supplied PGNs")
    if args.fens:
        rows = json.loads(args.fens.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            ap.error("Expected a nonempty list in --fens")
        corpus.extend(row if isinstance(row, str) else row["fen"] for row in rows[:args.max])
    fixtures = [args.fen] if args.fen else CRAFTED
    count = plies = branches = 0
    with chess.engine.SimpleEngine.popen_uci(str(path), timeout=10) as engine:
        for fen in [*fixtures, *corpus]:
            board = ct.build_board(fen, None)
            lines = ct.engine_top_lines(board, engine, args.depth, args.multipv, 8)
            assert bool(lines) != board.is_game_over(), fen
            if lines:
                pv = lines[0].moves
                branch = ct.hypothetical_line(board, engine, pv[:1], pv[1], args.depth, 8) if len(pv) > 1 else None
                if branch:
                    assert branch.moves[:2] == pv[:2] and branch.branch_ply == 2, branch
                    plies += check_line(board, branch)
                    branches += 1
            plies += sum(check_line(board, line) for line in lines)
            count += len(lines)
    print(f"Verified {len(fixtures) + len(corpus)} positions, {count} engine lines, {branches} branches, {plies} plies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
