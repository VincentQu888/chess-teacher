"""Report square attention and weight the board's geometric attack/defence edges.

Attention is averaged over layers and heads. It ranks relationships to inspect;
it does not prove a tactic, measure causality, or stand in for Stockfish search.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import chess
import numpy as np
import torch

if __package__:
    from .encoding import encode_position, legal_moves_with_indices
    from .model import CLS_TOKEN, NUM_SQUARES, load_net
else:  # also used by the standalone AlphaZero tools
    from encoding import encode_position, legal_moves_with_indices
    from model import CLS_TOKEN, NUM_SQUARES, load_net

ROOT = Path(__file__).resolve().parent
_CPU_INFERENCE = Lock()


def _piece_name(board: chess.Board, square: int) -> str:
    p = board.piece_at(square)
    return f"{'White' if p.color else 'Black'} {chess.piece_name(p.piece_type)}" if p else "empty"


def _coordinate(square: int, mirrored: bool) -> int:
    return chess.square_mirror(square) if mirrored else square


def _agg_attention(attns: list[torch.Tensor]) -> np.ndarray:
    return torch.stack([a[0] for a in attns]).mean(dim=0).float().cpu().numpy()


def _top_squares(weights: np.ndarray, board: chess.Board, mirrored: bool, topk: int) -> list[dict]:
    squares = []
    for sq in np.argsort(-weights)[:topk]:
        real = _coordinate(int(sq), mirrored)
        squares.append({"square": chess.square_name(real), "piece": _piece_name(board, real),
                        "weight": round(float(weights[sq]), 4)})
    return squares


def _relations(board: chess.Board, attn: np.ndarray, mirrored: bool, topk: int) -> list[dict]:
    pieces = board.piece_map()
    edges = []
    for source, piece in pieces.items():
        for target in board.attacks(source) & board.occupied:
            other = pieces[target]
            weight = attn[_coordinate(source, mirrored), _coordinate(target, mirrored)]
            edges.append({"from": chess.square_name(source), "to": chess.square_name(target),
                          "subject": _piece_name(board, source), "object": _piece_name(board, target),
                          "relation": "defends" if piece.color == other.color else "attacks",
                          "weight": float(weight)})
    return sorted(edges, key=lambda item: item["weight"], reverse=True)[:topk]


def _full_map(weights: np.ndarray, mirrored: bool) -> dict[str, float]:
    maximum = float(weights.max()) or 1.0
    return {chess.square_name(_coordinate(sq, mirrored)): round(float(weight) / maximum, 4)
            for sq, weight in enumerate(weights)}


@torch.inference_mode()
def attention_report(net, board: chess.Board, device, move: chess.Move | None = None, topk: int = 6) -> dict:
    """Use a selected legal move, or the masked neural policy's favourite move."""
    if move is not None and move not in board.legal_moves:
        raise ValueError("The attention move must be legal on this board")
    piece_ids, features, mirrored = encode_position(board)
    logits, value, attns = net(torch.from_numpy(piece_ids).unsqueeze(0).to(device),
                              torch.from_numpy(features).unsqueeze(0).to(device), return_attn=True)
    attn = _agg_attention(attns)
    value_sal = attn[CLS_TOKEN, :NUM_SQUARES]
    moves, indices = legal_moves_with_indices(board, mirrored)
    report = {"value": round(float(value.item()), 4), "chosen_move": None, "chosen_san": None, "top_moves": [],
              "value_saliency": _top_squares(value_sal, board, mirrored, topk),
              "value_saliency_full": _full_map(value_sal, mirrored),
              "move_saliency": [], "move_saliency_full": {},
              "relations": _relations(board, attn, mirrored, topk * 2)}
    if board.is_game_over():
        return report
    priors = torch.softmax(logits[0, indices], dim=0).float().cpu().numpy()
    order = np.argsort(-priors)
    focus = moves[int(order[0])] if move is None else move
    start = _coordinate(focus.from_square, mirrored)
    end = _coordinate(focus.to_square, mirrored)
    saliency = (attn[start, :NUM_SQUARES] + attn[end, :NUM_SQUARES]) / 2
    report.update(chosen_move=focus.uci(), chosen_san=board.san(focus),
                  top_moves=[{"uci": moves[i].uci(), "prob": round(float(priors[i]), 4)} for i in order[:topk]],
                  move_saliency=_top_squares(saliency, board, mirrored, topk),
                  move_saliency_full=_full_map(saliency, mirrored))
    return report


def default_ckpt() -> Path:
    override = os.getenv("CHESS_TEACHER_CHECKPOINT")
    return Path(override).expanduser() if override else ROOT / "checkpoints_v5" / "best.pt"


@lru_cache(maxsize=1)
def _load_cpu(checkpoint: Path, mtime: int):
    # One position at a time uses small matrices; avoid a BLAS thread pool per request.
    torch.set_num_threads(1)
    return load_net(checkpoint, "cpu")


@lru_cache(maxsize=128)
def _report(checkpoint: Path, mtime: int, fen: str, uci: str | None) -> dict:
    board = chess.Board(fen)
    move = board.parse_uci(uci) if uci else None
    report = attention_report(_load_cpu(checkpoint, mtime), board, "cpu", move)
    report["checkpoint"] = f"{checkpoint.parent.name}/{checkpoint.name}"
    return report


def cached_report(fen: str, uci: str | None = None) -> dict:
    checkpoint = default_ckpt().resolve()
    # ponytail: serialize single-position CPU inference; batch only if serving many users.
    with _CPU_INFERENCE:
        return _report(checkpoint, checkpoint.stat().st_mtime_ns, fen, uci)


def format_report_for_prompt(report: dict) -> str:
    squares = report["move_saliency"] or report["value_saliency"]
    context = ", ".join(f"{s['square']} ({s['piece']})" for s in squares[:4])
    focus = f"for square tokens of {report['chosen_san']}" if report["chosen_san"] else "for the value token"
    focus_squares = {s["square"] for s in squares[:4]}
    edges = sorted(report["relations"], key=lambda e: e["from"] in focus_squares or e["to"] in focus_squares,
                   reverse=True)[:6]
    edges = [f"- {e['subject']} on {e['from']} {e['relation']} {e['object']} on {e['to']} "
             f"(attention {e['weight']:.3f})" for e in edges]
    return "\n".join([f"Neural attention {focus}: {context}.",
                      "Current board relations ranked by neural attention (geometry, not capture legality):", *edges])
