"""Inspect the attention-weighted board: python -m alphazero.explain_position --fen FEN."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess

if __package__:
    from .attention_explain import attention_report, default_ckpt, format_report_for_prompt, load_net
else:
    from attention_explain import attention_report, default_ckpt, format_report_for_prompt, load_net


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fen", default=chess.STARTING_FEN)
    ap.add_argument("--move", help="Legal UCI move (default: highest neural policy prior)")
    ap.add_argument("--ckpt", type=Path, default=default_ckpt())
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    try:
        board = chess.Board(args.fen)
        if not board.is_valid():
            raise ValueError("invalid chess position")
        move = board.parse_uci(args.move) if args.move else None
        if args.move and not move:
            raise ValueError("the attention move must be legal")
        report = attention_report(load_net(args.ckpt, args.device), board, args.device, move, args.topk)
    except (OSError, RuntimeError, ValueError) as exc:
        ap.error(str(exc))
    report["prompt_block"] = format_report_for_prompt(report)
    report["checkpoint"] = f"{args.ckpt.parent.name}/{args.ckpt.name}"
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
