"""Stockfish searches and board replay supply the facts; the LLM teaches from them."""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError
from shutil import which

import chess
import chess.engine

import chess_concepts as concepts

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = os.getenv("CHESS_TEACHER_MODEL") or os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
# A depth request is a ceiling, not permission to block the coach indefinitely.
SEARCH_SECONDS = 3.0
LOG = logging.getLogger(__name__)


@dataclass
class LineResult:
    label: str
    moves: list[str]
    score: dict[str, int]
    tags: list[dict]
    source: str
    branch_ply: int = 1
    depth: int | None = None


@dataclass
class Ply:
    label: str
    san: str
    move: chess.Move
    after: chess.Board
    facts: list[str]


def cname(color: chess.Color) -> str:
    return "White" if color else "Black"


def find_engine_path(cli_path: str | None = None) -> Path | None:
    override = cli_path or os.getenv("STOCKFISH_PATH")
    if override:
        path = Path(override).expanduser()
        return path.resolve() if path.is_file() else None
    found = which("stockfish")
    candidates = [ROOT / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
                  ROOT / "stockfish-windows-x86-64-avx2.exe", ROOT / "stockfish",
                  Path(found) if found else Path("/usr/games/stockfish"),
                  Path("/opt/homebrew/bin/stockfish"), Path("/usr/local/bin/stockfish")]
    return next((p for p in candidates if p.is_file()), None)


def load_hf_token() -> str | None:
    token = os.getenv("HUGGINGFACE_API_TOKEN") or os.getenv("HF_TOKEN")
    path = ROOT / "api_token.txt"
    return token or (path.read_text(encoding="utf-8").strip() if path.is_file() else None)


def parse_move(board: chess.Board, token: str) -> chess.Move:
    token = token.strip().rstrip("!?")
    if token[:3].lower() in ("o-o", "0-0"):
        token = token.upper().replace("0", "O")
    # UCI is case-insensitive here; preserve SAN's pawn/bishop distinction first.
    for parse, text in ((board.parse_uci, token.lower()), (board.parse_san, token),
                        (board.parse_san, token[:1].upper() + token[1:])):
        try:
            move = parse(text)
        except ValueError:
            continue
        if move:
            return move
    raise ValueError(f"Illegal or unknown move: {token}")


def build_board(fen: str | None, moves: list[str] | None) -> chess.Board:
    board = chess.Board(fen) if fen else chess.Board()
    if not board.is_valid():
        issues = [flag.name.lower().replace("_", " ") for flag in chess.Status if flag & board.status()]
        raise ValueError(f"Invalid chess position: {', '.join(issues)}")
    for token in moves or []:
        if board.is_game_over():
            raise ValueError("Cannot play a move after the game is over")
        board.push(parse_move(board, token))
    return board


def score_to_dict(score: chess.engine.Score) -> dict[str, int]:
    if score.mate() == 0:
        return {"mate": 0, "mate_winner": 1 if score == chess.engine.MateGiven else -1}
    return {"mate": score.mate()} if score.is_mate() else {"cp": score.score()}


def format_score(score: dict[str, int]) -> str:
    if score.get("mate") == 0:
        return "checkmate won" if score.get("mate_winner") == 1 else "checkmated"
    if "mate" in score:
        return f"mate {score['mate']:+d}"
    return f"{score['cp'] / 100:+.2f}"


def score_key(score: dict[str, int]) -> int:
    mate = score.get("mate")
    if mate is None:
        return score["cp"]
    if mate == 0:
        return 100000 * score.get("mate_winner", -1)
    return (100000 if mate > 0 else -100000) - mate


def terminal_note(board: chess.Board) -> str | None:
    outcome = board.outcome()
    if outcome is None:
        return None
    if outcome.winner is not None:
        return f"Checkmate: {cname(outcome.winner)} wins. There is no next move."
    reason = outcome.termination.name.lower().replace("_", " ")
    return f"The game is drawn ({reason}). There is no next move."


def ply_label(board: chess.Board, ply_index: int, san: str) -> str:
    offset = ply_index - 1 + (not board.turn)
    return f"{board.fullmove_number + offset // 2}{'...' if offset % 2 else '.'}{san}"


def describe_piece(board: chess.Board, square: chess.Square) -> str:
    piece = board.piece_at(square)
    name = f"{cname(piece.color)} {chess.piece_name(piece.piece_type)}" if piece else "empty square"
    return f"{name} on {chess.square_name(square)}"


def material(board: chess.Board, side: chess.Color) -> int:
    """Approximate material balance, not position value (pawns=1, N/B=3, R=5, Q=9)."""
    return sum(concepts.PIECE_VALUES[pt] * (len(board.pieces(pt, side)) - len(board.pieces(pt, not side)))
               for pt in chess.PIECE_TYPES if pt != chess.KING)


def replay(board: chess.Board, moves: list[str]) -> list[Ply]:
    """Replay a single legal variation; facts at each ply cannot leak across lines."""
    b = board.copy()
    plies = []
    for i, token in enumerate(moves):
        if b.is_game_over():
            raise ValueError("Variation continues after the game is over")
        move = parse_move(b, token)
        san, mover = b.san(move), b.turn
        start, end = move.from_square, move.to_square
        facts = []
        if b.is_capture(move):
            ep = b.is_en_passant(move)
            target = end - (8 if mover else -8) if ep else end
            facts.append(f"captures the {describe_piece(b, target)}" + (" en passant" if ep else ""))
        elif b.is_castling(move):
            facts.append("castles kingside" if b.is_kingside_castling(move) else "castles queenside")
        else:
            facts.append(f"moves the {describe_piece(b, start)} to {chess.square_name(end)}")
        if move.promotion:
            facts.append(f"promotes to {chess.piece_name(move.promotion)}")

        # See the reply on this actual board, not a detector's guess at a threat.
        after = b.copy()
        after.push(move)
        if san.endswith("#"):
            name = next((c.name for c in concepts.detect_checkmate_patterns(b)
                         if c.detail.startswith(move.uci() + " ")), "Checkmate")
            definition = concepts.concept_description(name)
            facts.append("checkmate" + (f" ({name}: {definition.rstrip('.')})" if definition else ""))
            king = after.king(after.turn)
            for sq in chess.SquareSet(chess.BB_KING_ATTACKS[king]):
                if after.color_at(sq) == after.turn:
                    facts.append(f"{chess.square_name(sq)} is occupied by the {describe_piece(after, sq)}")
                elif attackers := after.attackers(mover, sq):
                    facts.append(f"{chess.square_name(sq)} is covered by the "
                                 + ", ".join(describe_piece(after, attacker) for attacker in attackers))
        elif after.is_check():
            checkers = after.checkers()
            facts.append(("double check" if len(checkers) > 1 else "check") + " from "
                         + ", ".join(describe_piece(after, sq) for sq in checkers))
            if end in checkers:
                targets = [sq for sq in after.attacks(end)
                           if after.color_at(sq) == after.turn
                           and after.piece_type_at(sq) in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)]
                if targets:
                    facts.append("forks the king and the " + ", ".join(describe_piece(after, sq) for sq in targets))
        end_note = terminal_note(after)
        if end_note and not san.endswith("#"):
            facts.append(end_note.removesuffix(". There is no next move."))
        elif not end_note and after.legal_moves.count() == 1:
            facts.append(f"{cname(after.turn)} has only one legal reply")
        if not end_note:
            center = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
            targets = (after.attacks(end) - b.attacks(start)) & (center | after.occupied_co[not mover])
            if targets:
                facts.append(f"the piece on {chess.square_name(end)} newly controls "
                             + ", ".join(chess.square_name(sq) for sq in targets))
            if not after.attackers(not mover, end):
                facts.append(f"no enemy piece attacks {chess.square_name(end)} immediately afterwards")

        # Only call out a relative pin when the shown reply exploits that exact ray.
        if i + 1 < len(moves):
            reply = parse_move(after, moves[i + 1])
            rear, slider = reply.to_square, reply.from_square
            victim, pinner = b.piece_at(rear), b.piece_at(slider)
            if (victim and pinner and victim.color == mover and pinner.color != mover
                    and pinner.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN)
                    and chess.between(slider, rear) & b.occupied == chess.BB_SQUARES[start]
                    and concepts.PIECE_VALUES[victim.piece_type] > concepts.PIECE_VALUES[b.piece_type_at(start)]
                    and after.is_capture(reply)):
                facts.append(f"moves a piece pinned to the {describe_piece(b, rear)} by the {describe_piece(b, slider)}")
        plies.append(Ply(ply_label(board, i + 1, san), san, move, after, facts))
        b = after
    return plies


def _line_result(board, info, label, source, pv_plies, prefix=(), branch_ply=1) -> LineResult:
    # Keep the queried branch move visible even if the requested preview is shorter.
    san = list(prefix)
    b = board.copy()
    for token in prefix:
        b.push(parse_move(b, token))
    for move in info["pv"][:max(1, pv_plies - len(prefix))]:
        if b.is_game_over():
            break  # Stop at an automatic draw even if the engine's PV continues.
        san.append(b.san(move))
        b.push(move)
    plies = replay(board, san)
    tags = [{"ply": i, "move": p.san, "tags": p.facts} for i, p in enumerate(plies, 1)]
    return LineResult(label, [p.san for p in plies], score_to_dict(info["score"].pov(board.turn)),
                      tags, source, branch_ply, info.get("depth"))


def tactical_depth(board: chess.Board, depth: int) -> int:
    return depth + (4 if board.is_check() or sum(board.is_capture(m) for m in board.legal_moves) >= 4 else 0)


def _limit(board: chess.Board, depth: int) -> chess.engine.Limit:
    return chess.engine.Limit(depth=tactical_depth(board, depth), time=SEARCH_SECONDS)


def engine_top_lines(board, engine, depth: int, top: int, pv_plies: int) -> list[LineResult]:
    if board.is_game_over():
        return []
    infos = engine.analyse(board, _limit(board, depth), multipv=top)
    return [_line_result(board, info, f"engine_{i}", "engine", pv_plies)
            for i, info in enumerate(infos, 1) if info.get("pv")]


# Longer alternatives first, and a lookahead (not a word boundary) after +/#.
_MOVE_TOKEN_RE = re.compile(
    r"(?<!\w)(?:[a-h][1-8][a-h][1-8][nbrq]?|[o0]-[o0](?:-[o0])?|"
    r"[nbrqk][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[nbrq])?|"
    r"[a-h][1-8](?:=[nbrq])?)[+#]?(?![\w+#])", re.IGNORECASE,
)
_SQUARE = re.compile(r"[a-h][1-8]", re.IGNORECASE)


def _mentions(question: str):
    for match in _MOVE_TOKEN_RE.finditer(question):
        token = match[0]
        if _SQUARE.fullmatch(token) and re.search(
            r"\b(?:on|of|from|to|at|square|controls?|attacks?|defends?|guards?|covers?|protects?)\s+(?:square\s+)?$",
            question[:match.start()], re.IGNORECASE,
        ):
            continue  # square in a positional question, not a pawn move
        yield match


def _mentioned_move(board, token) -> str | None:
    try:
        move = parse_move(board, token.lower() if _SQUARE.fullmatch(token) else token)
        return board.san(move)
    except ValueError:
        return None


def find_prompt_moves(prompt: str, board: chess.Board) -> list[str]:
    return list(dict.fromkeys(san for mention in _mentions(prompt)
                              if (san := _mentioned_move(board, mention[0]))))


def extract_hypothetical_candidates(text, board, engine_lines, max_lookahead=2):
    mentions = list(_mentions(text))
    after = re.search(r"\bafter\b", text, re.IGNORECASE)
    if len(mentions) > 1 and after and after.start() < mentions[-1].start():
        # Handle both “after X, what about Y?” and “what about Y after X?”.
        if mentions[0].start() < after.start():
            mentions = [*(m for m in mentions if m.start() > after.start()), mentions[0]]
        prefix = []
        b = board.copy()
        for mention in mentions[:-1]:
            san = _mentioned_move(b, mention[0])
            if not san or b.is_game_over():
                return []
            b.push_san(san)
            prefix.append(san)
        san = _mentioned_move(b, mentions[-1][0]) if not b.is_game_over() else None
        return [(prefix, san)] if san else []
    if not mentions:
        return []
    # A single move name can refer to an immediate reply in the main line.
    positions = [(board, [])]
    if engine_lines:
        b = board.copy()
        for i, token in enumerate(engine_lines[0].moves[:max_lookahead], 1):
            b.push(parse_move(b, token))
            positions.append((b.copy(), engine_lines[0].moves[:i]))
    found = []
    for mention in mentions:
        for b, prefix in positions:
            if not b.is_game_over() and (san := _mentioned_move(b, mention[0])):
                branch = (prefix, san)
                if branch not in found:
                    found.append(branch)
                break
    return found


def hypothetical_line(board, engine, prefix_moves, user_move, depth, pv_plies) -> LineResult | None:
    """Restrict Stockfish to the asked move at the branch. Its score and PV stay paired."""
    b = board.copy()
    try:
        for token in prefix_moves:
            if b.is_game_over():
                return None
            b.push(parse_move(b, token))
        move = parse_move(b, user_move)
    except ValueError:
        return None
    if b.is_game_over():
        return None
    info = engine.analyse(b, _limit(b, depth), root_moves=[move])
    if not info.get("pv") or info["pv"][0] != move:
        raise chess.engine.EngineError("Stockfish did not return the requested variation")
    return _line_result(board, info, f"What if {b.san(move)}?", "hypothetical", pv_plies,
                        prefix_moves, branch_ply=len(prefix_moves) + 1)


def build_hypothetical_lines(board, engine, question, engine_lines, depth, pv_plies, max_lines=4):
    results = []
    for prefix, san in extract_hypothetical_candidates(question, board, engine_lines):
        if len(results) >= max_lines:
            break
        if not prefix and any(line.moves[0] == san for line in engine_lines):
            continue  # same root move, so the multipv score and line already answer it
        line = hypothetical_line(board, engine, prefix, san, depth, pv_plies)
        if line:
            results.append(line)
    return results


def format_line_for_prompt(board: chess.Board, line: LineResult) -> str:
    return " ".join(ply_label(board, i, san) for i, san in enumerate(line.moves, 1))


def attention_report_json(board: chess.Board, move: chess.Move | None = None) -> dict | None:
    if os.getenv("CHESS_TEACHER_ATTENTION", "1") == "0":
        return None
    try:
        from alphazero.attention_explain import cached_report
        return cached_report(board.fen(en_passant="fen"), move.uci() if move else None)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, UnpicklingError) as exc:
        LOG.info("Attention unavailable: %s", exc)
        return None


def _control_evidence(board: chess.Board, question: str) -> list[str]:
    # Give exact geometry for squares the student asked about, even if empty.
    squares = dict.fromkeys(word.lower() for word in re.findall(r"\b[a-h][1-8]\b", question, re.I))
    details = []
    for square in squares:
        attackers = [describe_piece(board, source) for color in chess.COLORS
                     for source in board.attackers(color, chess.parse_square(square))]
        details.append(f"Current control of {square}: {', '.join(attackers) or 'none'} (not necessarily legal captures).")
    return details


def build_ground_truth_block(board: chess.Board, include_attention: bool = True, *,
                             focus: chess.Move | None = None, question: str = "") -> str:
    pieces = board.piece_map()
    blocks = [f"{cname(board.turn)} to move. Current pieces by square:"]
    for color in chess.COLORS:
        blocks.append(f"{cname(color)}: " + ", ".join(
            f"{chess.piece_name(piece.piece_type)} {chess.square_name(sq)}" for sq, piece in sorted(pieces.items()) if piece.color == color))
    blocks.extend(_control_evidence(board, question))
    structural = concepts.detect_pawn_structure(board) + concepts.detect_bishops(board)
    blocks.extend(f"Positional observation: {c.detail}" for c in structural[:6])
    book = concepts.detect_opening(board)
    if book:
        blocks.append(book[0].detail)
    if include_attention:
        data = attention_report_json(board, focus)
        if data:
            from alphazero.attention_explain import format_report_for_prompt
            blocks.append(format_report_for_prompt(data))
    return "\n".join(blocks)


def _evaluation(board: chess.Board, line: LineResult) -> str:
    depth = f", depth {line.depth}" if line.depth is not None else ""
    return f"{format_score(line.score)} for {cname(board.turn)}{depth}"


def _line_payoff(board: chess.Board, plies: list[Ply]) -> str:
    delta = material(plies[-1].after, board.turn) - material(board, board.turn)
    if not delta:
        return ""
    side = board.turn if delta > 0 else not board.turn
    return f"In this sample, the net material balance shifts {abs(delta)} point(s) toward {cname(side)}."


def _line_summary(board: chess.Board, selected, best) -> str:
    line, plies = selected[0]
    branch = line.branch_ply
    if branch > 1:
        prefix = " ".join(p.label for p in plies[:branch - 1])
        lead = f"After {prefix}, {plies[branch - 1].label} scores {_evaluation(board, line)} from the branch."
    elif best is line:
        lead = f"Stockfish's top move is {plies[0].label} ({_evaluation(board, line)})."
    elif best:
        lead = (f"Stockfish scores {plies[0].label} at {_evaluation(board, line)} versus "
                f"{best.moves[0]} ({_evaluation(board, best)}).")
    else:
        lead = f"Stockfish scores {plies[0].label} at {_evaluation(board, line)}."
    other_moves = [f"{steps[alt.branch_ply - 1].label} ({_evaluation(board, alt)})"
                   for alt, steps in selected[1:] if alt is not best]
    if other_moves:
        lead += " Other requested moves: " + "; ".join(other_moves) + "."
    return lead


def _asks_for_line(question: str) -> bool:
    return bool(re.search(r"\b(?:line|sequence|continuation|happens)\b", question, re.I))


def _fallback(board: chess.Board, selected, best, question) -> str:
    if not selected:
        return "There is no Stockfish line available for this position."
    line, plies = selected[0]
    branch = line.branch_ply
    lead = _line_summary(board, selected, best)
    whole_line = _asks_for_line(question)
    parts = [lead, "Example: " + " ".join(p.label for p in plies) + "."]
    for i, p in enumerate(plies):
        if whole_line or i in (branch - 1, branch) or p.san.endswith("#") or any("forks" in f for f in p.facts):
            parts.append(f"{p.label} " + "; ".join(p.facts) + ".")
    if payoff := _line_payoff(board, plies):
        parts.append(payoff)
    return " ".join(parts)


def _fact_ids(reply: str, facts: list[str], required: set[int], limit: int) -> list[int]:
    """A model can select evidence, not publish unchecked chess claims."""
    ids = json.loads(reply)
    if (not isinstance(ids, list) or not 1 <= len(ids) <= limit
            or any(type(i) is not int or not 1 <= i <= len(facts) for i in ids)
            or len(set(ids)) != len(ids) or not required.issubset(ids)):
        raise ValueError("Invalid evidence selection")
    return ids


def hf_generate(prompt: str, model: str) -> str:
    """One request, either to a local Ollama model or the Hugging Face router."""
    backend = os.getenv("CHESS_TEACHER_LLM", "hf").strip().lower()
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False}
    headers = {"Content-Type": "application/json"}
    budget = 48
    if backend in ("local", "ollama"):
        base = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        url = (base if "://" in base else f"http://{base}") + "/api/chat"
        payload.update(think=False, format={"type": "array", "items": {"type": "integer"}},
                       options={"num_predict": budget, "temperature": 0})
    elif backend == "hf":
        token = load_hf_token()
        if not token:
            raise RuntimeError("Set HF_TOKEN or configure a local Ollama model.")
        url = "https://router.huggingface.co/v1/chat/completions"
        headers["Authorization"] = f"Bearer {token}"
        payload.update(max_tokens=budget, temperature=0)
    else:
        raise RuntimeError("CHESS_TEACHER_LLM must be hf or ollama.")
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        text = (data["choices"][0]["message"] if backend == "hf" else data["message"])["content"].strip()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"The {backend} model returned HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"The {backend} model could not be reached or timed out.") from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"The {backend} model returned an unreadable reply.") from exc
    if not text:
        raise RuntimeError(f"The {backend} model returned an empty reply.")
    return text


def _opening_answer(board: chess.Board) -> str:
    book = concepts.detect_opening(board)
    if book:
        return f"This is a known book line: {concepts._eco_lookup(board)} (ECO)."
    return "I can't identify the opening from this position. There's no matching position in my ECO book."


def explain(board: chess.Board, question: str, engine_lines: list[LineResult],
            alternatives: list[LineResult], model: str = DEFAULT_MODEL, *,
            include_attention: bool = True, use_llm: bool = True,
            history: tuple[dict[str, str], ...] | list[dict[str, str]] = ()) -> tuple[str, str | None]:
    """One evidence path for initial questions and follow-ups; at most one model call."""
    if note := terminal_note(board):
        return note, None
    question = question.strip() or "What is the best move and why?"
    if re.search(r"\b(?:(?:what(?:'s this| is this)?|which|name the) (?:chess )?(?:opening|variation)|"
                 r"ECO (?:code|name)|what is this position from)\b", question, re.I):
        return _opening_answer(board), None

    best = engine_lines[0] if engine_lines else None
    requested = extract_hypothetical_candidates(question, board, engine_lines)
    focused = []
    for prefix, san in requested:
        match = next((ln for ln in alternatives + engine_lines if ln.branch_ply == len(prefix) + 1
                      and ln.moves[:len(prefix) + 1] == prefix + [san]), None)
        if match is not None:
            focused.append(match)
    mentions = list(_mentions(question))
    if mentions and not requested:
        token = mentions[-1][0]
        if not _SQUARE.fullmatch(token) or re.search(r"\b(?:play|after|move|why not)\b", question, re.I):
            return f"{token} isn't a legal move in the position being discussed. Check the move or specify the preceding moves.", None
    if requested and not focused:
        return "The requested move is legal, but I don't have a Stockfish line for it to explain.", None

    relevant = (focused or engine_lines[:1])[:3]
    if best and best not in relevant and (not focused or focused[0].branch_ply == 1):
        relevant = relevant[:2] + [best]
    selected = [(line, replay(board, line.moves)) for line in relevant if line.moves]
    square_facts = _control_evidence(board, question) if not requested else []
    fallback = " ".join(square_facts) or _fallback(board, selected, best, question)
    if not use_llm or not selected:
        return fallback, None

    line, plies = selected[0]
    # Keep a direct answer and its evidence inseparable. The LLM chooses the supporting
    # ideas (and their order), rather than rewriting facts we cannot reliably re-verify.
    if square_facts:
        lead = " ".join(square_facts)
        facts = square_facts.copy()
        required = set(range(1, len(facts) + 1))
    else:
        lead = _line_summary(board, selected, best)
        if _asks_for_line(question):
            lead += " Example: " + format_line_for_prompt(board, line) + "."
        facts = [f"{p.label} " + "; ".join(p.facts) + "." for p in plies]
        required = {line.branch_ply}
        for alt, steps in selected[1:]:
            focus = steps[alt.branch_ply - 1]
            facts.append(f"Compare {focus.label}: " + "; ".join(focus.facts) + ".")
        # If the shown reply immediately takes material, it is part of the lesson.
        if line.branch_ply < len(plies) and plies[line.branch_ply].facts[0].startswith("captures"):
            required.add(line.branch_ply + 1)
        if payoff := _line_payoff(board, plies):
            facts.append(payoff)
    focus_board = plies[line.branch_ply - 2].after if line.branch_ply > 1 else board
    diagram = build_ground_truth_block(focus_board, include_attention,
                                       focus=plies[line.branch_ply - 1].move, question=question)
    conversation = "\n".join(f"{entry['role']}: {entry['content'][:280]}" for entry in history[-3:])
    limit = max(5, len(required))
    cards = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
    prompt = (
        "You are a chess tutor choosing lesson cards. Return only a JSON array of card numbers in the order "
        f"you want the student to read them. Select at most {limit}. Always include {sorted(required)}. "
        "Choose the cards that best explain the answer, not every little detail. "
        "Use the attention-weighted board context to focus on relevant relationships, not to invent a claim.\n\n"
        f"Question: {question}\nAnswer: {lead}\n\n{diagram}\n\nLesson cards:\n{cards}"
        + (f"\n\nEarlier conversation (context, not facts):\n{conversation}" if conversation else "")
    )
    try:
        reply = hf_generate(prompt, model)
    except (RuntimeError, OSError) as exc:
        return fallback, str(exc)
    try:
        chosen = _fact_ids(reply, facts, required, limit)
    except ValueError:
        return fallback, "The model reply didn't pass the evidence check; showing the replay instead."
    # The direct answer may already contain the selected control card(s).
    details = [facts[i - 1] for i in chosen if facts[i - 1] not in lead]
    return "\n\n".join([lead, *details]), None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fen")
    ap.add_argument("--moves", nargs="*")
    ap.add_argument("--prompt")
    ap.add_argument("--stockfish")
    ap.add_argument("--depth", type=int, default=16, choices=range(1, 23), metavar="1..22")
    ap.add_argument("--top", type=int, default=3, choices=range(1, 6), metavar="1..5")
    ap.add_argument("--pv-plies", type=int, default=10, choices=range(1, 21), metavar="1..20")
    ap.add_argument("--threads", type=int, default=2, choices=range(1, 9), metavar="1..8")
    ap.add_argument("--llm", choices=["hf", "none"], default="hf", help="none: show only verified replay")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-candidates", type=int, default=3, choices=range(5), metavar="0..4")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    try:
        board = build_board(args.fen, args.moves)
    except ValueError as exc:
        ap.error(str(exc))
    engine_path = find_engine_path(args.stockfish)
    if board.is_game_over():
        print(terminal_note(board))
        return 0
    if not engine_path:
        ap.error("Stockfish not found. Use --stockfish or set STOCKFISH_PATH.")
    question = args.prompt if args.prompt is not None else input("Question: ")
    with chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=10) as engine:
        engine.configure({"Threads": args.threads})
        lines = engine_top_lines(board, engine, args.depth, args.top, args.pv_plies)
        branches = build_hypothetical_lines(board, engine, question, lines, args.depth,
                                            args.pv_plies, args.max_candidates)
    answer, error = explain(board, question, lines, branches, args.model, use_llm=args.llm != "none")
    for line in [*lines, *branches]:
        print(f"{line.label} ({_evaluation(board, line)}): {format_line_for_prompt(board, line)}")
    print(f"\n{answer}")
    if error:
        print(f"\nCoach: {error}")
    if args.debug:
        print(json.dumps([line.__dict__ for line in [*lines, *branches]], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
