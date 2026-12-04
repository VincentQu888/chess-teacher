from contextlib import contextmanager
from dataclasses import asdict
from typing import Literal

import chess
import chess.engine
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import chess_teacher as ct

app = FastAPI(title="Chess Teacher")


class PositionRequest(BaseModel):
    fen: str | None = Field(None, max_length=120)
    moves: list[str] | None = Field(None, max_length=512)


class EvalRequest(PositionRequest):
    depth: int = Field(12, ge=1, le=22)
    threads: int = Field(2, ge=1, le=8)


class CoachRequest(EvalRequest):
    depth: int = Field(16, ge=1, le=22)
    top: int = Field(3, ge=1, le=5)
    pv_plies: int = Field(10, ge=1, le=20)
    max_candidates: int = Field(3, ge=0, le=4)
    llm: bool = True
    attention: bool = True
    model: str | None = Field(None, max_length=200)


class AnalyzeRequest(CoachRequest):
    prompt: str = Field("", max_length=1200)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(CoachRequest):
    question: str = Field(min_length=1, max_length=1200)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)


class SaliencyRequest(PositionRequest):
    move: str | None = Field(None, max_length=16)


def checked_board(request: PositionRequest) -> chess.Board:
    try:
        return ct.build_board(request.fen, request.moves)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@contextmanager
def stockfish(threads: int):
    path = ct.find_engine_path()
    if not path:
        raise HTTPException(status_code=503, detail="Stockfish not found; set STOCKFISH_PATH")
    try:
        with chess.engine.SimpleEngine.popen_uci(str(path), timeout=10) as engine:
            engine.configure({"Threads": threads, "Hash": 16})
            yield engine
    except (OSError, chess.engine.EngineError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail="Stockfish could not finish the analysis") from exc


def line_to_dict(line: ct.LineResult) -> dict:
    return {**asdict(line), "formatted_score": ct.format_score(line.score)}


def coach(board: chess.Board, request: CoachRequest, question: str, history=()):
    # Do not trust engine scores, lines, or tags sent by a client. Search this board.
    lines, alternatives = [], []
    if not board.is_game_over():
        with stockfish(request.threads) as engine:
            lines = ct.engine_top_lines(board, engine, request.depth, request.top, request.pv_plies)
            alternatives = ct.build_hypothetical_lines(board, engine, question, lines, request.depth,
                                                       request.pv_plies, request.max_candidates)
    answer, error = ct.explain(board, question, lines, alternatives, request.model or ct.DEFAULT_MODEL,
                               include_attention=request.attention, use_llm=request.llm, history=history)
    return lines, alternatives, answer, error


@app.post("/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    board = checked_board(request)
    lines, branches, answer, error = coach(board, request, request.prompt)
    return {"fen": board.fen(), "prompt": request.prompt, "engine_lines": [line_to_dict(line) for line in lines],
            "candidate_lines": [line_to_dict(line) for line in branches], "llm_answer": answer, "llm_error": error}


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    board = checked_board(request)
    lines, branches, answer, error = coach(board, request, request.question,
                                          [msg.model_dump() for msg in request.history])
    return {"answer": answer, "error": error, "hypothetical_lines": [line_to_dict(line) for line in branches],
            "engine_lines": [line_to_dict(line) for line in lines]}


@app.post("/eval")
def eval_position(request: EvalRequest) -> dict:
    board = checked_board(request)
    outcome = board.outcome()
    alphazero = None
    if outcome:
        winner = outcome.winner
        white_score = {"cp": 0} if winner is None else {"mate": 0, "mate_winner": 1 if winner else -1}
    else:
        with stockfish(request.threads) as engine:
            info = engine.analyse(board, chess.engine.Limit(depth=request.depth, time=ct.SEARCH_SECONDS))
        white_score = ct.score_to_dict(info["score"].white())
        if az := ct.attention_report_json(board):
            value = az["value"]
            alphazero = {"value_white": value if board.turn else -value, "value_stm": value,
                         "checkpoint": az["checkpoint"]}
    return {"fen": board.fen(), "turn": ct.cname(board.turn).lower(), "game_over": outcome is not None,
            "stockfish": {"score": white_score, "formatted": ct.format_score(white_score)}, "alphazero": alphazero}


@app.post("/saliency")
def saliency(request: SaliencyRequest) -> dict:
    board = checked_board(request)
    try:
        if request.move and board.is_game_over():
            raise ValueError("There is no move to highlight after the game is over")
        move = ct.parse_move(board, request.move) if request.move else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    data = ct.attention_report_json(board, move)
    if not data:
        raise HTTPException(status_code=503, detail="Attention model unavailable (install torch and check the checkpoint)")
    return {"value": data["value"], "chosen_move": data["chosen_move"], "chosen_san": data["chosen_san"],
            "checkpoint": data["checkpoint"], "top_moves": data["top_moves"],
            "value_saliency": data["value_saliency_full"], "move_saliency": data["move_saliency_full"],
            "relations": data["relations"]}
