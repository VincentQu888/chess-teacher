"""Coach regressions independent of the engine and LLM service."""
import io
import json

import chess
import pytest

import chess_teacher as ct

PIN_FEN = "rn1qkb1r/ppp2ppp/3pp3/4n3/2B1P1b1/2NP1N2/PPPB1PPP/R2QK2R w KQkq - 0 7"
MATE_FEN = "8/4N1pk/8/R7/8/8/8/6K1 w - - 0 1"


def line(moves, score=None, *, branch_ply=1):
    return ct.LineResult("test", moves, score or {"cp": 0}, [], "engine", branch_ply)


def test_attacks_are_scoped_to_the_board_after_each_move():
    board = chess.Board("r2k2nr/ppp2pQp/2npb3/2bNp3/2BqP3/8/PPPP2PP/R1BKNR2 w - - 6 11")
    steps = ct.replay(board, ["Qxh8"])
    assert "captures the Black rook on h8" in steps[0].facts
    assert "no enemy piece attacks h8 immediately afterwards" in steps[0].facts
    assert board.piece_at(chess.H8).color == chess.BLACK


def test_relative_pin_is_only_named_when_the_reply_uses_it():
    board = chess.Board(PIN_FEN)
    loose = ct.replay(board, ["Nxe5"])
    assert not any("pinned" in fact for fact in loose[0].facts)
    steps = ct.replay(board, ["Nxe5", "Bxd1", "Nxf7", "Kxf7", "Rxd1"])
    assert any("pinned to the White queen on d1 by the Black bishop on g4" in fact for fact in steps[0].facts)
    assert "captures the White queen on d1" in steps[1].facts
    assert ct.material(steps[-1].after, chess.WHITE) - ct.material(board, chess.WHITE) == -5


def test_mate_pattern_and_definition_ground_the_llm(monkeypatch):
    def coach(prompt, model):
        assert "Anastasia's mate" in prompt and "knight + rook" in prompt
        assert "1.Rh5#" in prompt
        return "[1]"

    monkeypatch.setattr(ct, "hf_generate", coach)
    board = chess.Board(MATE_FEN)
    answer, error = ct.explain(board, "What is the best move?", [line(["Rh5#"], {"mate": 1})], [],
                               include_attention=False)
    assert "Anastasia's mate" in answer and error is None


def test_opening_answer_uses_exact_book_only():
    book = chess.Board("rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 3")
    unknown = chess.Board("r2q1rk1/pbpn2pp/1p1ppn2/5pB1/1PPP4/2QBPN2/P4PPP/R4RK1 b - - 0 11")
    for board, expected in [(book, "known book line"), (unknown, "can't identify")]:
        answer, error = ct.explain(board, "What opening is this?", [], [], use_llm=False)
        assert expected in answer and error is None


def test_post_move_facts_include_fork_capture_and_net_gain():
    board = chess.Board("1k5r/1p3pp1/p3p2p/Pn2N3/q7/6QP/5PP1/3R2K1 w - - 0 1")
    pv = line(["Nd7+", "Ka8", "Nb6+", "Ka7", "Nxa4"])
    answer, error = ct.explain(board, "Explain the sequence", [pv], [], use_llm=False)
    assert "double check" in answer and "forks the king and the Black queen on a4" in answer
    assert "captures the Black queen on a4" in answer and "shifts 9 point(s) toward White" in answer
    assert error is None


@pytest.mark.parametrize("moves,expected", [
    (["e4", "a6", "e5", "d5", "exd6"], "captures the Black pawn on d5 en passant"),
    (["Nf3", "Nf6", "g3", "g6", "Bg2", "Bg7", "O-O"], "castles kingside"),
])
def test_special_moves(moves, expected):
    assert expected in ct.replay(chess.Board(), moves)[-1].facts
    board = chess.Board("k7/4P3/8/8/8/8/8/4K3 w - - 0 1")
    promoted = ct.replay(board, ["e8=N"])[0]
    assert "promotes to knight" in promoted.facts and promoted.after.is_insufficient_material()


@pytest.mark.parametrize("false_claim", [
    "Rh5# is a double check.",
    "Black plays Rh5#.",
    "The bishop on d4 controls the long diagonal.",
    "The rook on a5 attacks the king on h7.",
    "White should play Qxf7 instead.",
    "After <SAN>: The move Rh5# pins the White rook to the king.",
    '{"facts":[1],"explanation":"The king forfeits because the board is tilted."}',
    "[]", "[true]", "[1, 1]", "[999]", "[1.0]", "[0]", "[1,\"2\"]",
])
def test_incorrect_reply_falls_back_without_retry(monkeypatch, false_claim):
    calls = []

    def make_error(prompt, model):
        calls.append(prompt)
        return false_claim

    monkeypatch.setattr(ct, "hf_generate", make_error)
    board = chess.Board(MATE_FEN)
    mate = line(["Rh5#"], {"mate": 1})
    expected, _ = ct.explain(board, "Best move?", [mate], [], use_llm=False)
    answer, error = ct.explain(board, "Best move?", [mate], [], include_attention=False)
    assert answer == expected and "didn't pass" in error
    assert len(calls) == 1


def test_evidence_selection_may_not_omit_the_refutation(monkeypatch):
    board = chess.Board(PIN_FEN)
    asked = line(["Nxe5", "Bxd1", "Nxf7", "Kxf7", "Rxd1"], {"cp": -350})
    best = line(["h3"], {"cp": -50})
    monkeypatch.setattr(ct, "hf_generate", lambda *args: "[1]")
    answer, error = ct.explain(board, "Why not Nxe5?", [best], [asked], include_attention=False)
    assert "Bxd1" in answer and "didn't pass" in error


def test_square_control_question_does_not_branch_on_pawn_push():
    board = chess.Board()
    assert ct.find_prompt_moves("Who controls e4?", board) == []
    assert ct.find_prompt_moves("Why play e4?", board) == ["e4"]
    answer, _ = ct.explain(board, "Who controls e4?", [line(["e4"])], [], use_llm=False)
    assert "Current control of e4: none" in answer and "top move" not in answer


@pytest.mark.parametrize("question", ["After Nxe5, what about Bxd1?", "What about Bxd1 after Nxe5?"])
def test_explicit_branch_resolves_on_the_right_board(question):
    assert ct.extract_hypothetical_candidates(question, chess.Board(PIN_FEN), []) == [(["Nxe5"], "Bxd1")]


def test_unsearched_move_does_not_get_an_unrelated_explanation():
    answer, error = ct.explain(chess.Board(), "Why play d4?", [line(["e4"])], [], use_llm=False)
    assert "don't have a Stockfish line" in answer and "e4" not in answer and error is None


def test_unavailable_coach_is_labeled_and_does_not_change_the_facts(monkeypatch):
    def offline(prompt, model):
        raise RuntimeError("Model offline")

    monkeypatch.setattr(ct, "hf_generate", offline)
    board = chess.Board(MATE_FEN)
    answer, error = ct.explain(board, "Best move?", [line(["Rh5#"], {"mate": 1})], [], include_attention=False)
    assert "checkmate" in answer and error == "Model offline"


@pytest.mark.parametrize("backend", ["ollama", "hf"])
def test_provider_returns_evidence_selection(backend, monkeypatch):
    monkeypatch.setenv("CHESS_TEACHER_LLM", backend)
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    monkeypatch.setenv("HF_TOKEN", "test-token")

    def respond(req, timeout):
        payload = json.loads(req.data)
        message = {"message": {"content": "[1]"}}
        assert payload["model"] == "test-model" and payload["stream"] is False
        if backend == "ollama":
            assert req.full_url == "http://127.0.0.1:11434/api/chat"
            assert payload["think"] is False and payload["format"]["type"] == "array"
        else:
            assert req.full_url == "https://router.huggingface.co/v1/chat/completions"
            assert req.get_header("Authorization") == "Bearer test-token"
            message = {"choices": [message]}
        return io.BytesIO(json.dumps(message).encode())

    monkeypatch.setattr(ct.urllib.request, "urlopen", respond)
    assert ct.hf_generate("test prompt", "test-model") == "[1]"
