import chess
import chess.engine
import pytest
from fastapi.testclient import TestClient

import chess_teacher as ct
from api.app import app

PIN_FEN = "rn1qkb1r/ppp2ppp/3pp3/4n3/2B1P1b1/2NP1N2/PPPB1PPP/R2QK2R w KQkq - 0 7"
MATE_FEN = "8/4N1pk/8/R7/8/8/8/6K1 w - - 0 1"


@pytest.mark.parametrize("fen,moves", [
    ("8/8/8/8/8/8/8/8 w - - 0 1", None),
    (None, ["--"]),
])
def test_invalid_board_or_null_move_is_rejected(fen, moves):
    with pytest.raises(ValueError):
        ct.build_board(fen, moves)


def test_mate_san_and_black_first_move_numbering():
    assert ct.find_prompt_moves("What about Rh5#?", chess.Board(MATE_FEN)) == ["Rh5#"]
    board = ct.build_board(None, ["e4"])
    assert ct.ply_label(board, 2, "Nf3") == "2.Nf3"


def test_move_score_and_pv_are_from_the_same_branch_search():
    calls = []

    class Engine:
        def analyse(self, board, limit, **kwargs):
            calls.append((board.fen(), limit.depth, kwargs))
            return {"pv": [chess.Move.from_uci("g4d1"), chess.Move.from_uci("e5f7")],
                    "score": chess.engine.PovScore(chess.engine.Cp(344), chess.BLACK),
                    "depth": limit.depth}

    root = chess.Board(PIN_FEN)
    branch = root.copy()
    branch.push_san("Nxe5")
    line = ct.hypothetical_line(root, Engine(), ["Nxe5"], "Bxd1", 10, 3)
    assert len(calls) == 1
    assert calls[0][0] == branch.fen()
    assert calls[0][2]["root_moves"] == [chess.Move.from_uci("g4d1")]
    assert line.moves == ["Nxe5", "Bxd1", "Nxf7"]
    assert line.score == {"cp": -344}


def test_win_and_loss_on_already_mated_boards_do_not_collapse():
    assert ct.score_key(ct.score_to_dict(chess.engine.MateGiven)) > 0
    assert ct.score_key(ct.score_to_dict(chess.engine.Mate(0))) < 0


def test_saliency_respects_the_requested_move_and_weights_real_edges():
    pytest.importorskip("torch")
    board = chess.Board(PIN_FEN)
    response = TestClient(app).post("/saliency", json={"fen": PIN_FEN, "move": "Nxe5"})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["chosen_move"] == "f3e5"
    assert len(data["move_saliency"]) == 64
    assert any(edge["relation"] == "attacks" for edge in data["relations"])
    for edge in data["relations"]:
        a, b = map(chess.parse_square, [edge["from"], edge["to"]])
        assert b in board.attacks(a)
        assert edge["relation"] == ("defends" if board.color_at(a) == board.color_at(b) else "attacks")
        assert 0 < edge["weight"] <= 1


def test_analyze_and_chat_reject_client_facts_and_keep_requested_branch(monkeypatch):
    if not ct.find_engine_path(None):
        pytest.skip("Stockfish not installed")
    monkeypatch.setenv("CHESS_TEACHER_ATTENTION", "0")
    client = TestClient(app)
    request = {"fen": PIN_FEN, "depth": 8, "threads": 1, "llm": False}
    analyze = client.post("/analyze", json={**request, "prompt": "Why not Nxe5?"})
    assert analyze.status_code == 200, analyze.text
    answer = analyze.json()["llm_answer"]
    assert "Nxe5" in answer and "Bxd1" in answer and "pinned" in answer
    assert "captur" in answer and "queen on d1" in answer
    chat = client.post("/chat", json={**request,
        "question": "After Nxe5, what happens if Bxd1?",
        "engine_lines": [{"moves": ["Nxe5", "Qxa1#"], "score": {"mate": 1}}],
    })
    assert chat.status_code == 200, chat.text
    data = chat.json()
    assert "After 7.Nxe5" in data["answer"] and "7...Bxd1" in data["answer"]
    assert "Qxa1" not in data["answer"]
    line = next(line for line in data["hypothetical_lines"] if line["moves"][:2] == ["Nxe5", "Bxd1"])
    assert line["branch_ply"] == 2


def test_api_validates_bounds_and_handles_terminal_outcomes_without_engine(monkeypatch):
    monkeypatch.setenv("STOCKFISH_PATH", "missing-for-test")
    client = TestClient(app)
    assert client.post("/analyze", json={"depth": 999}).status_code == 422
    assert client.post("/eval", json={"fen": "8/8/8/8/8/8/8/8 w - - 0 1"}).status_code == 400
    assert client.post("/analyze", json={"moves": ["--"]}).status_code == 400
    assert client.post("/eval", json={}).status_code == 503
    mate = chess.Board(MATE_FEN)
    mate.push_san("Rh5#")
    for fen, winner in [(mate.fen(), 1), (mate.mirror().fen(), -1)]:
        data = client.post("/eval", json={"fen": fen}).json()
        assert data["game_over"]
        assert data["stockfish"]["score"] == {"mate": 0, "mate_winner": winner}
        result = client.post("/analyze", json={"fen": fen}).json()
        assert not result["engine_lines"] and "Checkmate" in result["llm_answer"]


def test_attention_weights_follow_the_black_to_move_mirror():
    pytest.importorskip("torch")
    white = chess.Board(PIN_FEN)
    black = white.mirror()
    w = ct.attention_report_json(white, white.parse_san("Nxe5"))
    b = ct.attention_report_json(black, black.parse_san("Nxe4"))
    assert w["value"] == pytest.approx(b["value"])
    for sq in chess.SQUARES:
        square = chess.square_name(sq)
        mirror = chess.square_name(chess.square_mirror(sq))
        assert w["move_saliency_full"][square] == pytest.approx(b["move_saliency_full"][mirror])
    for edge, mirrored in zip(w["relations"], b["relations"]):
        a, z = map(chess.parse_square, [edge["from"], edge["to"]])
        assert mirrored["from"] == chess.square_name(chess.square_mirror(a))
        assert mirrored["to"] == chess.square_name(chess.square_mirror(z))
        assert mirrored["weight"] == pytest.approx(edge["weight"])


def test_coach_prompt_includes_weighted_board_graph(monkeypatch):
    pytest.importorskip("torch")
    def assert_grounded(prompt, model):
        assert "Neural attention for square tokens of Nxe5" in prompt
        assert "relations ranked by neural attention" in prompt
        assert "(attention " in prompt
        assert "7...Bxd1 captures the White queen on d1" in prompt
        return "[2,1]"

    monkeypatch.setattr(ct, "hf_generate", assert_grounded)
    asked = ct.LineResult("What if Nxe5?", ["Nxe5", "Bxd1"], {"cp": -350}, [], "hypothetical")
    best = ct.LineResult("engine_1", ["h3"], {"cp": -50}, [], "engine")
    answer, error = ct.explain(chess.Board(PIN_FEN), "Why not Nxe5?", [best], [asked])
    assert "Bxd1 captures the White queen on d1" in answer and error is None
    assert answer.index("Bxd1 captures") < answer.index("Nxe5 captures")
