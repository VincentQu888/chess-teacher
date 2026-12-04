import { useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import wP from "./assets/pieces/wP.svg";
import wN from "./assets/pieces/wN.svg";
import wB from "./assets/pieces/wB.svg";
import wR from "./assets/pieces/wR.svg";
import wQ from "./assets/pieces/wQ.svg";
import wK from "./assets/pieces/wK.svg";
import bP from "./assets/pieces/bP.svg";
import bN from "./assets/pieces/bN.svg";
import bB from "./assets/pieces/bB.svg";
import bR from "./assets/pieces/bR.svg";
import bQ from "./assets/pieces/bQ.svg";
import bK from "./assets/pieces/bK.svg";

const DEFAULT_FEN =
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const DEFAULT_PROMPT = "";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"];

const PIECE_IMAGES = {
  P: wP,
  N: wN,
  B: wB,
  R: wR,
  Q: wQ,
  K: wK,
  p: bP,
  n: bN,
  b: bB,
  r: bR,
  q: bQ,
  k: bK,
};

function parseFen(fen) {
  if (!fen) return Array.from({ length: 8 }, () => Array(8).fill(""));
  const boardPart = fen.split(" ")[0];
  const rows = boardPart.split("/");
  if (rows.length !== 8) {
    return Array.from({ length: 8 }, () => Array(8).fill(""));
  }

  return rows.map((row) => {
    const cells = [];
    for (const char of row) {
      if (/[1-8]/.test(char)) {
        const count = Number(char);
        for (let i = 0; i < count; i += 1) {
          cells.push("");
        }
      } else {
        cells.push(char);
      }
    }
    while (cells.length < 8) {
      cells.push("");
    }
    return cells.slice(0, 8);
  });
}

function pawnCountError(fen) {
  if (!fen) return "";
  const boardPart = fen.split(" ")[0] || "";
  let whitePawns = 0;
  let blackPawns = 0;
  for (const char of boardPart) {
    if (char === "P") whitePawns += 1;
    if (char === "p") blackPawns += 1;
  }
  if (whitePawns > 8 || blackPawns > 8) {
    return `Too many pawns (${whitePawns} white, ${blackPawns} black). Max 8 per side.`;
  }
  return "";
}

// Eval-bar helpers. Both evals are stored from White's perspective so a single
// bottom-up fill represents White's share of the bar.
function stockfishWhitePct(score) {
  if (!score) return 50;
  if (score.mate != null) return (score.mate || score.mate_winner) > 0 ? 100 : 0;
  // Logistic squash of centipawns -> a smooth, lichess-like bar.
  return 100 / (1 + Math.exp(-(score.cp || 0) / 350));
}

function alphazeroWhitePct(valueWhite) {
  if (valueWhite == null) return 50;
  return ((valueWhite + 1) / 2) * 100;
}

function formatSf(score) {
  if (!score) return "\u2013";
  if (score.mate != null) return ((score.mate || score.mate_winner) > 0 ? "M" : "-M") + Math.abs(score.mate);
  const p = (score.cp || 0) / 100;
  return (p >= 0 ? "+" : "") + p.toFixed(1);
}

function formatAz(valueWhite) {
  if (valueWhite == null) return "\u2013";
  return (valueWhite >= 0 ? "+" : "") + valueWhite.toFixed(2);
}

function squareCenter(square) {
  const fileIndex = FILES.indexOf(square[0]);
  const rankIndex = 8 - Number(square[1]);
  return {
    x: (fileIndex + 0.5) * 12.5,
    y: (rankIndex + 0.5) * 12.5,
  };
}

async function requestApi(path, body, signal) {
  const response = await fetch(`/api/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : detail?.[0]?.msg || `Request failed (${response.status})`);
  }
  return data;
}

export default function App() {
  const gameRef = useRef(new Chess(DEFAULT_FEN));
  const pending = useRef({});
  const [gameFen, setGameFen] = useState(gameRef.current.fen());
  const [fenInput, setFenInput] = useState(DEFAULT_FEN);
  const [fenError, setFenError] = useState("");
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [result, setResult] = useState(null);
  const [preview, setPreview] = useState(null);
  const [chatLines, setChatLines] = useState([]);
  const [liveEval, setLiveEval] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [chatMessages, setChatMessages] = useState([]);
  const [followUp, setFollowUp] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState("");
  const [activeSquare, setActiveSquare] = useState(null);
  const [legalTargets, setLegalTargets] = useState([]);
  const [dragFrom, setDragFrom] = useState(null);
  const [arrows, setArrows] = useState([]);
  const [arrowStart, setArrowStart] = useState(null);
  const [arrowPreview, setArrowPreview] = useState(null);
  const [highlights, setHighlights] = useState([]);
  const [showSaliency, setShowSaliency] = useState(false);
  const [saliencyState, setSaliencyState] = useState(null);
  const [saliencyMode, setSaliencyMode] = useState("value");

  const boardFen = preview?.positions[preview.ply] ?? gameFen;
  const focus = preview ? preview.moves[preview.ply] :
    (result?.candidate_lines?.[0] ?? result?.engine_lines?.[0])?.moves[0];
  const board = useMemo(() => parseFen(boardFen), [boardFen]);
  const evalData = liveEval?.fen === boardFen ? liveEval : null;
  const heatmap = saliencyState?.fen === boardFen && saliencyState.focus === focus ? saliencyState : null;
  const saliency = showSaliency ? heatmap?.data : null;
  const salMap = saliencyMode === "value" ? saliency?.value_saliency : saliency?.move_saliency;

  useEffect(() => {
    if (!showSaliency) return;
    const ctrl = new AbortController();
    requestApi("saliency", { fen: boardFen, move: focus }, ctrl.signal)
      .then((data) => { if (!ctrl.signal.aborted) setSaliencyState({ fen: boardFen, focus, data }); })
      .catch((err) => { if (!ctrl.signal.aborted) setSaliencyState({ fen: boardFen, focus, error: err.message }); });
    return () => ctrl.abort();
  }, [showSaliency, boardFen, focus]);

  useEffect(() => {
    const ctrl = new AbortController();
    const id = setTimeout(() => {
      requestApi("eval", { fen: boardFen }, ctrl.signal)
        .then((data) => { if (!ctrl.signal.aborted) setLiveEval(data); })
        .catch(() => { if (!ctrl.signal.aborted) setLiveEval(null); });
    }, 200);
    return () => {
      ctrl.abort();
      clearTimeout(id);
    };
  }, [boardFen]);

  const clearAnalysis = () => {
    Object.values(pending.current).forEach((ctrl) => ctrl.abort());
    pending.current = {};
    setResult(null);
    setPreview(null);
    setChatLines([]);
    setChatMessages([]);
    setFollowUp("");
    setLoading(false);
    setChatLoading(false);
    setError("");
    setChatError("");
  };

  const syncBoard = (game) => {
    clearAnalysis();
    clearAnnotations();
    gameRef.current = game;
    const fen = game.fen();
    setGameFen(fen);
    setFenInput(fen);
    setFenError("");
    setActiveSquare(null);
    setLegalTargets([]);
    setDragFrom(null);
  };

  const syncFen = (nextFen) => {
    const trimmedFen = nextFen.trim();
    try {
      const nextGame = new Chess();
      nextGame.load(trimmedFen);

      const pawnError = pawnCountError(trimmedFen);
      if (pawnError) {
        setFenError(pawnError);
        return false;
      }

      syncBoard(nextGame);
      return true;
    } catch (err) {
      setFenError("Invalid FEN");
      return false;
    }
  };

  const setTargetsForSquare = (square) => {
    const moves = gameRef.current.moves({ square, verbose: true });
    setLegalTargets(moves.map((move) => move.to));
  };

  const attemptMove = (from, to) => {
    const game = gameRef.current;
    const move = game.moves({ square: from, verbose: true })
      .find((m) => m.to === to && (!m.promotion || m.promotion === "q"));
    if (!move) return false;
    game.move(move.san);
    syncBoard(game);
    return true;
  };

  const handleSquareClick = (square) => {
    if (preview) return;
    const piece = gameRef.current.get(square);
    if (activeSquare) {
      if (square === activeSquare) {
        setActiveSquare(null);
        setLegalTargets([]);
        return;
      }
      if (attemptMove(activeSquare, square)) {
        return;
      }
    }
    if (piece && piece.color === gameRef.current.turn()) {
      setActiveSquare(square);
      setTargetsForSquare(square);
    } else {
      setActiveSquare(null);
      setLegalTargets([]);
    }
  };

  const handleDragStart = (event, square) => {
    const piece = gameRef.current.get(square);
    if (!piece || piece.color !== gameRef.current.turn()) {
      event.preventDefault();
      return;
    }
    setDragFrom(square);
  };

  const handleDrop = (event, square) => {
    event.preventDefault();
    if (!dragFrom || preview) return;
    attemptMove(dragFrom, square);
    setDragFrom(null);
  };

  const clearAnnotations = () => {
    setArrows([]);
    setHighlights([]);
    setArrowStart(null);
    setArrowPreview(null);
  };

  const handleSquareMouseDown = (event, square) => {
    if (event.button === 0) {
      // Left mousedown: chess.com-style clear of arrows + red highlights.
      // Runs before onClick / dragstart so move logic and selection still work.
      clearAnnotations();
      return;
    }
    if (event.button === 2) {
      event.preventDefault();
      setArrowStart(square);
      setArrowPreview(null);
    }
  };

  const handleArrowEnd = (event, square) => {
    if (event.button !== 2) {
      return;
    }
    event.preventDefault();
    if (!arrowStart) {
      setArrowPreview(null);
      return;
    }
    if (arrowStart === square) {
      // Right-click without drag → toggle red highlight on this square.
      setHighlights((prev) =>
        prev.includes(square)
          ? prev.filter((s) => s !== square)
          : [...prev, square]
      );
    } else {
      // Right-drag → toggle arrow from arrowStart to square.
      setArrows((prev) => {
        const exists = prev.some(
          (arrow) => arrow.from === arrowStart && arrow.to === square
        );
        if (exists) {
          return prev.filter(
            (arrow) => !(arrow.from === arrowStart && arrow.to === square)
          );
        }
        return [...prev, { from: arrowStart, to: square }];
      });
    }
    setArrowStart(null);
    setArrowPreview(null);
  };

  const handleArrowHover = (event, square) => {
    if (!arrowStart || (event.buttons & 2) === 0) {
      return;
    }
    if (arrowStart === square) {
      setArrowPreview(null);
      return;
    }
    setArrowPreview({ from: arrowStart, to: square });
  };

  const resetToStart = () => syncBoard(new Chess());

  const undoMove = () => {
    if (!preview && gameRef.current.undo()) syncBoard(gameRef.current);
  };

  const reviewLine = (line) => {
    try {
      const game = new Chess(result.fen);
      const positions = [game.fen()];
      for (const san of line.moves) {
        game.move(san, { strict: true });
        positions.push(game.fen());
      }
      clearAnnotations();
      setActiveSquare(null);
      setLegalTargets([]);
      setPreview({ moves: line.moves, positions, ply: 0 });
    } catch {
      setError("This variation cannot be replayed from the analyzed position.");
    }
  };

  const handleRun = async () => {
    const fen = fenInput.trim();
    if (fen && fen !== gameRef.current.fen() && !syncFen(fen)) return;
    clearAnalysis();
    const ctrl = new AbortController();
    pending.current.analyze = ctrl;
    setLoading(true);
    try {
      const data = await requestApi("analyze", { fen: gameRef.current.fen(), prompt }, ctrl.signal);
      if (ctrl.signal.aborted) return;
      setResult(data);
      setChatMessages([
        ...(prompt.trim() ? [{ role: "user", content: prompt.trim() }] : []),
        { role: "assistant", content: data.llm_answer },
      ]);
    } catch (err) {
      if (!ctrl.signal.aborted) setError(err.message);
    } finally {
      if (!ctrl.signal.aborted) setLoading(false);
    }
  };

  const handleFollowUp = async () => {
    const question = followUp.trim();
    if (!result || !question || chatLoading) return;
    const ctrl = new AbortController();
    pending.current.chat = ctrl;
    setChatLoading(true);
    setChatError("");
    try {
      const data = await requestApi("chat", { fen: result.fen, question, history: chatMessages.slice(-10) }, ctrl.signal);
      if (ctrl.signal.aborted) return;
      setChatMessages((prev) => [
        ...prev,
        { role: "user", content: question },
        { role: "assistant", content: data.answer },
      ]);
      setChatLines(data.hypothetical_lines);
      setFollowUp("");
      setChatError(data.error || "");
    } catch (err) {
      if (!ctrl.signal.aborted) setChatError(err.message);
    } finally {
      if (!ctrl.signal.aborted) setChatLoading(false);
    }
  };

  return (
    <div className="page">
      <header className="hero">
        <div>
          <p className="eyebrow">Chess Teacher</p>
          <h1>Explain the best move with engine-backed clarity.</h1>
          <p className="subhead">
            Feed a position, ask a question, and get a visual breakdown of engine
            lines and a concise explanation.
          </p>
        </div>
        <div className="hero-card">
          <div className="label">Active Question</div>
          <div className="hero-prompt">{prompt || "Your prompt"}</div>
          <div className="hero-meta">
            <span>{preview ? "Variation preview" : gameFen === DEFAULT_FEN ? "Start position" : "Custom FEN"}</span>
            {evalData?.stockfish && (
              <span>SF {formatSf(evalData.stockfish.score)}</span>
            )}
            {evalData?.alphazero && (
              <span>AZ {formatAz(evalData.alphazero.value_white)}</span>
            )}
          </div>
        </div>
      </header>

      <main className="layout">
        <section className="panel">
          <div className="panel-header">
            <h2>Position</h2>
            <p>Paste a FEN or play on the board, then run analysis.</p>
          </div>

          <div className="board-and-eval">
          <div className="eval-bars">
            <div
              className="eval-bar"
              title={`Stockfish (White POV): ${formatSf(evalData?.stockfish?.score)}`}
            >
              <div
                className="eval-fill"
                style={{ height: `${stockfishWhitePct(evalData?.stockfish?.score)}%` }}
              />
              <span className="eval-tag">SF</span>
              <span className="eval-num">{formatSf(evalData?.stockfish?.score)}</span>
            </div>
            <div
              className="eval-bar"
              title={`AlphaZero value (White POV): ${formatAz(evalData?.alphazero?.value_white)}`}
            >
              <div
                className="eval-fill"
                style={{ height: `${alphazeroWhitePct(evalData?.alphazero?.value_white)}%` }}
              />
              <span className="eval-tag">AZ</span>
              <span className="eval-num">{formatAz(evalData?.alphazero?.value_white)}</span>
            </div>
          </div>
          <div
            className="board-wrapper"
            onContextMenu={(event) => event.preventDefault()}
          >
            <svg className="arrow-layer" viewBox="0 0 100 100">
              <defs>
                <marker
                  id="arrowhead"
                  markerWidth="4"
                  markerHeight="4"
                  refX="3.2"
                  refY="2"
                  orient="auto"
                >
                  <polygon points="0 0, 4 2, 0 4" fill="#2b211b" />
                </marker>
              </defs>
              {arrows.map((arrow) => {
                const start = squareCenter(arrow.from);
                const end = squareCenter(arrow.to);
                return (
                  <line
                    key={`${arrow.from}-${arrow.to}`}
                    x1={start.x}
                    y1={start.y}
                    x2={end.x}
                    y2={end.y}
                    stroke="#2b211b"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    markerEnd="url(#arrowhead)"
                  />
                );
              })}
              {arrowPreview && (
                <line
                  x1={squareCenter(arrowPreview.from).x}
                  y1={squareCenter(arrowPreview.from).y}
                  x2={squareCenter(arrowPreview.to).x}
                  y2={squareCenter(arrowPreview.to).y}
                  stroke="#2b211b"
                  strokeWidth="1.2"
                  strokeLinecap="round"
                  strokeOpacity="0.45"
                  markerEnd="url(#arrowhead)"
                />
              )}
            </svg>
            <div className="board">
              {board.map((row, rIdx) =>
                row.map((piece, cIdx) => {
                  const square = `${FILES[cIdx]}${RANKS[rIdx]}`;
                  const light = (rIdx + cIdx) % 2 === 0;
                  const isActive = square === activeSquare;
                  const isTarget = legalTargets.includes(square);
                  const isHighlighted = highlights.includes(square);
                  const salWeight = salMap?.[square] || 0;
                  const pieceSrc = piece ? PIECE_IMAGES[piece] : null;
                  const pieceObj = !preview && piece ? gameRef.current.get(square) : null;
                  const isDraggable =
                    pieceObj && pieceObj.color === gameRef.current.turn();

                  return (
                    <div
                      key={`${rIdx}-${cIdx}`}
                      className={`square ${light ? "light" : "dark"} ${
                        isActive ? "active" : ""
                      } ${isTarget ? "target" : ""} ${
                        isHighlighted ? "highlight" : ""
                      }`}
                      onClick={() => handleSquareClick(square)}
                      onDragOver={(event) => event.preventDefault()}
                      onDrop={(event) => handleDrop(event, square)}
                      onMouseDown={(event) => handleSquareMouseDown(event, square)}
                      onMouseUp={(event) => handleArrowEnd(event, square)}
                      onMouseEnter={(event) => handleArrowHover(event, square)}
                    >
                      {salWeight > 0.05 && (
                        <div
                          className="saliency-overlay"
                          style={{
                            backgroundColor: `rgba(226,59,46,${(0.72 * salWeight).toFixed(3)})`,
                          }}
                        />
                      )}
                      {cIdx === 0 && (
                        <span className="coord coord-rank">{RANKS[rIdx]}</span>
                      )}
                      {rIdx === 7 && (
                        <span className="coord coord-file">{FILES[cIdx]}</span>
                      )}
                      {pieceSrc && (
                        <img
                          src={pieceSrc}
                          alt=""
                          className="piece-img"
                          draggable={isDraggable}
                          onDragStart={(event) =>
                            handleDragStart(event, square)
                          }
                          onDragEnd={() => setDragFrom(null)}
                        />
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
          </div>

          <div className="saliency-controls">
            <label className="toggle">
              <input
                type="checkbox"
                checked={showSaliency}
                onChange={(event) => setShowSaliency(event.target.checked)}
              />
              <span>
                Show attention heatmap
                {showSaliency && !heatmap ? " (loading…)" : ""}
                {saliency?.chosen_san && saliencyMode === "move"
                  ? ` — ${saliency.chosen_san}`
                  : ""}
              </span>
            </label>
            <span
              className="info-hint"
              tabIndex={0}
              role="note"
              aria-label="What the attention heatmap, policy/value, and SF vs AZ mean"
            >
              <span className="info-icon">i</span>
              <span className="info-tip" role="tooltip">
                <strong>Attention heatmap</strong>
                <p>
                  Highlights the squares the neural net&rsquo;s self-attention
                  weighted most while judging this position. Two views:
                </p>
                <ul>
                  <li>
                    <b>Value attention</b> &mdash; squares weighted by the
                    network&rsquo;s evaluation token.
                  </li>
                  <li>
                    <b>Move attention</b> &mdash; squares weighted by the origin and
                    destination of the selected move.
                  </li>
                </ul>
                <strong>Policy vs value</strong>
                <p>
                  <b>Policy</b> is the net&rsquo;s move preference &mdash; a
                  probability spread over legal moves (&ldquo;what to
                  play&rdquo;). <b>Value</b> is one score for the whole position
                  (&ldquo;who&rsquo;s winning&rdquo;, &minus;1&hellip;+1 from the
                  side to move). Attention highlights relationships to inspect;
                  it is not proof of what caused the evaluation or of a tactic.
                </p>
                <strong>Stockfish (SF) vs AlphaZero (AZ)</strong>
                <p>
                  <b>SF</b> is the classical search engine &mdash; extremely
                  strong, reports centipawns/mate. <b>AZ</b> is this project&rsquo;s
                  trained attention network. The eval bars show different scores, both from White&rsquo;s perspective.
                </p>
              </span>
            </span>
            {showSaliency && (
              <select aria-label="Attention heatmap mode" value={saliencyMode}
                onChange={(event) => setSaliencyMode(event.target.value)}>
                <option value="value">Value attention</option>
                <option value="move">Move attention</option>
              </select>
            )}
          </div>

          {showSaliency && heatmap?.error && <p className="muted" role="status">{heatmap.error}</p>}
          {saliency?.relations?.length > 0 && (
            <details className="attention-links">
              <summary>Attention-weighted board links</summary>
              <ul>
                {saliency.relations.slice(0, 6).map((edge) => (
                  <li key={`${edge.from}-${edge.to}`}>
                    {edge.subject} {edge.from} {edge.relation} {edge.object} {edge.to}
                    {` (${(100 * edge.weight).toFixed(1)}%)`}
                  </li>
                ))}
              </ul>
            </details>
          )}
          {preview && (
            <div className="replay-controls">
              <p role="status">Ply {preview.ply} of {preview.moves.length}
                {preview.ply ? ` — ${preview.moves[preview.ply - 1]}` : " — original position"}
              </p>
              <div className="button-row">
                <button className="ghost" disabled={preview.ply === 0}
                  onClick={() => setPreview((prev) => ({ ...prev, ply: prev.ply - 1 }))}>Previous ply</button>
                <button className="ghost" disabled={preview.ply === preview.moves.length}
                  onClick={() => setPreview((prev) => ({ ...prev, ply: prev.ply + 1 }))}>Next ply</button>
                <button className="ghost" onClick={() => setPreview(null)}>Exit replay</button>
              </div>
            </div>
          )}
          <div className="form">
            <label>
              FEN
              <textarea
                rows={3}
                value={fenInput}
                onChange={(event) => setFenInput(event.target.value)}
                placeholder="Paste a FEN string"
              />
            </label>
            <button
              type="button"
              className="ghost"
              onClick={() => syncFen(fenInput)}
            >
              Apply FEN to board
            </button>
            <div className="button-row">
              <button
                type="button"
                className="ghost"
                onClick={undoMove}
                disabled={!!preview || gameRef.current.history().length === 0}
                title="Take back the last move played on the board"
              >
                ↩ Undo move
              </button>
              <button type="button" className="ghost" onClick={resetToStart}>
                Reset to starting position
              </button>
            </div>
            {fenError && <div className="error">{fenError}</div>}
            <label>
              Prompt
              <input
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                maxLength={1200}
                placeholder="Why can't I play Nf3 here?"
              />
            </label>

            <button type="button" onClick={handleRun} disabled={loading}>
              {loading ? "Analyzing..." : "Run analysis"}
            </button>
            {error && <div className="error">{error}</div>}
          </div>
        </section>

        <section className="panel results">
          <div className="panel-header">
            <h2>Results</h2>
            <p>Engine lines and the LLM explanation.</p>
          </div>

          {!result && !loading && (
            <div className="empty">Run analysis to populate insights.</div>
          )}

          {result && (
            <div className="result-grid">
              <div className="result-card">
                <h3>Replay a line</h3>
                {!result.engine_lines.length && <p>No legal continuation.</p>}
                <ul>
                  {[...result.candidate_lines, ...chatLines, ...result.engine_lines].map((line, idx) => (
                    <li key={`${line.source}-${idx}`}>
                      <span className="tag">{line.formatted_score}</span>
                      <button type="button" className="ghost replay-line" onClick={() => reviewLine(line)}>
                        {line.source !== "engine" && `${line.label} `}{line.moves.join(" ")}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="result-card wide">
                <h3>Coach explanation</h3>
                <pre className="explanation">
                  {result.llm_answer || "No explanation yet."}
                </pre>
                {result.llm_error && (
                  <p className="muted">{result.llm_error}</p>
                )}
              </div>

              <div className="result-card wide chat">
                <h3>Coach chat</h3>
                {preview && <p className="muted">Follow-ups refer to the original analyzed position.</p>}
                <div className="chat-messages" aria-live="polite">
                  {chatMessages.length ? (
                    chatMessages.map((message, idx) => (
                      <div
                        key={`chat-${idx}`}
                        className={`chat-message ${message.role}`}
                      >
                        {message.content}
                      </div>
                    ))
                  ) : (
                    <div className="muted">Ask a follow-up question to begin.</div>
                  )}
                </div>
                <div className="chat-input-row">
                  <input
                    value={followUp}
                    onChange={(event) => setFollowUp(event.target.value)}
                    aria-label="Follow-up question"
                    maxLength={1200}
                    placeholder="Ask a follow-up question"
                  />
                  <button
                    type="button"
                    onClick={handleFollowUp}
                    disabled={!result || chatLoading || !followUp.trim()}
                  >
                    {chatLoading ? "Sending..." : "Send"}
                  </button>
                </div>
                {chatError && <p className="muted">{chatError}</p>}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
