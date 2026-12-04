# Chess Teacher

Ask about a position, compare a move with Stockfish's recommendation, and replay the reply on the board. The coach uses two different sources of evidence:

- **Stockfish + legal replay:** a single search at the point where a move is proposed supplies both its evaluation and continuation. The coach sees who plays each move, captures, checks, only replies, and material changes. Scores are from the side to move at the original board; a branch's mate distance starts at the branch.
- **Attention-weighted board graph:** the v5 policy/value checkpoint weights the current board's attack and defense edges. This puts relevant relationships in the LLM prompt and powers the optional heatmap. Attention is a hint about what to look at, not proof of a tactic or an explanation of Stockfish's search. Geometric control does not imply a legal capture.

The LLM builds the lesson by choosing and ordering short evidence cards, not by inventing chess claims in free text. The server always gives the direct answer and requires the requested move and its immediate capture reply when present. If the model is offline or its selection is invalid, the teacher labels the fallback and shows the legal replay.

## Run locally

Use Python 3.10+ and Node.js 18+ (`npm ci` uses the npm lockfile). Install [Stockfish](https://stockfishchess.org/download/) on `PATH`, or set `STOCKFISH_PATH` to the executable. The app also recognizes `stockfish/stockfish-windows-x86-64-avx2.exe` in the checkout.

```sh
python -m pip install -r requirements.txt
# Optional but needed for the attention graph, heatmap, and AlphaZero value bar:
python -m pip install numpy "torch>=2.6"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8001
```

In a second terminal:

```sh
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Click **Show attention heatmap** to inspect the graph. Click a line in **Replay a line**, then step forward or back; this doesn't change the original board or the position used for follow-up questions.

For the LLM, set `HF_TOKEN` for the Hugging Face router (the default), or configure Ollama before starting the API:

```sh
ollama pull qwen3:1.7b
# With Ollama running locally:
export CHESS_TEACHER_LLM=ollama CHESS_TEACHER_MODEL=qwen3:1.7b
python -m uvicorn api.app:app --host 127.0.0.1 --port 8001
```

In PowerShell, use `$env:CHESS_TEACHER_LLM = "ollama"` and `$env:CHESS_TEACHER_MODEL = "qwen3:1.7b"` in place of `export`. For a low-memory CPU smoke test, use a custom Ollama model `FROM qwen3:0.6b` with `PARAMETER num_gpu 0`, `PARAMETER num_ctx 2048`, and `PARAMETER num_batch 64`. `OLLAMA_HOST` defaults to `http://127.0.0.1:11434`. `CHESS_TEACHER_CHECKPOINT` can opt into another local checkpoint; otherwise the app uses `alphazero/checkpoints_v5/best.pt`. Set `CHESS_TEACHER_ATTENTION=0` for Stockfish-only evidence. The API and Vite proxy are intended for local development.

## Try and verify

```sh
python chess_teacher.py --moves e4 e5 Nf3 --prompt 'What should Black play?' --llm none
python -m alphazero.explain_position --move e2e4
python -m pip install pytest httpx
python -m pytest
python verify_explanations.py --depth 8
# Optional larger replay audit, with a PGN or JSON list of FENs:
python verify_explanations.py --pgn /path/to/games.pgn --max 100 --depth 8
```

See [`docs/verification.md`](docs/verification.md) for test coverage and the live coach checks.

To see a line where the reply matters, try FEN `rn1qkb1r/ppp2ppp/3pp3/4n3/2B1P1b1/2NP1N2/PPPB1PPP/R2QK2R w KQkq - 0 7` and ask **Why not Nxe5?**. Replay `Nxe5 ...Bxd1` to see the relative pin. Try **After Nxe5, what happens if Bxd1?** as a follow-up.

## AlphaZero experiments

This checkout keeps the v5 weights; no new strength claim is made. See [`alphazero/PLAN.md`](alphazero/PLAN.md) for historical distillation, self-play, and limited-Stockfish match results. For portable training, run scripts from `alphazero/` and pass the real corpus directories as `--data-dir data_div,data_hq`. The historical `data_v5/` entries are machine-specific symlinks, not another copy of the data. Put new experiment outputs in a separate directory so the shipped checkpoint stays unchanged.

Stockfish is maintained by [the Stockfish developers](https://github.com/official-stockfish/Stockfish) and licensed GPL-3.0. The neural-attention idea was inspired by [HEX-RL](https://arxiv.org/abs/2112.08907).
