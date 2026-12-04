# Teacher refactor verification

Baseline: `origin/main` at `900895342dacd913f760bf07c4676d9f274dbffd`, fast-forwarded and checked against the remote. The shipped v5 checkpoint and training shards were not changed.

| Requirement | Artifact and verification |
|---|---|
| Fix observed errors | `test_teacher_integration.py` reproduced seven failures before the fixes: invalid board, null move, SAN/move numbering, score/PV mismatch, mate sign, missing Windows attention, and failure to explain the asked variation. The final suite also checks terminal outcomes, HTTP bounds, and ignoring client-supplied engine facts. |
| Clean up the coach | `chess_teacher.py` went from 2,969 to 643 lines. CLI, analysis, and chat now use the same replay and evidence selection. No second search at a PV's end and no LLM repair or candidate-generation loop. |
| Improve the lesson | Each asked branch has the score and PV from the same restricted Stockfish search. Replaying `Nxe5 ...Bxd1` exposes the loss of the queen; replaying `Nd7+ ...Ka8 Nb6+` shows the double check and fork. A position in mate includes the actual blocked or covered king squares. The preview steps through these positions without changing the board used by chat. |
| Keep the attention graph | Real v5 checkpoint loaded in-process on Windows. Tests verify that weighted links are geometric attacks/defences, move attention follows the requested move, Black's coordinates mirror correctly, and the graph reaches the coach prompt. Both full 64-square heatmaps and ranked links are visible in the browser. |
| Keep LLM-guided explanations | Early live free-text replies made false claims even with board evidence. The LLM now selects lesson cards; `test_explanations.py` rejects invented prose, invalid card IDs, and omitted refutations without any retry. A real Ollama Qwen3 0.6B CPU run accepted 6 of 8 selections; the mate and square-control questions hit the labeled fallback. All eight showed the checked facts. Real model calls used prompts captured from Stockfish + v5 analysis; the pin and its follow-up were also exercised directly end to end. Hugging Face transport was tested with a stub, not a live account. |

## Checks run on Windows

- `python -m pytest`: **41 passed**. Statement coverage: **86%** combined for `chess_teacher`, `api`, `alphazero.attention_explain`, and `alphazero.model`. The legacy concept suite ran too; it is not included in that coverage number.
- `python verify_explanations.py --fens <positions.json> --max 50 --depth 8`: **58 positions** (8 built-in and 50 from the separate local chess-intuition PGN sample), **174 engine lines, 57 branches, 1,687 legal plies**. Checks SAN, ply numbering, captures including en passant, checks, only replies, and line/branch structure. This is not a claim about the strength of the engine or model.
- `npm ci`, `npm run build`, and a Chrome browser smoke against the live Vite proxy and FastAPI: FEN load, analysis, next/previous/exit replay, requested-move saliency, graph links, follow-up variation, reset, illegal move attempt, and mobile overflow; no page exceptions. The browser run exercised offline LLM fallback.
- `python -m alphazero.explain_position --move e2e4`: real v5 checkpoint, 64 move weights and 12 weighted links. Two CPU training batches from an existing corpus shard passed; no replacement checkpoint was written or promoted.
- Changed Python files passed Ruff's undefined-name/syntax checks; `git diff --check` passed.

Local evidence from this run is under `D:/Caches/chess-teacher-qa/` (`llm-verified-cards.json`, `desktop.png`, `mobile.png`, `api-final.log`). Those artifacts are not part of the repository.
