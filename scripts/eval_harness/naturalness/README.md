# Naturalness eval

Measures whether MIST's replies read as natural replies from MIST, voice and typed, across
prompt and memory variants. A run drives the real conversation handler over an authored set;
a judge model scores blinded worksheets; the scorers turn the judged lines into sign tests and
verdicts. Nothing here writes to a live graph, vault or sidecar.

## Files

| File | What it does |
|------|--------------|
| `conversations.json` | The authored set (`naturalness-v1`): 80 voice turns and 41 typed turns, each turn's category, memory need, references and length band, and the judge rubric. Pinned by sha256 `b10aa65fe2ee8b66a2a7c1ec7bac4b155b392edf64c26ec03c6640d2add44d0d`. |
| `runner.py` | Plays the set through `ConversationHandler.stream_turn` over copies of the vault and the sidecar, and writes `turns.jsonl`, `summary.json` and `meta.json`. |
| `markers.py` | The forced-reply markers (narration, on-screen talk in voice, meta-AI talk, architecture words, markdown in voice, over-length, closing offer, stock opener, emoji, a tool call on a no-tool turn), plus the vocative and Irish-phrase counts, which are reported but are not forced. |
| `worksheet.py` | Blinded rubric worksheets and their key. |
| `pairs.py` | Forced-choice pair worksheets (X or Y, no tie) and their key. |
| `owner_sheet.py` | A blinded sheet of key items for the owner to mark natural or not. |
| `score.py` | Rubric scores: per-variant rates, seed spread, each comparison's sign test and verdict, judge agreement, owner validity, instrument parity. |
| `recall.py` | The recall sub-eval: `sheet` writes blinded recall sheets and their key; `score` gives `used`, `missed` and `wrong` rates per arm and question kind (content, fact, recency), sign tests on `used` overall and per kind, and the recall rule inputs. |
| `memory.py` | The runner's memory arms: copies the fact index and the event store, builds the memory read path over the copies through `backend.factories.build_memory_read_path`, and attaches it when the handler has the seam. |
| `readonly_graph.py` | The `--graph-readonly` connection: every driver session opens in read access mode, and the write entry points raise `GraphWriteRefusedError`. |
| `score_pairs.py` | Pair scores: the second variant's win rate and sign test, and the decision for the two comparisons a pair decides. |

## Variants and arms

A variant is `<arm>#<seed>`, for example `voice-cand#0`. Arms start with `voice-` or `typed-`.
The arms in `worksheet.TWO_SEED_JUDGED` have seeds 0 and 1 judged, and seed 1 against seed 0
gives the seed spread that the verdict rules read. Every other arm has seed 0 judged.
`score.COMPARISONS` lists each judged comparison, its reference arm and its rule.

## Running

`python -m scripts.eval_harness.naturalness.runner --label <label> --vault <dir> --sidecar <db> --source-root <path> --out-dir <dir>`
plays every conversation on both channels; `--channel`, `--seeds` and `--conv` narrow it.
The vault and the sidecar are copied to a temporary directory first, and the sidecar copy's
absolute paths under `--source-root` are moved to the vault copy; a path outside it refuses the
run. The event store is off, the graph is a null graph that drops writes, and MIST's identity
comes from the vault copy's `seed/` documents. `--today YYYY-MM-DD` fixes the handler's clock;
`--dry-run` builds every prompt without calling the model and prints their sizes. A record holds
no text, path or heading of any vault note.

The memory arms take these flags; `meta.json` records each choice:

- `--memory-index <file> --event-store <file>`, given together or not at all: both are copied
  to the run's temporary directory, with their `-wal`, and the memory read path is built over
  the copies with no graph executor (so nothing refreshes the index), the sidecar copy, session
  origin `eval`, and the reranker loaded. The handler gets it through `attach_memory_read_path`
  when it has that seam (`memory: "attached"`); otherwise the path is built and closed unused
  (`"built, not attached"`). An image with no `build_memory_read_path` runs without the fetch
  (`"unavailable"`). The read path is closed at the end of every run, failed runs included.
- `--memory-deadline-ms N` (default 2000), `--memory-budget N` and `--memory-select-k K` set
  the fetch's deadline, block budget and selection count (`voice-cand-k` is 250 and 4).
- `--memory off` builds no read path and turns the vault auto-inject off (`voice-cand-n`).
- `--profile off` removes the user profile from the vault copy, never from `--vault`, so the
  prefix carries none and the read path gets `profile_path=None` (`voice-cand-u`).
- `--graph-readonly` answers the knowledge tools from the graph the `NEO4J_*` environment names,
  in place of the null graph. Every session opens in read access mode and a write raises; the
  eval isolation check still runs first.

## Judging flow

1. Write the worksheets:
   `python -m scripts.eval_harness.naturalness.worksheet --run-dir <run> [...] --out-dir <dir> --key-out <key.json>`.
   Within each conversation the labels `r1, r2, ...` are shuffled by a fixed hash of the
   conversation id, so a rerun gives the same key. The key is a separate file; the sheets
   name no arm.
2. The judge returns one line per item: `<conv> <turn> r<k>` and eight integers 1-5 in the
   rubric's order, `overall` last.
3. Score:
   `python -m scripts.eval_harness.naturalness.score --key <key.json> --judgements <lines> [--judgements-b <lines>] [--owner <lines>] [--run-dir <run> ...] --out <score.json>`.
4. For the two comparisons decided by a forced choice (`score.DECIDED_BY_PAIR`), write pair
   sheets with `pairs`, collect lines `<conv> <turn> p<k> X|Y`, and score them with
   `score_pairs`.
5. For the owner check, write `owner_sheet` from the score key and pass the owner's
   `<conv> <turn> r<k> yes|no` lines to `score --owner`.

Recall: run `runner --recall <file.jsonl>` (rows `{qid, question, reference}`; an `f` qid is a
fact question, a `d` qid a recency question, any other content; a row's optional `kind` must
agree with its qid, and a fact row may name its fact's ref as `source`), write sheets with `recall sheet --recall <file> --run-dir
<run> --out-dir <dir> --key-out <key.json>`, collect lines `<qid> r<k> used|missed|wrong`, and
score them with `recall score --key <key.json> --judgements <lines> --out <score.json>`.
G6 reads `voice-after` against `voice-main` overall and on fact questions: each half holds
unless the control's win has p <= 0.2, and `g6_holds` needs both.

A turn is natural when its `overall` is 4 or 5. Each comparison is a paired, one-sided sign test
on `overall`, with ties dropped: `p_arm_better` is P(X >= arm wins) for X ~ Binomial(n, 1/2).

## Exit codes

- 0: done.
- 1: the scorers wrote their output, but some key items have no judgement.
- 2: bad input: a line that does not parse, an item outside the key, a variant found in two
  run directories, or an unreadable file.
