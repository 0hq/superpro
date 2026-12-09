# superpro

Single-file, zero-dependency Python harness for multi-model deep reasoning across Claude (`claude-fable-5-2`), GPT (`gpt-6.2-astra`), and Gemini (`gemini-4-carbon`) with max reasoning effort, native web search, thread-level KV caching, crash-safe resume, and full run archival.

## Modes

- **`council`** *(default)* — 6 parallel drafts (2 per family: raw + deep) -> 3 per-family cross-review distillations -> 2 cached final answers -> diff & unused-ideas note.
- **`sweep`** — plans 6–8 distinct search leads -> Wave 1 parallel multi-family investigators -> plans Wave 2 follow-ups -> Wave 2 -> final synthesis.
- **`crucible`** — single committed draft -> 2 parallel adversarial attacks (evidence/facts + framing/assumptions) -> author rewrite on cached thread -> surviving-objections retest.
- **`relay`** — sequential full rewrites across all 3 families passing an `OPEN QUESTION:` baton -> original author finalizes & restores strong cuts -> evolution note.

## Setup

Requires Python 3.10+. No third-party packages.

**Option A — API keys:** put keys in `.env` or your environment:

```bash
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
```

**Option B — Local subscriptions (`--sub`):** uses your logged-in `claude`, `codex`, and `agy` CLIs instead of API keys (API key env vars are stripped from subprocesses).

## Usage

```bash
# Preview token/cost estimate without running
python3 superpro.py --dry-run "Your prompt"

# Run default council mode (API keys)
python3 superpro.py "Your prompt"

# Run on local CLI subscriptions ($0 API)
python3 superpro.py --sub "Your prompt"

# Choose an architecture
python3 superpro.py -m sweep "Your prompt"
python3 superpro.py -m crucible "Your prompt"
python3 superpro.py -m relay "Your prompt"

# Resume an interrupted or partially failed run
python3 superpro.py --resume latest
python3 superpro.py --resume superpro_runs/<run_dir>
```

Common flags:
- `--flagships fable,astra,carbon` — model pool (`fable`, `astra`, `carbon`, `opus`, `sol`, `terra`, `flash`)
- `--final fable,astra` — 1–2 final synthesizers for `council` / `sweep`
- `--runs 2` — Stage 1 runs per flagship in `council`
- `--quick` — skip Stage 2 (`council`) or Wave 2 (`sweep`)
- `--no-search` / `--max-searches N` — disable or cap web searches (default: uncapped)
- `-f prompt.txt` — read prompt from file (or pipe via stdin)
- `-y` — skip launch confirmation

## Saved Artifacts

Every call is checkpointed immediately under `superpro_runs/<mode>_<timestamp>_<pid>/`:

- `run.json` — prompt, flags, mode, and backend
- `events.jsonl` — append-only log of every call (timestamps, inputs, outputs, usage, serialized thread state for `--resume`)
- `calls/*.md` — individual transcript per call (system prompt, exact input, output/error, sources)
- `report.md` / `report.json` — final formatted report and full JSON archive (`progress.md` is updated live while running)
- `superpro_runs/history.jsonl` — one-line index of all completed runs
