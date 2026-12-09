# superpro

Zero-dependency Python harness for multi-model deep reasoning across Claude, GPT, and Gemini with web search, KV thread caching, crash-safe resume, and full run logging.

## Modes (`-m`)

- `council` *(default)*: 6 parallel drafts (2x each family) -> 3 cross-family distillations -> 2 cached finals -> diff note
- `sweep`: plan leads -> Wave 1 parallel search -> plan follow-ups -> Wave 2 -> final synthesis
- `crucible`: draft -> 2 parallel adversarial attacks -> cached rewrite -> retest
- `relay`: sequential full rewrites across all 3 families (`OPEN QUESTION:` baton) -> author final -> evolution note

## Run

Requires Python 3.10+. Set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` (or `.env`), or pass `--sub` to use your local `claude`, `codex`, and `agy` CLI subscriptions (`$0` API).

```bash
python3 superpro.py --dry-run "prompt"   # cost estimate only
python3 superpro.py "prompt"             # API keys
python3 superpro.py --sub "prompt"       # local CLI subscriptions
python3 superpro.py -m sweep "prompt"    # council | sweep | crucible | relay
python3 superpro.py --resume latest      # resume interrupted/failed run
```

Runs archive everything (inputs, system prompts, outputs, usage, `report.md`, `report.json`, `events.jsonl`, `calls/*.md`) under `superpro_runs/`. Run `python3 superpro.py -h` for flags.
