```
superpro — zero-dep multi-model pro-mode harness (claude, gpt, gemini)
max reasoning + web search + kv thread caching + crash-safe resume + full logs

modes (-m):
  council   6 drafts (2x each) -> 3 cross-reviews -> cached final (fable) -> note
  sweep     plan leads -> wave 1 search -> plan gaps -> wave 2 -> synthesis
  crucible  draft -> 2 adversarial attacks -> cached rewrite -> retest
  relay     fable -> astra -> carbon full rewrites (open-question baton) -> final

usage:
  python3 superpro.py --dry-run "prompt"   # cost estimate only
  python3 superpro.py "prompt"             # api keys (.env / env)
  python3 superpro.py --sub "prompt"       # local claude / codex / agy subs ($0 api)
  python3 superpro.py -m sweep "prompt"    # council | sweep | crucible | relay
  python3 superpro.py --resume latest      # resume interrupted or failed run

keys (api mode): ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY
models:          --flagships / --final accept aliases or any claude/gpt/gemini/provider:slug
cost (api mode): ~$4-14 council/sweep, ~$2-6 crucible/relay (max reasoning + search; $0 api w/ --sub)
logs & outputs:  superpro_runs/<run>/{run.json,events.jsonl,calls/*.md,report.md,report.json}
flags:           python3 superpro.py -h
```
