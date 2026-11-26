# Assignment 1 – Detecting Scientific Conflicts with Prompting

Runs two prompting strategies (zero-shot, structured comparison) on three paper pairs with a Groq-hosted LLM (`openai/gpt-oss-20b`) and saves each answer as JSON.

- `Akkad_pair*/`: abstracts, gold label JSON, and PDFs for each pair
- `strategy 1_zero-shot.txt`, `strategy 2_structured comparison.txt`: prompt templates
- `run_prompts.py`: runs 3 pairs × 2 strategies
- `outputs/`: one JSON per pair and strategy

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
python run_prompts.py            # add --dry-run to only print the prompts
```

Requests use `temperature=0` and `seed=42`, so reruns should closely reproduce `outputs/`.
