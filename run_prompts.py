"""Run every prompting strategy on every paper pair with a Groq-hosted LLM.

For each (pair, strategy) the script fills the prompt template with the two
abstracts, asks the model for a JSON answer, and saves it to
outputs/<pair_id>__<strategy>.json.

Usage:
    export GROQ_API_KEY=...        # your own key from console.groq.com
    python run_prompts.py          # run all pairs x all strategies
    python run_prompts.py --dry-run   # only print the filled prompts, no API calls
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "outputs"

# Folder of each pair (abstracts + gold label JSON live there).
PAIR_DIRS = ["Akkad_pair1", "Akkad_pair 2", "Akkad_pair3"]

# Short name -> prompt template file.
STRATEGIES = {
    "zero_shot": "strategy 1_zero-shot.txt",
    "structured_comparison": "strategy 2_structured comparison.txt",
}

DEFAULT_MODEL = "openai/gpt-oss-20b"
REQUIRED_FIELDS = ("conflicting_claim", "conflict_type", "explanation")
CONFLICT_TYPES = {
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
}


def load_pair(pair_dir: Path) -> dict:
    gold_files = list(pair_dir.glob("*.json"))
    if len(gold_files) != 1:
        sys.exit(f"Expected exactly one gold-label JSON in {pair_dir}, found {len(gold_files)}")
    gold = json.loads(gold_files[0].read_text(encoding="utf-8"))
    return {
        "pair_id": gold["pair_id"],
        "gold": gold,
        "paper_a": (pair_dir / "Abstract_A.txt").read_text(encoding="utf-8").strip(),
        "paper_b": (pair_dir / "Abstract_B.txt").read_text(encoding="utf-8").strip(),
    }


def build_prompt(template: str, pair: dict) -> str:
    # str.replace, not str.format: the templates contain literal JSON braces.
    return template.replace("{paper_a}", pair["paper_a"]).replace("{paper_b}", pair["paper_b"])


def validate(answer: dict) -> list[str]:
    problems = [f"missing field '{f}'" for f in REQUIRED_FIELDS if not answer.get(f)]
    if answer.get("conflict_type") and answer["conflict_type"] not in CONFLICT_TYPES:
        problems.append(f"unknown conflict_type '{answer['conflict_type']}'")
    return problems


def ask_model(client, model: str, prompt: str, reasoning_effort: str, attempts: int = 2):
    """Return (parsed_json, raw_text). Retries once if the reply is not valid JSON."""
    raw = ""
    for attempt in range(1, attempts + 1):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            seed=42,
            reasoning_effort=reasoning_effort,
            response_format={"type": "json_object"},
            max_completion_tokens=4000,
        )
        raw = response.choices[0].message.content or ""
        try:
            return json.loads(raw), raw
        except json.JSONDecodeError:
            print(f"    reply was not valid JSON (attempt {attempt}/{attempts})")
    return None, raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Groq model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"],
                        help="reasoning effort for gpt-oss models (default: medium)")
    parser.add_argument("--dry-run", action="store_true", help="print the filled prompts without calling the API")
    args = parser.parse_args()

    pairs = [load_pair(ROOT / d) for d in PAIR_DIRS]
    templates = {name: (ROOT / f).read_text(encoding="utf-8") for name, f in STRATEGIES.items()}

    if args.dry_run:
        for pair in pairs:
            for name, template in templates.items():
                print(f"\n{'=' * 30} {pair['pair_id']} / {name} {'=' * 30}\n")
                print(build_prompt(template, pair))
        return

    import groq  # imported here so --dry-run works without the package installed

    client = groq.Groq()  # reads GROQ_API_KEY from the environment
    OUTPUT_DIR.mkdir(exist_ok=True)

    summary = []
    for pair in pairs:
        for name, template in templates.items():
            print(f"{pair['pair_id']} / {name} ...")
            try:
                answer, raw = ask_model(client, args.model, build_prompt(template, pair), args.reasoning_effort)
            except groq.AuthenticationError:
                sys.exit("Groq rejected the API key. Set GROQ_API_KEY to your own key.")
            except groq.RateLimitError:
                sys.exit("Groq rate limit hit. Wait a minute and run the script again.")
            except (groq.APIStatusError, groq.APIConnectionError) as err:
                print(f"    API error: {err}")
                answer, raw = None, ""

            problems = ["no valid JSON returned"] if answer is None else validate(answer)
            record = {
                "pair_id": pair["pair_id"],
                "strategy": name,
                "model": args.model,
                "output": {f: (answer or {}).get(f) for f in REQUIRED_FIELDS},
            }
            if answer and "comparison" in answer:
                record["comparison"] = answer["comparison"]
            if answer is None:
                record["raw_response"] = raw

            out_file = OUTPUT_DIR / f"{pair['pair_id']}__{name}.json"
            out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            predicted = record["output"]["conflict_type"]
            gold_type = pair["gold"]["conflict_type"]
            summary.append((pair["pair_id"], name, predicted, gold_type))
            if problems:
                print(f"    problems: {'; '.join(problems)}")

    print("\nConflict type vs. gold label:")
    print(f"{'pair':<14}{'strategy':<24}{'predicted':<30}{'gold':<30}match")
    for pair_id, name, predicted, gold_type in summary:
        print(f"{pair_id:<14}{name:<24}{str(predicted):<30}{gold_type:<30}{'yes' if predicted == gold_type else 'no'}")
    print(f"\nOutputs written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
