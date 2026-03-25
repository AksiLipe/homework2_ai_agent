import argparse
import json
from dataclasses import dataclass

import requests


@dataclass
class EvalCase:
    question: str
    expected_keyword: str


CASES = [
    EvalCase("What is the capital of France?", "paris"),
    EvalCase("2 + 2 = ?", "4"),
    EvalCase("Write one sentence about FastAPI.", "api"),
]


def query_ollama(model: str, prompt: str) -> str:
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=60,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def evaluate_model(model: str) -> dict:
    hits = 0
    details = []
    for case in CASES:
        answer = query_ollama(model, case.question).lower()
        ok = case.expected_keyword in answer
        hits += int(ok)
        details.append(
            {
                "question": case.question,
                "expected_keyword": case.expected_keyword,
                "match": ok,
                "answer": answer[:200],
            }
        )
    return {
        "model": model,
        "score": hits / len(CASES),
        "hallucination_risk_proxy": 1 - (hits / len(CASES)),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["llama3.2:1b", "qwen2.5:1.5b", "phi3:mini"],
    )
    args = parser.parse_args()

    results = [evaluate_model(model) for model in args.models]
    results.sort(key=lambda x: x["score"], reverse=True)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
