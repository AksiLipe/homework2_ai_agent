import requests


SYSTEM_PROMPT = """
You are a study assistant.
You can:
1) Answer directly.
2) Use CALCULATOR: <expression> for math.
Keep answers concise and reliable.
""".strip()


def calculator_tool(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Result: {result}"
    except Exception as exc:  # noqa: BLE001
        return f"Calculator error: {exc}"


def call_llm(prompt: str, model: str = "llama3.2:1b") -> str:
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": f"{SYSTEM_PROMPT}\n\nUser: {prompt}",
            "stream": False,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def run_agent(user_query: str) -> str:
    if user_query.lower().startswith("calc:"):
        expression = user_query.split(":", 1)[1].strip()
        return calculator_tool(expression)
    return call_llm(user_query)


if __name__ == "__main__":
    while True:
        q = input("You: ").strip()
        if q in {"exit", "quit"}:
            break
        print("Agent:", run_agent(q))
