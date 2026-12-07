import ast
import html
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types
import random
import time

from google.genai import errors

MODEL = os.environ.get("GEMINI_MODEL", "models/gemini-3.8-flash")

# Safe AST math evaluator (supports arithmetic & parentheses; never uses eval)
_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}

_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

def generate_content_with_retry(client, *, model, contents, config=None, max_retries: int = 3):
    base_delay = 1.0  # seconds: 1s, 2s, 4s

    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except errors.ServerError as exc:
            is_503 = getattr(exc, "code", None) == 503 or "503" in str(exc)
            if not is_503 or attempt == max_retries:
                raise

            sleep_time = base_delay * (2**attempt) + random.uniform(0.0, 0.25)
            print(
                f"503 UNAVAILABLE on attempt {attempt + 1}/{max_retries + 1}; "
                f"retrying in {sleep_time:.2f}s..."
            )
            time.sleep(sleep_time)

def _eval_ast(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely (supports +, -, *, /, //, %, **, and parentheses)."""
    cleaned = expression.replace(",", "").strip()
    if not cleaned:
        return "Error: empty expression"
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast(tree)
        return str(value)
    except Exception as exc:
        return f"Error evaluating '{expression}': {exc}"


def read_file(path: str, max_chars: int = 8000) -> str:
    """Read text from a local file path."""
    try:
        safe_path = os.path.abspath(path)
        with open(safe_path, "r", encoding="utf-8") as f:
            content = f.read(max_chars)
        if len(content) == max_chars:
            content += "\n... [truncated]"
        return content
    except Exception as exc:
        return f"Error reading file '{path}': {exc}"


def fetch_url(url: str, max_chars: int = 8000) -> str:
    """Fetch an HTTP/HTTPS URL and return readable text."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return f"Error: unsupported URL scheme '{parsed.scheme}'"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; GeminiAgent/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        # Strip scripts/styles and remaining HTML tags for cleaner text
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n... [truncated]"
        return text
    except urllib.error.URLError as exc:
        return f"Error fetching URL '{url}': {exc}"
    except Exception as exc:
        return f"Error processing URL '{url}': {exc}"

def word_count(text: str) -> int:
    """Count the number of whitespace-separated words in a string."""
    return len(text.split())

TOOLS_BY_NAME = {
    "calculator": calculator,
    "read_file": read_file,
    "fetch_url": fetch_url,
    "word_count": word_count,
}


def run_tool(name: str, args: dict | None) -> str:
    """Execute a registered tool by name with keyword arguments."""
    fn = TOOLS_BY_NAME.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'"
    call_args = args or {}
    try:
        return fn(**call_args)
    except TypeError as exc:
        return f"Error calling '{name}' with args {call_args}: {exc}"


def main() -> None:
    client = genai.Client()

    config = types.GenerateContentConfig(
    system_instruction=(
            "You are a concise research assistant. Always use `calculator` for math "
            "instead of doing arithmetic in your head, and cite exact numbers."
        ),
        tools=[calculator, read_file, fetch_url, word_count],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents: list[types.Content] = [
        #types.Content(role="user", parts=[types.Part(text="Fetch the URL - https://newsletter.systemdesign.one/p/design-a-payment-system and summarize for me")])
        # types.Content(role="user", parts=[types.Part(text="how many words are there in this - The high-level architecture tells us what to build, but database design is where correctness is either enforced or lost. Every pattern we covered above, idempotency, exactly-once processing, the state machine, all of them depend on the database schema doing the right thing.")])
        types.Content(role="user", parts=[types.Part(text="What is 14% of 1234?")])

    ]

    # contents: list[types.Content] = [
    #     types.Content(
    #         role="user",
    #         parts=[
    #             types.Part(
    #                 text=(
    #                     "Start with 1. Perform 12 sequential steps: in each step, "
    #                     "add 7 to the previous result using `calculator` and tell me "
    #                     "the new value before moving to the next step."
    #                 )
    #             )
    #         ],
    #     )
    # ]

    for turn in range(10):
        print(f"\n--- REQUEST (turn={turn + 1}, model={MODEL}, messages={len(contents)}) ---")
        for i, msg in enumerate(contents):
            part_summaries = []
            for p in msg.parts or []:
                if getattr(p, "text", None):
                    part_summaries.append(f"text={p.text!r}")
                elif getattr(p, "function_call", None):
                    part_summaries.append(
                        f"function_call(name={p.function_call.name!r}, args={p.function_call.args!r})"
                    )
                elif getattr(p, "function_response", None):
                    part_summaries.append(
                        f"function_response(name={p.function_response.name!r}, response={p.function_response.response!r})"
                    )
            print(f"  [{i}] {msg.role}: {', '.join(part_summaries)}")

        #resp = client.models.generate_content(
        #    model=MODEL,
        #    contents=contents,
        #    config=config,
        #)
        
        resp = generate_content_with_retry(
            client,
            model=MODEL,
            contents=contents,
            config=config,
            max_retries=3,
        )

        if not resp.candidates or not resp.candidates[0].content:
            print("No candidate content returned.")
            break

        contents.append(resp.candidates[0].content)

        if not resp.function_calls:
            break

        response_parts: list[types.Part] = []
        for call in resp.function_calls:
            print(f"TOOL CALL -> name={call.name!r}, args={call.args!r}")
            result = run_tool(call.name, call.args)
            print(f"TOOL RESULT <- name={call.name!r}, result={result!r}")
            response_parts.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    # print("\n--- FINAL RESPONSE ---")
    # print(resp.text)

    print("\n--- FINAL RESPONSE ---")
    if resp.text:
        print(resp.text)
    else:
        print("(Stopped at turn limit before a final text response; last parts:", resp.candidates[0].content.parts, ")")


if __name__ == "__main__":
    main()