import html
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
import os
from dotenv import load_dotenv

# Loads .env from the current working directory (or parent folders)
# and overwrites existing environment variables with values from .env
load_dotenv(override=True)

from google import genai
from google.genai import errors, types

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_TURNS = 10
MAX_OUTPUT_TOKENS = 2048
HTTP_TIMEOUT = 15
OUTPUT_DIR = os.path.abspath("briefings")

SYSTEM = """You write a short daily briefing on the given topics.
Search first, then read pages with fetch_url before you claim anything.
Write Markdown: one '## Title' per item, a 2 sentence summary,
and a 'Source:' line with the URL. At most 5 items.
If you cannot find a source for an item, leave it out."""


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict | None = None,
    payload: dict | None = None,
) -> dict | list:
    req_headers = {
        "User-Agent": "DailyBriefingAgent/1.0",
        "Accept": "application/json",
    }
    if headers:
        req_headers.update(headers)

    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using Tavily (or Brave Search) and return top results with URLs."""
    tavily_key = os.environ.get("TAVILY_API_KEY")
    brave_key = os.environ.get("BRAVE_API_KEY")
    limit = max(1, min(int(max_results), 8))

    if tavily_key:
        try:
            body = _http_json_request(
                "https://api.tavily.com/search",
                method="POST",
                payload={
                    "api_key": tavily_key,
                    "query": query,
                    "max_results": limit,
                    "search_depth": "basic",
                },
            )
            results = body.get("results", []) if isinstance(body, dict) else []
            formatted = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", "")[:400],
                }
                for r in results
            ]
            return json.dumps(formatted, ensure_ascii=False)
        except Exception as exc:
            return f"Error in web_search (Tavily): {exc}"

    if brave_key:
        try:
            qs = urllib.parse.urlencode({"q": query, "count": limit})
            body = _http_json_request(
                f"https://api.search.brave.com/res/v1/web/search?{qs}",
                headers={"X-Subscription-Token": brave_key},
            )
            web_results = (
                body.get("web", {}).get("results", []) if isinstance(body, dict) else []
            )
            formatted = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("description", "")[:400],
                }
                for r in web_results
            ]
            return json.dumps(formatted, ensure_ascii=False)
        except Exception as exc:
            return f"Error in web_search (Brave): {exc}"

    return "Error in web_search: set TAVILY_API_KEY or BRAVE_API_KEY in environment."


def fetch_url(url: str, max_chars: int = 6000) -> str:
    """Fetch an HTTP/HTTPS web page and return cleaned text."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return f"Error: unsupported URL scheme '{parsed.scheme}'"

    limit = max(500, min(int(max_chars), 12000))
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; DailyBriefingAgent/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            raw = resp.read().decode("utf-8", errors="replace")

        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        if len(text) > limit:
            text = text[:limit] + "\n... [truncated]"
        return text
    except Exception as exc:
        return f"Error fetching URL '{url}': {exc}"


def github_recent_activity(repo: str, limit: int = 5) -> str:
    """Fetch recent commits for a public GitHub repo ('owner/repo') via public REST API."""
    clean_repo = repo.strip().strip("/")
    parts = clean_repo.split("/")
    if len(parts) != 2 or not all(parts):
        return f"Error: invalid repo format '{repo}'. Expected 'owner/repo'."

    owner, name = parts
    count = max(1, min(int(limit), 10))
    url = (
        f"https://api.github.com/repos/{urllib.parse.quote(owner)}/"
        f"{urllib.parse.quote(name)}/commits?per_page={count}"
    )

    try:
        commits = _http_json_request(
            url,
            headers={"X-GitHub-Api-Version": "2022-11-28"},
        )
        if not isinstance(commits, list):
            return f"Error: unexpected GitHub response for '{clean_repo}'."

        summary = []
        for item in commits:
            commit_obj = item.get("commit", {})
            author_obj = commit_obj.get("author", {})
            first_line = (
                (commit_obj.get("message") or "").splitlines()[0]
                if commit_obj.get("message")
                else ""
            )
            summary.append(
                {
                    "sha": (item.get("sha") or "")[:7],
                    "date": author_obj.get("date", ""),
                    "author": author_obj.get("name", ""),
                    "message": first_line,
                    "url": item.get("html_url", ""),
                }
            )
        return json.dumps(summary, ensure_ascii=False)
    except urllib.error.HTTPError as exc:
        return f"Error fetching GitHub activity for '{clean_repo}': HTTP {exc.code}"
    except Exception as exc:
        return f"Error fetching GitHub activity for '{clean_repo}': {exc}"


def save_markdown(filename: str, content: str) -> str:
    """Save Markdown briefing text safely inside the briefings/ directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe_name = os.path.basename(filename).strip()
    if not safe_name:
        safe_name = f"briefing_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.md"
    if not safe_name.endswith(".md"):
        safe_name += ".md"

    target_path = os.path.abspath(os.path.join(OUTPUT_DIR, safe_name))
    if not target_path.startswith(OUTPUT_DIR + os.sep):
        return "Error: path traversal outside briefings/ is not allowed."

    with open(target_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved briefing to {target_path}"


TOOLS_BY_NAME = {
    "web_search": web_search,
    "fetch_url": fetch_url,
    "github_recent_activity": github_recent_activity,
    "save_markdown": save_markdown,
}
ALLOWED_TOOLS = set(TOOLS_BY_NAME.keys())


def run_tool(name: str, args: dict | None) -> str:
    if name not in ALLOWED_TOOLS:
        return f"Error: tool '{name}' is not in allowlist."
    fn = TOOLS_BY_NAME[name]
    call_args = args or {}
    try:
        res = fn(**call_args)
        return res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
    except TypeError as exc:
        return f"Error calling '{name}' with args {call_args}: {exc}"


def generate_with_retry(
    client: genai.Client,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    max_retries: int = 3,
):
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=config,
            )
        except errors.ServerError as exc:
            is_503 = getattr(exc, "code", None) == 503 or "503" in str(exc)
            if not is_503 or attempt == max_retries:
                raise
            delay = (2**attempt) + random.uniform(0.0, 0.25)
            print(f"[retry] 503 on attempt {attempt + 1}; sleeping {delay:.2f}s")
            time.sleep(delay)


def run_briefing(topics: list[str], repos: list[str], output_filename: str) -> None:
    client = genai.Client()

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[web_search, fetch_url, github_recent_activity, save_markdown],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    prompt = (
        f"Date (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d')}\n"
        f"Topics: {', '.join(topics)}\n"
        f"Public GitHub repos to check: {', '.join(repos)}\n"
        f"Save the final Markdown briefing using save_markdown with filename='{output_filename}'."
    )
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part(text=prompt)])
    ]

    requests_made = 0
    total_prompt_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    resp = None

    for turn in range(MAX_TURNS):
        print(f"\n=== Turn {turn + 1}/{MAX_TURNS} === {MODEL}")
        resp = generate_with_retry(client, contents, config)
        requests_made += 1

        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            p_tok = getattr(usage, "prompt_token_count", 0) or 0
            c_tok = getattr(usage, "candidates_token_count", 0) or 0
            t_tok = getattr(usage, "total_token_count", 0) or (p_tok + c_tok)
            total_prompt_tokens += p_tok
            total_output_tokens += c_tok
            total_tokens += t_tok

        if not resp.candidates or not resp.candidates[0].content:
            print("No candidate content returned; stopping.")
            break

        contents.append(resp.candidates[0].content)

        if not resp.function_calls:
            break

        response_parts: list[types.Part] = []
        for call in resp.function_calls:
            print(f"TOOL CALL: {call.name}({call.args})")
            result = run_tool(call.name, call.args)
            print(
                f"TOOL RESULT ({call.name}): "
                f"{result[:240]}{'...' if len(result) > 240 else ''}"
            )
            response_parts.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    print("\n--- FINAL OUTPUT ---")
    if resp and resp.text:
        print(resp.text)

    print(
        f"\nSUMMARY: requests_made={requests_made}, "
        f"prompt_tokens={total_prompt_tokens}, "
        f"output_tokens={total_output_tokens}, "
        f"total_tokens={total_tokens}"
    )


if __name__ == "__main__":
    # sample_topics = ["Python packaging", "local LLM inference", "AI Agents for SDLC"]
    sample_topics = ["Simple AI Agents to build for SDLC improvements"]
    sample_repos = ["astral-sh/uv", "ggerganov/llama.cpp"]
    today_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    run_briefing(sample_topics, sample_repos, f"briefing_{today_tag}.md")