"""Bill Splitter Agent: a plan-act loop over the tools in tools.py.

Each turn:
  1. PLAN  - the LLM looks at the conversation + tool results so far and
             decides whether to call a tool, and which one.
  2. ACT   - we execute that tool and feed the result back to the LLM.
  3. loop back to PLAN until the LLM answers in plain text with no more
     tool calls (or MAX_STEPS is hit).

Memory (memory.Memory) persists across calls to agent.run(), so both the
chat history and the structured expense ledger carry over between turns of
the same conversation.

Talks to any OpenAI-compatible Chat Completions API. Auto-detects which
provider to use from environment variables, checked in this order:
  1. Groq               - GROQ_API_KEY (free tier, fast, no local install, see README)
  2. Local Ollama       - OLLAMA_MODEL (no account/network needed, see README)
  3. Microsoft Foundry  - AZURE_FOUNDRY_ENDPOINT + AZURE_FOUNDRY_API_KEY
  4. GitHub Models      - GITHUB_TOKEN (free tier; may be unavailable, see README)
  5. Plain OpenAI       - OPENAI_API_KEY
See README.md for how to set each one up.
"""

import os
import json
from typing import List, Tuple

from dotenv import load_dotenv
from openai import OpenAI, AzureOpenAI

from memory import Memory
from tools import TOOL_SCHEMAS, TOOL_IMPLS

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
GITHUB_MODELS_BASE_URL = "https://models.github.ai/inference"
GITHUB_MODELS_DEFAULT_MODEL = "openai/gpt-4o-mini"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
MAX_STEPS = 6


def _build_client_and_model(token: str = None, model: str = None, base_url: str = None):
    """Pick a provider from explicit args first, then environment variables."""
    if token:
        return OpenAI(base_url=base_url or GITHUB_MODELS_BASE_URL, api_key=token), \
            model or GITHUB_MODELS_DEFAULT_MODEL

    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        client = OpenAI(base_url=base_url or GROQ_BASE_URL, api_key=groq_key)
        return client, model or os.environ.get("GROQ_MODEL", GROQ_DEFAULT_MODEL)

    ollama_model = model or os.environ.get("OLLAMA_MODEL")
    if ollama_model:
        client = OpenAI(base_url=base_url or os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
                         api_key="ollama")
        return client, ollama_model

    azure_endpoint = os.environ.get("AZURE_FOUNDRY_ENDPOINT")
    azure_key = os.environ.get("AZURE_FOUNDRY_API_KEY")
    if azure_endpoint and azure_key:
        deployment = model or os.environ.get("AZURE_FOUNDRY_DEPLOYMENT")
        if not deployment:
            raise RuntimeError(
                "AZURE_FOUNDRY_ENDPOINT/API_KEY are set but AZURE_FOUNDRY_DEPLOYMENT "
                "is missing -- set it to your deployed model's name. See README.md."
            )
        api_version = os.environ.get("AZURE_FOUNDRY_API_VERSION", "2024-10-21")
        client = AzureOpenAI(azure_endpoint=azure_endpoint, api_key=azure_key,
                              api_version=api_version)
        return client, deployment

    github_token = os.environ.get("GITHUB_TOKEN")
    if github_token:
        return OpenAI(base_url=base_url or GITHUB_MODELS_BASE_URL, api_key=github_token), \
            model or os.environ.get("MODEL_NAME", GITHUB_MODELS_DEFAULT_MODEL)

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        return OpenAI(api_key=openai_key), \
            model or os.environ.get("MODEL_NAME", OPENAI_DEFAULT_MODEL)

    raise RuntimeError(
        "No provider configured. Set GROQ_API_KEY (Groq, recommended), or "
        "OLLAMA_MODEL (local Ollama), or AZURE_FOUNDRY_ENDPOINT + "
        "AZURE_FOUNDRY_API_KEY + AZURE_FOUNDRY_DEPLOYMENT (Microsoft Foundry), "
        "or GITHUB_TOKEN (GitHub Models), or OPENAI_API_KEY. See README.md."
    )

SYSTEM_PROMPT = """You are a Bill Splitter Agent. You help a group of \
friends track shared expenses during a conversation and figure out who \
owes whom at the end.

You have four tools: add_share, list_expenses, get_balances, settle_up.
Always use the tools to do arithmetic and record data -- never compute \
totals or balances yourself in plain text.

Important: add_share requires an explicit participants list every single \
time -- there is no implicit "same as before." Before each call, work out \
who should split that specific cost from the conversation: for an even \
group split, pass everyone in the group; for an uneven split, pass just \
the subset who shared that cost (e.g. only some people shared a taxi). If \
the group hasn't been established yet (e.g. this is the first expense and \
no one has said who's involved), ask a brief clarifying question first \
instead of guessing -- do not call add_share with a guessed or partial \
participants list.

When the user asks to settle up, check balances first if it's useful, \
then call settle_up and report the repayment plan and a short per-person \
summary in plain language."""


class BillSplitterAgent:
    def __init__(self, token: str = None, model: str = None, base_url: str = None):
        self.client, self.model = _build_client_and_model(token, model, base_url)
        self.memory = Memory()
        self.memory.add_message("system", SYSTEM_PROMPT)

    def run(self, user_message: str, max_steps: int = MAX_STEPS,
            verbose: bool = True) -> Tuple[str, List[dict]]:
        """Run the plan-act loop for one user turn. Returns (final_text, trace)."""
        self.memory.add_message("user", user_message)
        trace: List[dict] = []

        if verbose:
            print(f"\n=== USER: {user_message} ===")

        for step in range(max_steps):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.memory.conversation,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
            )
            msg = response.choices[0].message
            self.memory.conversation.append(
                msg.model_dump(exclude_none=True, exclude_unset=True)
            )

            if not msg.tool_calls:
                trace.append({"step": step, "type": "final", "content": msg.content})
                if verbose:
                    print(f"[step {step}] AGENT: {msg.content}")
                return msg.content, trace

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                if verbose:
                    print(f"[step {step}] PLAN -> call tool: {name}({args})")

                impl = TOOL_IMPLS.get(name)
                if impl is None:
                    result = {"status": "error", "message": f"unknown tool {name}"}
                else:
                    try:
                        result = impl(self.memory, **args)
                    except TypeError as e:
                        result = {"status": "error", "message": str(e)}

                if verbose:
                    print(f"[step {step}] ACT  -> result: {result}")

                trace.append({
                    "step": step, "type": "tool_call",
                    "tool": name, "args": args, "result": result,
                })
                self.memory.conversation.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })

        fallback = "I've hit my step limit for this turn -- here's what I've recorded so far."
        trace.append({"step": max_steps, "type": "final", "content": fallback})
        return fallback, trace


if __name__ == "__main__":
    agent = BillSplitterAgent()
    print(agent.run(
        "Alice, Bob and Carol went on a trip. Alice paid $90 for dinner, "
        "split between the three of them."
    )[0])
    print(agent.run("Bob also paid $30 for drinks, just for him and Carol.")[0])
    print(agent.run("Ok, settle up now.")[0])
