# Bill Splitter Agent

An agent that helps a group of friends log shared expenses over a conversation
and figures out who owes whom, using a plan-act loop over tools rather than
doing the arithmetic itself in text.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in ONE provider block, see below
```

The agent talks to any OpenAI-compatible Chat Completions API and
auto-detects which provider to use from your `.env` (checked in this order:
Groq, then local Ollama, then Microsoft Foundry, then GitHub Models, then
plain OpenAI). **Note:** neither of the course's two named free lanes was
usable while building this (GitHub Models' free tier is being retired and
returns `github_models_retirement_brownout`; the available Azure for
Students subscription had 0 quota for every model in every region), so this
was built and demoed against **Groq's free tier** instead:

1. Get a free key at https://console.groq.com/keys (no card required).
2. Put it in `.env` as `GROQ_API_KEY`.

`.env.example` already has `GROQ_MODEL=openai/gpt-oss-20b` set, a current
Groq-hosted model that supports tool calling. If Groq is ever unavailable,
`.env.example` also documents a fully local fallback with no account at
all: `brew install ollama && brew services start ollama && ollama pull
qwen2.5:3b`, then set `OLLAMA_MODEL=qwen2.5:3b`. Working Foundry or GitHub
Models credentials are picked up automatically too, if you have them.

Then run:

```bash
python3 agent.py
```

or open `demo.ipynb` for the full multi-step trace on a few example goals.
`python3 test_tools.py` runs an offline check of the ledger math with no
API key needed.

## Tools, memory, and an honest failure

The two required tools are **`add_share(payer, amount, participants, description)`**,
which records that someone paid an amount and how it's split, and
**`settle_up()`**, which nets everyone's balances and computes the smallest
set of repayments that clears them (greedy match of the biggest creditor
against the biggest debtor). Two small read-only helpers, `list_expenses`
and `get_balances`, round out the toolset so the agent has real intermediate
steps to take — e.g. checking balances before deciding settling up is even
necessary — instead of calling the same two tools in the same order every
time. `participants` is a required argument on `add_share`, not an optional
one: an early version let it default to "everyone seen so far" (empty on
the first call of a conversation), and live testing showed models would
sometimes silently log a solo expense instead of noticing the group wasn't
established yet — in one run it dropped a real participant from the final
balances entirely. Making the field required, plus telling the agent in
the system prompt to ask first if the group is unknown, turned that into
either a correct call or a clarifying question, never a silent guess.

Memory works at two levels. `Memory.conversation` is the raw chat history
fed back to the model each turn, so the agent recalls what was said earlier
in the conversation. `Memory.expenses` is the structured ledger — every
`add_share` call appends to it — and it's what makes `settle_up()` correct
even when it's called many turns after the individual shares were logged
(e.g. "Alice paid for dinner" in turn 1, "Bob paid for the taxi" in turn 3,
"settle up" in turn 6 still nets out correctly).

The honest failure: the original plan was GitHub Models, exactly as the
course suggests. Partway through, every call started failing with
`github_models_retirement_brownout` (HTTP 410) — the free tier is being
retired, not a bug in this code. The fallback plan, Microsoft Foundry,
turned out to be blocked too: the available Azure for Students subscription
had 0/0 token-per-minute quota for every model in every region, which only
Microsoft can approve and on no guaranteed timeline. Rather than block the
whole project on either provider recovering, I rewrote `agent.py`'s client
setup as a small provider-detection function that tries each configured
option in order, and added support for a fully local model via Ollama as
the path that can't be taken away by an outage or a quota approval queue.
(Even Groq, the provider that ended up working, had moved on: the obvious
default model name, `llama-3.3-70b-versatile`, no longer existed on their
catalog either, and had to be swapped for a current one.) The lesson wasn't
a code bug at all — it was not to hard-couple an agent to one vendor's
availability, or even one model name.
