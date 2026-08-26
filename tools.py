"""The two (plus two helper) tools the agent can call.

Required by the assignment:
  - add_share(person, amount)  -> here: add_share(payer, amount, participants, description)
  - settle_up()

Two extra read-only helpers (list_expenses, get_balances) are included so the
agent has real intermediate steps to take (e.g. check balances before
deciding whether settling up is even necessary) instead of always calling
the same two tools in the same order.
"""

from typing import List, Dict, Optional
from memory import Memory

ROUND_EPS = 0.005  # amounts smaller than half a cent are treated as settled


def add_share(memory: Memory, payer: str, amount: float,
               participants: Optional[List[str]] = None,
               description: str = "") -> Dict:
    """Record that `payer` paid `amount`, split evenly across `participants`.

    If `participants` is omitted, the expense is split across everyone who
    has appeared in the conversation so far (plus the payer) -- this is how
    "even" splits are expressed. Passing an explicit, smaller `participants`
    list is how "uneven" splits (e.g. only 2 of 4 friends shared a taxi) are
    expressed.
    """
    if amount is None or amount <= 0:
        return {"status": "error", "message": "amount must be a positive number"}
    if not payer:
        return {"status": "error", "message": "payer is required"}

    expense = memory.add_expense(payer=payer, amount=amount,
                                  participants=participants,
                                  description=description)
    share = round(expense.amount / len(expense.participants), 2)
    return {
        "status": "ok",
        "payer": expense.payer,
        "amount": expense.amount,
        "participants": expense.participants,
        "per_person_share": share,
        "description": expense.description,
        "total_expenses_logged": len(memory.expenses),
    }


def list_expenses(memory: Memory) -> Dict:
    """Return every expense logged so far in this conversation."""
    return {
        "status": "ok",
        "expenses": [
            {
                "payer": e.payer,
                "amount": e.amount,
                "participants": e.participants,
                "description": e.description,
            }
            for e in memory.expenses
        ],
    }


def _compute_balances(memory: Memory) -> Dict[str, float]:
    balances: Dict[str, float] = {p: 0.0 for p in memory.all_participants()}
    for e in memory.expenses:
        balances[e.payer] = balances.get(e.payer, 0.0) + e.amount
        share = e.amount / len(e.participants)
        for p in e.participants:
            balances[p] = balances.get(p, 0.0) - share
    return {p: round(b, 2) for p, b in balances.items()}


def get_balances(memory: Memory) -> Dict:
    """Net balance per person: positive = is owed money, negative = owes money."""
    balances = _compute_balances(memory)
    summary = []
    for person, bal in balances.items():
        if bal > ROUND_EPS:
            summary.append(f"{person} is owed ${bal:.2f}")
        elif bal < -ROUND_EPS:
            summary.append(f"{person} owes ${-bal:.2f}")
        else:
            summary.append(f"{person} is settled up")
    return {"status": "ok", "balances": balances, "summary": summary}


def _minimize_transactions(balances: Dict[str, float]) -> List[Dict]:
    """Greedy min-cash-flow: repeatedly match the biggest creditor with the
    biggest debtor. Not provably minimal for every possible graph (that's
    NP-hard in general) but produces a small, sensible repayment plan.
    """
    creditors = [[p, b] for p, b in balances.items() if b > ROUND_EPS]
    debtors = [[p, -b] for p, b in balances.items() if b < -ROUND_EPS]
    creditors.sort(key=lambda x: -x[1])
    debtors.sort(key=lambda x: -x[1])

    transactions = []
    i = j = 0
    while i < len(debtors) and j < len(creditors):
        debtor, d_amt = debtors[i]
        creditor, c_amt = creditors[j]
        pay = round(min(d_amt, c_amt), 2)
        if pay > ROUND_EPS:
            transactions.append({"from": debtor, "to": creditor, "amount": pay})
        debtors[i][1] = round(d_amt - pay, 2)
        creditors[j][1] = round(c_amt - pay, 2)
        if debtors[i][1] <= ROUND_EPS:
            i += 1
        if creditors[j][1] <= ROUND_EPS:
            j += 1
    return transactions


def settle_up(memory: Memory) -> Dict:
    """Compute net balances and the simplest set of repayments that settles them."""
    if not memory.expenses:
        return {"status": "ok", "balances": {}, "transactions": [],
                "summary": ["No expenses logged yet."]}

    balances = _compute_balances(memory)
    transactions = _minimize_transactions(balances)

    summary = []
    for person, bal in balances.items():
        if bal > ROUND_EPS:
            summary.append(f"{person} is owed ${bal:.2f}")
        elif bal < -ROUND_EPS:
            summary.append(f"{person} owes ${-bal:.2f}")
        else:
            summary.append(f"{person} is settled up")

    return {
        "status": "ok",
        "balances": balances,
        "transactions": transactions,
        "summary": summary,
    }


TOOL_IMPLS = {
    "add_share": add_share,
    "list_expenses": list_expenses,
    "get_balances": get_balances,
    "settle_up": settle_up,
}

# JSON schemas in OpenAI / GitHub Models function-calling format.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "add_share",
            "description": (
                "Record that a person paid an amount for a shared expense, "
                "split evenly across the given participants. Use this every "
                "time the user mentions someone paying for something in the "
                "group. You must always pass the full list of participants "
                "explicitly -- for an even group split, pass everyone in the "
                "group; for an uneven split, pass just the subset who shared "
                "that cost (e.g. only some friends shared a taxi)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "payer": {"type": "string", "description": "Name of the person who paid."},
                    "amount": {"type": "number", "description": "Total amount they paid."},
                    "participants": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "REQUIRED. Names of every person who should split this cost, including the payer if they're sharing it too. Figure this out from the conversation -- if you don't yet know who's in the group, ask the user before calling this tool instead of guessing.",
                    },
                    "description": {"type": "string", "description": "What the expense was for, e.g. 'dinner' or 'taxi'."},
                },
                "required": ["payer", "amount", "participants"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_expenses",
            "description": "List every expense logged so far in this conversation.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_balances",
            "description": "Get each person's current net balance (positive = owed money, negative = owes money) without computing repayments.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "settle_up",
            "description": "Compute final net balances and the simplest set of repayments (who pays whom, how much) that settles all shared expenses logged so far.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
