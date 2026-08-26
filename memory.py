"""Conversation + ledger memory for the Bill Splitter Agent.

Two things are remembered across turns of the same conversation:
  1. `conversation` - the raw chat messages sent to the LLM (so it recalls
     what was said earlier, e.g. "the trip we discussed 5 messages ago").
  2. `expenses` - the structured ledger of who paid what. This is what lets
     settle_up() work correctly even if it's called many turns after the
     shares were first logged.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class Expense:
    payer: str
    amount: float
    participants: List[str]
    description: str = ""


class Memory:
    def __init__(self):
        self.conversation: List[dict] = []
        self.expenses: List[Expense] = []

    # ---- structured ledger -------------------------------------------------

    def add_expense(self, payer: str, amount: float,
                     participants: Optional[List[str]] = None,
                     description: str = "") -> Expense:
        if participants is None or len(participants) == 0:
            participants = self.all_participants() or [payer]
            if payer not in participants:
                participants.append(payer)
        expense = Expense(payer=payer, amount=round(float(amount), 2),
                           participants=list(dict.fromkeys(participants)),
                           description=description)
        self.expenses.append(expense)
        return expense

    def all_participants(self) -> List[str]:
        names = []
        for e in self.expenses:
            if e.payer not in names:
                names.append(e.payer)
            for p in e.participants:
                if p not in names:
                    names.append(p)
        return names

    def clear_expenses(self):
        self.expenses = []

    # ---- conversation history ----------------------------------------------

    def add_message(self, role: str, content, **extra):
        msg = {"role": role, "content": content}
        msg.update(extra)
        self.conversation.append(msg)
