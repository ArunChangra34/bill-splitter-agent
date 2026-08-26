"""Offline sanity check for the ledger logic -- no LLM/network needed.
Run with: python3 test_tools.py
"""

from memory import Memory
from tools import add_share, settle_up, get_balances, list_expenses

m = Memory()

print(add_share(m, payer="Alice", amount=90, description="dinner"))
print(add_share(m, payer="Bob", amount=30, description="drinks",
                 participants=["Bob", "Carol"]))
print(list_expenses(m))
print(get_balances(m))
result = settle_up(m)
print(result)

# sanity assertions
bal = result["balances"]
assert abs(sum(bal.values())) < 0.01, f"balances should net to ~0, got {bal}"
total_txn = sum(t["amount"] for t in result["transactions"])
total_owed = sum(b for b in bal.values() if b > 0)
assert abs(total_txn - total_owed) < 0.01, "transactions should cover all debt"
print("\nOK: balances net to zero and transactions cover all debt.")
