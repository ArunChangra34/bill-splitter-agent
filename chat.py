"""Interactive terminal chat with the Bill Splitter Agent.

Run: python3 chat.py
Type messages and press Enter. Type 'quit' or Ctrl+C to exit.
"""

from dotenv import load_dotenv
load_dotenv()

from agent import BillSplitterAgent


def main():
    agent = BillSplitterAgent()
    print(f"Bill Splitter Agent ready (model: {agent.model}). Type 'quit' to exit.\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not message:
            continue
        if message.lower() in ("quit", "exit"):
            break

        reply, _ = agent.run(message, verbose=True)
        print(f"\nAgent: {reply}\n")


if __name__ == "__main__":
    main()
