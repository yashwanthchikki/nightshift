"""An ordinary LangGraph agent. It knows nothing about nightshift."""

import sys

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from texts import ANSWER_PROMPT, SYSTEM_PROMPT


@tool(parse_docstring=True)
def find_order(city: str, status: str = "open") -> str:
    """Find customer orders for one city.

    Use this for orders that are still "open". Don't use it for refunds.

    Args:
        city: The city, such as Pune or मुंबई.
        status: Either open or closed.
    """
    return f"2 {status} orders in {city}"


@tool
def find_refund(city: str) -> str:
    """Find refunds for one city."""
    return f"1 refund in {city}"


def main(question: str) -> None:
    model = ChatOpenAI(model="any", temperature=0)
    agent = create_agent(model, [find_order, find_refund], system_prompt=SYSTEM_PROMPT)
    found = agent.invoke({"messages": [("user", question)]})["messages"][-1].content
    for part in model.stream(ANSWER_PROMPT.format(question=question, found=found)):
        print(part.content, end="")
    print()


if __name__ == "__main__":
    main(sys.argv[1])
