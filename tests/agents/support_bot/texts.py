import datetime

SYSTEM_PROMPT = (
    "You help the support team with orders — be brief.\n"  # joined from two parts
    'Reply in JSON such as {"answer": "2 orders", "sure": true}.'
)
ANSWER_PROMPT = """Rewrite the finding as one friendly sentence.
Do not add anything that is not in it.

Question: {question}
Finding: {found}

Write the sentence only, with no greeting."""
TODAY_PROMPT = f"The date today is {datetime.date.today()} and you must use it."
SYSTEM = "linux"
