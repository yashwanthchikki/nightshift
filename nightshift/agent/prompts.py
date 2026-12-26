"""The hand-written starting prompts.

Fixed text comes first and the question comes last, so the fixed part can be cached.
"""

ROUTER_OPTIONS = {
    "direct": "One simple query can answer the question.",
    "decompose": "The question needs several steps, so it should be split up first.",
}

ROUTER = """Decide how to answer a database question.

{options}

Question: {question}

Reply with the label of the best option only."""

TABLE_PICKER = """Choose the database table that is most useful for answering a question.
Each line has a label, then database.table and its columns.

{options}

Question: {question}
Hint: {evidence}

Reply with the label of the best table only."""

PLANNER = """Split a database question into a few short, numbered steps. Do not write SQL.

Question: {question}
Hint: {evidence}

Steps:"""

SQL_WRITER = """Write one SQLite query that answers the question.
Use only the tables below. Return only the columns that the question asks for.
Reply with the SQL only.

{schema}

Question: {question}
Hint: {evidence}
{steps}
SQL:"""
