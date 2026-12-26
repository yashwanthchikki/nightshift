"""Two tiny invented databases with lookalike tables. Nothing to download."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .data import Dataset, Question

_SHOP = """
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, city TEXT, amount INTEGER);
CREATE TABLE orders_archive (id INTEGER PRIMARY KEY, customer TEXT, city TEXT, amount INTEGER, year INTEGER);
CREATE TABLE refunds (id INTEGER PRIMARY KEY, order_id INTEGER, city TEXT, value INTEGER);
INSERT INTO orders VALUES (1,'Asha','Pune',120),(2,'Ravi','Delhi',80),(3,'Meera','Pune',50);
INSERT INTO orders_archive VALUES (1,'Asha','Pune',30,2019),(2,'Kiran','Delhi',45,2019),
  (3,'Meera','Delhi',70,2020),(4,'Ravi','Pune',10,2020),(5,'Ravi','Delhi',25,2020);
INSERT INTO refunds VALUES (1,2,'Delhi',80),(2,3,'Pune',20);
"""
_LIBRARY = """
CREATE TABLE loans (id INTEGER PRIMARY KEY, member TEXT, city TEXT, days INTEGER);
CREATE TABLE loans_history (id INTEGER PRIMARY KEY, member TEXT, city TEXT, days INTEGER, closed TEXT);
CREATE TABLE members (id INTEGER PRIMARY KEY, name TEXT, city TEXT, fines INTEGER);
INSERT INTO loans VALUES (1,'Asha','Pune',14),(2,'Dev','Delhi',7);
INSERT INTO loans_history VALUES (1,'Asha','Pune',10,'2023'),(2,'Dev','Delhi',21,'2023'),
  (3,'Isha','Delhi',5,'2024');
INSERT INTO members VALUES (1,'Asha','Pune',5),(2,'Dev','Delhi',0),(3,'Isha','Delhi',15),(4,'Om','Pune',2);
"""

# (split, database, question, correct query)
_QUESTIONS = [
    ("learn", "shop", "How many orders are there in Pune?",
     "SELECT COUNT(*) FROM orders WHERE city = 'Pune'"),
    ("learn", "shop", "What is the total amount of orders in Delhi?",
     "SELECT SUM(amount) FROM orders WHERE city = 'Delhi'"),
    ("learn", "shop", "How many past orders are there in Delhi?",
     "SELECT COUNT(*) FROM orders_archive WHERE city = 'Delhi'"),
    ("learn", "shop", "What is the total value of refunds in Pune?",
     "SELECT SUM(value) FROM refunds WHERE city = 'Pune'"),
    ("learn", "library", "How many loans are open in Delhi?",
     "SELECT COUNT(*) FROM loans WHERE city = 'Delhi'"),
    ("learn", "library", "How many finished loans are there in Delhi?",
     "SELECT COUNT(*) FROM loans_history WHERE city = 'Delhi'"),
    ("learn", "library", "What is the total fines of members in Delhi?",
     "SELECT SUM(fines) FROM members WHERE city = 'Delhi'"),
    ("gate", "shop", "How many past orders are there in Pune?",
     "SELECT COUNT(*) FROM orders_archive WHERE city = 'Pune'"),
    ("gate", "library", "How many members are there in Pune?",
     "SELECT COUNT(*) FROM members WHERE city = 'Pune'"),
    ("final", "shop", "What is the total amount of past orders in Delhi?",
     "SELECT SUM(amount) FROM orders_archive WHERE city = 'Delhi'"),
    ("final", "library", "What is the total days of finished loans in Delhi?",
     "SELECT SUM(days) FROM loans_history WHERE city = 'Delhi'"),
    ("final", "shop", "How many refunds are there in Delhi?",
     "SELECT COUNT(*) FROM refunds WHERE city = 'Delhi'"),
]


def build_toy(folder: str = "data/toy") -> Dataset:
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    databases = {}
    for db_id, script in (("shop", _SHOP), ("library", _LIBRARY)):
        path = root / f"{db_id}.sqlite"
        path.unlink(missing_ok=True)
        conn = sqlite3.connect(path)
        conn.executescript(script)
        conn.close()
        databases[db_id] = path
    splits: dict[str, list[Question]] = {"learn": [], "gate": [], "final": []}
    for i, (split, db_id, text, sql) in enumerate(_QUESTIONS):
        splits[split].append(Question(f"toy-{i}", db_id, text, "", sql))
    return Dataset(databases, splits)
