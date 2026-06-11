import sqlite3
import os

db_path = 'agent_memory.db'
if not os.path.exists(db_path):
    print(f"Error: {db_path} not found.")
    exit(1)

conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row
try:
    rows = conn.execute("SELECT * FROM memories WHERE key LIKE '%모델%' OR value LIKE '%pro%' OR key LIKE '%pro%' OR value LIKE '%모델%'").fetchall()
    if not rows:
        print("No matches found in 'memories' table.")
    else:
        for r in rows:
            print(f"Chat ID: {r['chat_id']} | Key: {r['key']} | Value: {r['value']}")
except sqlite3.OperationalError as e:
    print(f"OperationalError: {e}")

# Also check for other tables
try:
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    print("\nTables in database:")
    for t in tables:
        print(f"- {t['name']}")
        # If there's a table that looks like usage log, let's check it.
except Exception as e:
    print(f"Error listing tables: {e}")
conn.close()
