import sqlite3
import os

db_path = 'agent_memory.db'
if not os.path.exists(db_path):
    print(f"Error: {db_path} not found.")
    exit(1)

models = [b'gemini-1.5-pro', b'gemini-1.5-flash', b'gemini-2.0-flash', b'gemini-2.5-flash', b'qwen3', b'gemma4']

print("Searching for model occurrences in agent_memory.db file...")
with open(db_path, 'rb') as f:
    content = f.read()
    for m in models:
        count = content.count(m)
        print(f"- {m.decode()}: {count} occurrences")

conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row

tables = ['checkpoints', 'writes']
for table in tables:
    print(f"\nChecking table: {table}")
    try:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
        for m in models:
            m_str = m.decode()
            table_count = 0
            for r in rows:
                for col in r.keys():
                    val = r[col]
                    if isinstance(val, bytes):
                        if m in val:
                            table_count += 1
                            break
                    elif isinstance(val, str):
                        if m_str in val:
                            table_count += 1
                            break
            print(f"- {m_str}: {table_count} rows")
    except Exception as e:
        print(f"Error checking table {table}: {e}")

conn.close()
