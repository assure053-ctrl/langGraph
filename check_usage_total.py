import sqlite3
import os

db_path = 'agent_memory.db'
if not os.path.exists(db_path):
    print(f"Error: {db_path} not found.")
    exit(1)

print("Searching for 'gemini-1.5-pro' in the entire agent_memory.db file...")
with open(db_path, 'rb') as f:
    content = f.read()
    count = content.count(b'gemini-1.5-pro')
    print(f"Total occurrences of 'gemini-1.5-pro' in file: {count}")

conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row

tables = [row['name'] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
for table in tables:
    print(f"\nChecking table: {table}")
    try:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
        table_count = 0
        for r in rows:
            for col in r.keys():
                val = r[col]
                if isinstance(val, bytes):
                    if b'gemini-1.5-pro' in val:
                        table_count += 1
                        break
                elif isinstance(val, str):
                    if 'gemini-1.5-pro' in val:
                        table_count += 1
                        break
        print(f"Rows containing 'gemini-1.5-pro': {table_count}")
    except Exception as e:
        print(f"Error checking table {table}: {e}")

conn.close()
