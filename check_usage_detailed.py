import sqlite3
import os
import json

db_path = 'agent_memory.db'
if not os.path.exists(db_path):
    print(f"Error: {db_path} not found.")
    exit(1)

conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row

print("Checking LangGraph checkpoints for model usage...")

try:
    # Check tables again
    tables = [row['name'] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    
    if 'checkpoints' in tables:
        # metadata column might be JSON or blob
        rows = conn.execute("SELECT metadata FROM checkpoints").fetchall()
        model_counts = {}
        for r in rows:
            try:
                # metadata is often a blob of JSON
                meta = r['metadata']
                if isinstance(meta, bytes):
                    meta_str = meta.decode('utf-8', errors='ignore')
                else:
                    meta_str = str(meta)
                
                # Simple string search if it's not perfect JSON
                if 'gemini-1.5-pro' in meta_str:
                    model_counts['gemini-1.5-pro'] = model_counts.get('gemini-1.5-pro', 0) + 1
                if 'gemini-1.5-flash' in meta_str:
                    model_counts['gemini-1.5-flash'] = model_counts.get('gemini-1.5-flash', 0) + 1
                if 'gemini-2.0-flash' in meta_str:
                    model_counts['gemini-2.0-flash'] = model_counts.get('gemini-2.0-flash', 0) + 1
                if 'qwen3' in meta_str:
                    model_counts['qwen3'] = model_counts.get('qwen3', 0) + 1
            except Exception as e:
                pass
        
        print("\nModel usage counts in checkpoints (metadata):")
        for model, count in model_counts.items():
            print(f"- {model}: {count} checkpoints")
    else:
        print("No 'checkpoints' table found.")

except sqlite3.OperationalError as e:
    print(f"OperationalError: {e}")

conn.close()
