#!/usr/bin/env python
"""
SSH connect to the model server 192.168.0.201 using provided credentials.
Runs diagnostic commands to inspect Ollama and the server state.
"""

import paramiko
import sys

HOST = "192.168.0.201"
USER = "cngone1"
PASS = "changeme"

COMMANDS = [
    "whoami",
    "hostname",
    "ip -o -4 addr show | awk '{print $2, $4}'",
    "date",
    "curl -s http://localhost:11434/api/tags | python3 -c 'import sys,json; d=json.load(sys.stdin); [print(m[\"name\"]) for m in d.get(\"models\",[])]' 2>/dev/null || curl -s http://localhost:11434/api/tags",
    "ss -tlnp 2>/dev/null | grep -E '11434|8080|8081|8000' || netstat -tlnp 2>/dev/null | grep -E '11434|8080|8081|8000'",
    "ps aux | grep -E 'ollama|chainlit|uvicorn' | grep -v grep || true",
]

def main():
    print(f"=== Connecting to {USER}@{HOST} via SSH ===")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        ssh.connect(HOST, username=USER, password=PASS, timeout=15, look_for_keys=False, allow_agent=False)
        print("✅ SSH connection established successfully.\n")

        for cmd in COMMANDS:
            print(f"--- $ {cmd} ---")
            try:
                stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
                out = stdout.read().decode(errors="replace").strip()
                err = stderr.read().decode(errors="replace").strip()
                if out:
                    print(out)
                if err:
                    print("[stderr]", err)
            except Exception as e:
                print(f"[command error] {e}")
            print()

    except paramiko.AuthenticationException:
        print("❌ Authentication failed. Check username/password.")
        sys.exit(1)
    except paramiko.SSHException as e:
        print(f"❌ SSH error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Connection error: {e}")
        sys.exit(1)
    finally:
        ssh.close()
        print("=== SSH session closed ===")

if __name__ == "__main__":
    main()
