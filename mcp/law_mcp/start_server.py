"""
Korean Law MCP 서버 시작 스크립트
사용법:
    python start_server.py
    python start_server.py --port 9000
    python start_server.py --api-key YOUR_KEY --port 8000
    python start_server.py --server-dir "C:/custom/path"
"""

import argparse
import os
import subprocess
import sys


DEFAULT_SERVER_DIR = r"C:\Users\lkh\Desktop\korean-law-mcp-main\korean-law-mcp-main"
DEFAULT_API_KEY = "cngone1"
DEFAULT_PORT = 8000


def main():
    parser = argparse.ArgumentParser(description="Korean Law MCP HTTP 서버 시작")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help=f"법제처 OC 키 (기본: {DEFAULT_API_KEY})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"포트 번호 (기본: {DEFAULT_PORT})")
    parser.add_argument("--server-dir", default=DEFAULT_SERVER_DIR, help="MCP 서버 디렉토리 경로")
    args = parser.parse_args()

    build_entry = os.path.join(args.server_dir, "build", "index.js")
    if not os.path.exists(build_entry):
        print(f"[오류] 빌드 파일을 찾을 수 없습니다: {build_entry}")
        print("먼저 MCP 서버 디렉토리에서 'npm install && npm run build' 를 실행하세요.")
        sys.exit(1)

    env = os.environ.copy()
    env["LAW_OC"] = args.api_key

    print(f"Korean Law MCP 서버 시작")
    print(f"  포트    : {args.port}")
    print(f"  API 키  : {args.api_key}")
    print(f"  경로    : {args.server_dir}")
    print("종료: Ctrl+C\n")

    subprocess.run(
        ["node", build_entry, "--mode", "http", "--port", str(args.port)],
        env=env,
        cwd=args.server_dir,
    )


if __name__ == "__main__":
    main()
