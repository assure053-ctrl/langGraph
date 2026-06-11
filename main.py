"""
LangGraph + Gemma 데이터 분석 에이전트
  - Windows에서 실행
  - 모델 연산은 사내 서버 (192.168.0.201) Gemma 4:31b 에서 처리
"""

import sys
import argparse
from data_loader import load_path
from agent import create_graph, run_query, check_server
from config import OLLAMA_BASE_URL, MODEL_NAME, SERVER_HOST


def print_usage():
    lines = [
        "",
        "=" * 66,
        "  LangGraph + Gemma 데이터 분석 에이전트",
        f"  모델: {MODEL_NAME}  |  서버: {OLLAMA_BASE_URL}",
        "=" * 66,
        "",
        "  python main.py --data <경로> [--query <질문>] [옵션]",
        "",
        "  필수",
        "  --data      분석할 파일 또는 폴더 경로",
        "",
        "  선택",
        "  --query     질문 (없으면 대화형 모드로 진입)",
        "  --encoding  파일 인코딩 (기본: utf-8 / 한글: cp949)",
        "",
        "  지원 파일: .xlsx .xls .xlsm .txt .csv .tsv",
        "",
        "  [예시]",
        "  python main.py --data report.xlsx",
        '  python main.py --data report.xlsx --query "매출 합계 알려줘"',
        "  python main.py --data C:\\data\\my_folder",
        "  python main.py --data data.txt --encoding cp949",
        "",
        "=" * 66,
        "",
    ]
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(lines))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) == 1:
        print_usage()
        sys.exit(0)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data",     default=None)
    parser.add_argument("--query",    default=None)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args()

    if args.help or args.data is None:
        print_usage()
        sys.exit(0)

    # ── 1. 서버 연결 확인 ──────────────────────────────────────────────────────
    print(f"[1/3] 서버 연결 확인 중... ({OLLAMA_BASE_URL})")
    if not check_server():
        print(f"[오류] 서버에 연결할 수 없습니다: {OLLAMA_BASE_URL}")
        print()
        print("  해결 방법:")
        print(f"  1) SSH 터널 열기:")
        print(f"     ssh -L 11434:localhost:11434 {SERVER_HOST} -N -f")
        print(f"     이후 config.py 의 SERVER_HOST 를 'localhost' 로 변경")
        print(f"  2) 서버 방화벽에서 11434 포트 허용 확인")
        sys.exit(1)
    print(f"  연결 성공")

    # ── 2. 데이터 로딩 ─────────────────────────────────────────────────────────
    print(f"[2/3] 데이터 로딩 중: {args.data}")
    try:
        documents, files = load_path(args.data, args.encoding)
    except Exception as e:
        print(f"[오류] {e}")
        sys.exit(1)

    print(f"  파일 {len(files)}개  |  총 {len(documents):,}자 로딩 완료")
    for f in files:
        print(f"    - {f}")

    # ── 3. 에이전트 초기화 ─────────────────────────────────────────────────────
    print(f"[3/3] 에이전트 초기화 중... (모델: {MODEL_NAME})")
    app = create_graph(documents)
    print("  준비 완료\n")

    history = []

    # 단일 질문 모드
    if args.query:
        print(f"질문: {args.query}")
        print("처리 중 (서버 연산 중)...\n")
        response, history = run_query(app, args.query, history)
        print(f"답변:\n{response}\n")
        return

    # 대화형 모드
    print("대화형 모드 시작 (종료: exit 또는 Ctrl+C)")
    print("-" * 66)
    while True:
        try:
            query = input("\n질문: ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit", "종료", "q"):
                print("종료합니다.")
                break
            print("처리 중 (서버 연산 중)...\n")
            response, history = run_query(app, query, history)
            print(f"답변:\n{response}")
            print("-" * 66)
        except KeyboardInterrupt:
            print("\n종료합니다.")
            break


if __name__ == "__main__":
    main()
