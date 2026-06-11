"""
데이터 로딩 스크립트 — 텍스트 & 엑셀 파일

사용법:
  python code.py <파일 또는 폴더 경로> [옵션]

예시:
  python code.py data.xlsx
  python code.py data.txt
  python code.py ./data_folder
  python code.py ./data_folder --sep "," --sheet "Sheet2" --encoding "cp949"
"""

import sys
import os
import argparse
import pandas as pd


SUPPORTED_EXT = {
    "excel": [".xlsx", ".xls", ".xlsm"],
    "text":  [".txt", ".csv", ".tsv"],
}


def print_usage():
    lines = [
        "",
        "=" * 66,
        "  데이터 로딩 스크립트 사용법",
        "=" * 66,
        "",
        "  python code.py <경로> [옵션]",
        "",
        "  <경로>  파일 하나 또는 폴더 경로 (필수)",
        "",
        "  [옵션]",
        "  --sheet    <이름|번호>  엑셀 시트 지정  (기본: 0번째 시트)",
        "  --sep      <구분자>     텍스트 파일 구분자 (기본: 자동감지)",
        "  --encoding <인코딩>     파일 인코딩     (기본: utf-8)",
        "  --preview  <행수>       미리보기 행 수  (기본: 5)",
        "",
        "  [지원 확장자]",
        "  엑셀: .xlsx  .xls  .xlsm",
        "  텍스트: .txt  .csv  .tsv",
        "",
        "  [사용 예시]",
        '  python code.py data.xlsx',
        '  python code.py data.txt --sep "\\t" --encoding cp949',
        '  python code.py ./my_folder',
        '  python code.py ./my_folder --sheet Sheet2 --preview 10',
        "",
        "=" * 66,
        "",
    ]
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(lines))


def detect_sep(filepath, encoding):
    """첫 줄을 읽어 구분자를 자동 감지합니다."""
    with open(filepath, "r", encoding=encoding, errors="replace") as f:
        first_line = f.readline()
    for sep in [",", "\t", "|", ";"]:
        if sep in first_line:
            return sep
    return ","  # fallback


def load_excel(filepath, sheet, encoding, preview):
    print(f"\n[엑셀] {filepath}")
    try:
        df = pd.read_excel(filepath, sheet_name=sheet)
        print(f"  시트: {sheet}  |  행: {len(df):,}  |  열: {len(df.columns)}")
        print(f"  컬럼: {list(df.columns)}")
        print(df.head(preview).to_string(index=False))
        return df
    except Exception as e:
        print(f"  [오류] {e}")
        return None


def load_text(filepath, sep, encoding, preview):
    print(f"\n[텍스트] {filepath}")
    try:
        auto_sep = sep if sep else detect_sep(filepath, encoding)
        df = pd.read_csv(filepath, sep=auto_sep, encoding=encoding, on_bad_lines="skip")
        print(f"  구분자: {repr(auto_sep)}  |  행: {len(df):,}  |  열: {len(df.columns)}")
        print(f"  컬럼: {list(df.columns)}")
        print(df.head(preview).to_string(index=False))
        return df
    except Exception as e:
        print(f"  [오류] {e}")
        return None


def collect_files(path):
    """파일이면 [파일], 폴더면 폴더 내 지원 파일 목록 반환."""
    all_exts = SUPPORTED_EXT["excel"] + SUPPORTED_EXT["text"]
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext not in all_exts:
            print(f"[오류] 지원하지 않는 파일 형식입니다: {ext}")
            print(f"       지원 형식: {', '.join(all_exts)}")
            sys.exit(1)
        return [path]
    elif os.path.isdir(path):
        files = [
            os.path.join(path, f)
            for f in sorted(os.listdir(path))
            if os.path.splitext(f)[1].lower() in all_exts
        ]
        if not files:
            print(f"[오류] 폴더 안에 지원 파일이 없습니다: {path}")
            print(f"       지원 형식: {', '.join(all_exts)}")
            sys.exit(1)
        print(f"[폴더] {path}  →  파일 {len(files)}개 발견")
        for f in files:
            print(f"  - {os.path.basename(f)}")
        return files
    else:
        print(f"[오류] 경로를 찾을 수 없습니다: {path}")
        sys.exit(1)


def main():
    # 인자가 없거나 파일명만 입력한 경우 usage 출력
    if len(sys.argv) == 1:
        print_usage()
        sys.exit(0)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("path",               nargs="?",  default=None)
    parser.add_argument("--sheet",            default=0)
    parser.add_argument("--sep",              default=None)
    parser.add_argument("--encoding",         default="utf-8")
    parser.add_argument("--preview",          type=int, default=5)
    parser.add_argument("-h", "--help",       action="store_true")

    args = parser.parse_args()

    if args.help or args.path is None:
        print_usage()
        sys.exit(0)

    # sheet 인자: 숫자면 int 변환
    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet

    files = collect_files(args.path)

    loaded = {}
    for filepath in files:
        ext = os.path.splitext(filepath)[1].lower()
        if ext in SUPPORTED_EXT["excel"]:
            df = load_excel(filepath, sheet, args.encoding, args.preview)
        else:
            df = load_text(filepath, args.sep, args.encoding, args.preview)

        if df is not None:
            loaded[filepath] = df

    print(f"\n{'─'*60}")
    print(f"로딩 완료: {len(loaded)}/{len(files)}개 파일")

    return loaded


if __name__ == "__main__":
    main()
