import os
import pandas as pd

SUPPORTED_EXT = [".xlsx", ".xls", ".xlsm", ".txt", ".csv", ".tsv"]
# 한글 환경에서 흔히 쓰이는 인코딩 순서로 시도
_ENCODINGS = ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]


def detect_encoding(path: str) -> str:
    for enc in _ENCODINGS:
        try:
            with open(path, "r", encoding=enc) as f:
                f.read(4096)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def detect_sep(path: str, encoding: str) -> str:
    with open(path, "r", encoding=encoding, errors="replace") as f:
        line = f.readline()
    for sep in [",", "\t", "|", ";"]:
        if sep in line:
            return sep
    return ","


def load_file(path: str) -> str:
    ext  = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)
    try:
        if ext in [".xlsx", ".xls", ".xlsm"]:
            df = pd.read_excel(path)
            return f"[파일: {name}  |  {len(df)}행 {len(df.columns)}열]\n{df.to_string(index=False)}\n"

        enc = detect_encoding(path)
        sep = detect_sep(path, enc)
        try:
            df = pd.read_csv(path, sep=sep, encoding=enc, on_bad_lines="skip")
            return f"[파일: {name}  |  {len(df)}행 {len(df.columns)}열  |  인코딩: {enc}]\n{df.to_string(index=False)}\n"
        except Exception:
            with open(path, "r", encoding=enc, errors="replace") as f:
                content = f.read()
            return f"[파일: {name}  |  인코딩: {enc}]\n{content}\n"

    except Exception as e:
        return f"[파일: {name}  |  로딩 오류: {e}]\n"


def load_path(path: str) -> tuple[str, list[str]]:
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED_EXT:
            raise ValueError(f"지원하지 않는 파일 형식: {ext}  (지원: {', '.join(SUPPORTED_EXT)})")
        files = [path]
    elif os.path.isdir(path):
        files = sorted([
            os.path.join(path, f) for f in os.listdir(path)
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXT
        ])
        if not files:
            raise FileNotFoundError(f"폴더에 지원 파일이 없습니다: {path}")
    else:
        raise FileNotFoundError(f"경로를 찾을 수 없습니다: {path}")

    contents = "\n\n".join(load_file(f) for f in files)
    return contents, files
