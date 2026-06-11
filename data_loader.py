import os
import pandas as pd

SUPPORTED_EXT = [".xlsx", ".xls", ".xlsm", ".txt", ".csv", ".tsv"]


def detect_sep(path: str, encoding: str) -> str:
    with open(path, "r", encoding=encoding, errors="replace") as f:
        line = f.readline()
    for sep in [",", "\t", "|", ";"]:
        if sep in line:
            return sep
    return ","


def load_file(path: str, encoding: str = "utf-8") -> str:
    ext = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)
    try:
        if ext in [".xlsx", ".xls", ".xlsm"]:
            df = pd.read_excel(path)
            return f"[파일: {name}  |  {len(df)}행 {len(df.columns)}열]\n{df.to_string(index=False)}\n"
        else:
            sep = detect_sep(path, encoding)
            try:
                df = pd.read_csv(path, sep=sep, encoding=encoding, on_bad_lines="skip")
                return f"[파일: {name}  |  {len(df)}행 {len(df.columns)}열]\n{df.to_string(index=False)}\n"
            except Exception:
                with open(path, "r", encoding=encoding, errors="replace") as f:
                    content = f.read()
                return f"[파일: {name}]\n{content}\n"
    except Exception as e:
        return f"[파일: {name}  |  로딩 오류: {e}]\n"


def load_path(path: str, encoding: str = "utf-8") -> tuple[str, list[str]]:
    """경로(파일 or 폴더)를 읽어 문자열과 파일 목록을 반환합니다."""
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

    contents = "\n\n".join(load_file(f, encoding) for f in files)
    return contents, files
