"""
엑셀/텍스트 데이터 머신러닝 학습 & 예측
  - 학습: python machine_ml.py --data 파일or폴더
  - 예측: python machine_ml.py --data 새파일.xlsx --predict --model 저장모델.pkl
"""

import sys
import os
import argparse
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score

from machine_data_loader import detect_encoding, SUPPORTED_EXT


# ── 출력 인코딩 설정 ────────────────────────────────────────────────────────────
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEP = "-" * 66


def print_usage():
    lines = [
        "",
        "=" * 66,
        "  엑셀/텍스트 머신러닝 학습 & 예측",
        "=" * 66,
        "",
        "  [학습]",
        "  python machine_ml.py --data <파일or폴더>",
        "",
        "  [예측]",
        "  python machine_ml.py --data 새데이터.xlsx --predict --model 모델.pkl",
        "",
        "  지원 파일: .xlsx .xls .xlsm .txt .csv .tsv",
        "  인코딩 자동 감지 (utf-8 / cp949 / euc-kr)",
        "",
        "  [예시]",
        "  python machine_ml.py --data 매출데이터.xlsx",
        "  python machine_ml.py --data ./data_folder",
        "  python machine_ml.py --data 신규데이터.xlsx --predict --model model_매출등급_rf.pkl",
        "",
        "=" * 66,
        "",
    ]
    print("\n".join(lines))


# ── 데이터 로딩 ─────────────────────────────────────────────────────────────────
def load_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls", ".xlsm"]:
        return pd.read_excel(path)
    enc = detect_encoding(path)
    for sep in [",", "\t", "|", ";"]:
        try:
            df = pd.read_csv(path, sep=sep, encoding=enc, on_bad_lines="skip")
            if len(df.columns) > 1:
                return df
        except Exception:
            continue
    return pd.read_csv(path, encoding=enc, on_bad_lines="skip")


def load_path(path: str) -> pd.DataFrame:
    if os.path.isfile(path):
        return load_file(path)
    elif os.path.isdir(path):
        files = [os.path.join(path, f) for f in sorted(os.listdir(path))
                 if os.path.splitext(f)[1].lower() in SUPPORTED_EXT]
        if not files:
            raise FileNotFoundError(f"폴더에 지원 파일이 없습니다: {path}")
        dfs = [load_file(f) for f in files]
        return pd.concat(dfs, ignore_index=True)
    raise FileNotFoundError(f"경로를 찾을 수 없습니다: {path}")


# ── 타겟 컬럼 선택 ──────────────────────────────────────────────────────────────
def pick_target(df: pd.DataFrame, hint: str = None) -> str:
    print("\n컬럼 목록:")
    for i, col in enumerate(df.columns):
        dtype = str(df[col].dtype)
        unique = df[col].nunique()
        print(f"  [{i}] {col:30s}  타입: {dtype:10s}  고유값: {unique}")
    print()
    if hint is not None:
        if hint.isdigit() and int(hint) < len(df.columns):
            chosen = df.columns[int(hint)]
            print(f"타겟 컬럼: {chosen}")
            return chosen
        if hint in df.columns:
            print(f"타겟 컬럼: {hint}")
            return hint
        print(f"[경고] --target '{hint}' 를 찾을 수 없어 직접 선택합니다.")
    while True:
        raw = input("예측할 타겟 컬럼 번호 또는 이름 입력: ").strip()
        if raw.isdigit() and int(raw) < len(df.columns):
            return df.columns[int(raw)]
        if raw in df.columns:
            return raw
        print("  다시 입력해 주세요.")


# ── 분류 vs 회귀 자동 판단 ──────────────────────────────────────────────────────
def detect_task(series: pd.Series) -> str:
    if series.dtype == object or series.nunique() <= 20:
        return "classification"
    return "regression"


# ── 전처리 ──────────────────────────────────────────────────────────────────────
def _to_standard(df: pd.DataFrame) -> pd.DataFrame:
    """모든 컬럼을 표준 numpy/python 타입으로 변환 (pandas 3.x ArrowDtype 호환)."""
    new = {}
    for col in df.columns:
        s = df[col]
        try:
            new[col] = s.astype(object)
        except Exception:
            new[col] = s
    return pd.DataFrame(new)


def preprocess(df: pd.DataFrame, target: str):
    df = _to_standard(df.copy().dropna(subset=[target]))

    # 타겟 인코딩
    le = None
    if df[target].dtype == object:
        le = LabelEncoder()
        df[target] = le.fit_transform(df[target].astype(str))

    y = np.array(df[target].tolist(), dtype=float)
    X = df.drop(columns=[target]).copy()

    # 날짜 컬럼 숫자 변환
    for col in X.select_dtypes(include=["datetime64"]).columns:
        X[col] = X[col].astype(np.int64) // 10**9

    # 범주형(object) 컬럼 → LabelEncoder
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    # 결측치 평균으로 채우기
    X = X.fillna(X.mean(numeric_only=True))

    feature_names = list(X.columns)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values.astype(float))

    return X_scaled, y, scaler, le, feature_names


# ── 학습 ────────────────────────────────────────────────────────────────────────
def train(X, y, task: str):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if task == "classification":
        candidates = {
            "RandomForest":       RandomForestClassifier(n_estimators=100, random_state=42),
            "GradientBoosting":   GradientBoostingClassifier(random_state=42),
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        }
    else:
        candidates = {
            "RandomForest":     RandomForestRegressor(n_estimators=100, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(random_state=42),
            "LinearRegression": LinearRegression(),
        }

    print(f"\n모델 학습 중... (task: {task})")
    print(SEP)

    best_model, best_name, best_score = None, "", -np.inf

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        if task == "classification":
            score = accuracy_score(y_test, preds)
            print(f"  {name:25s}  정확도: {score:.4f}")
        else:
            score = r2_score(y_test, preds)
            mae   = mean_absolute_error(y_test, preds)
            print(f"  {name:25s}  R²: {score:.4f}  MAE: {mae:.4f}")

        if score > best_score:
            best_score = score
            best_model = model
            best_name  = name

    print(SEP)
    print(f"  최고 모델: {best_name}  (점수: {best_score:.4f})\n")

    # 최고 모델 상세 리포트
    best_preds = best_model.predict(X_test)
    if task == "classification":
        print(classification_report(y_test, best_preds))
    else:
        print(f"  R²  : {r2_score(y_test, best_preds):.4f}")
        print(f"  MAE : {mean_absolute_error(y_test, best_preds):.4f}")

    return best_model, best_name, X_test, y_test


# ── 모델 저장 ───────────────────────────────────────────────────────────────────
def save_model(model, scaler, le, feature_names, target, model_name, data_path):
    folder   = os.path.dirname(os.path.abspath(data_path))
    filename = f"model_{target}_{model_name.lower()}.pkl"
    out_path = os.path.join(folder, filename)
    joblib.dump({
        "model":         model,
        "scaler":        scaler,
        "label_encoder": le,
        "feature_names": feature_names,
        "target":        target,
    }, out_path)
    print(f"\n모델 저장 완료: {out_path}")
    return out_path


# ── 예측 ────────────────────────────────────────────────────────────────────────
def predict(data_path: str, model_path: str):
    bundle  = joblib.load(model_path)
    model   = bundle["model"]
    scaler  = bundle["scaler"]
    le      = bundle["label_encoder"]
    feats   = bundle["feature_names"]
    target  = bundle["target"]

    df = load_path(data_path)

    # 타겟 컬럼이 있으면 제거
    if target in df.columns:
        df = df.drop(columns=[target])

    for col in df.select_dtypes(include="object").columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    df = df.fillna(df.mean(numeric_only=True))

    # 학습 때 사용한 피처만 사용
    missing = [f for f in feats if f not in df.columns]
    if missing:
        print(f"[경고] 다음 컬럼이 없어 0으로 채웁니다: {missing}")
        for m in missing:
            df[m] = 0
    df = df[feats]

    X = scaler.transform(df)
    preds = model.predict(X)

    if le is not None:
        preds = le.inverse_transform(preds.astype(int))

    df_result = load_path(data_path).copy()
    df_result[f"예측_{target}"] = preds

    out = os.path.splitext(data_path)[0] + "_예측결과.xlsx"
    df_result.to_excel(out, index=False)
    print(f"예측 완료 → {out}")
    print(df_result[[f"예측_{target}"]].head(10).to_string())


# ── 메인 ────────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) == 1:
        print_usage()
        sys.exit(0)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data",    default=None)
    parser.add_argument("--target",  default=None, help="타겟 컬럼 번호 또는 이름 (생략 시 대화형 선택)")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--model",   default=None)
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args()

    if args.help or args.data is None:
        print_usage()
        sys.exit(0)

    # ── 예측 모드 ────────────────────────────────────────────────────────────
    if args.predict:
        if not args.model:
            print("[오류] 예측 모드에는 --model 옵션으로 모델 파일을 지정하세요.")
            sys.exit(1)
        predict(args.data, args.model)
        return

    # ── 학습 모드 ────────────────────────────────────────────────────────────
    print(f"\n데이터 로딩 중: {args.data}")
    try:
        df = load_path(args.data)
    except Exception as e:
        print(f"[오류] {e}")
        sys.exit(1)

    print(f"로딩 완료  →  {len(df):,}행 × {len(df.columns)}열")
    print(SEP)
    print(df.head(3).to_string())
    print(SEP)

    # 타겟 선택
    target = pick_target(df, args.target)
    task   = detect_task(df[target])
    print(f"\n타겟: '{target}'  |  작업 유형: {task}")

    # 전처리 & 학습
    X, y, scaler, le, feature_names = preprocess(df, target)
    model, model_name, _, _ = train(X, y, task)

    # 저장
    save_model(model, scaler, le, feature_names, target, model_name, args.data)

    print("\n학습 완료.")
    print("예측하려면:")
    print(f"  python machine_ml.py --data 새파일.xlsx --predict --model model_{target}_{model_name.lower()}.pkl")


if __name__ == "__main__":
    main()
