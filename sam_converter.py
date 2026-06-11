"""
국세청 SAM (고정 길이 텍스트) 변환기 — LangGraph 결정론 파이프라인.

매입처별 세금계산서 합계표 등 더존 세무 프로그램 export 엑셀을
국세청 홈택스 일괄 업로드용 고정 길이 텍스트 파일(SAM, EUC-KR) 로 변환.

사용:
    python sam_converter.py \\
        --excel img/type1/Thezone_Tax_Program_Export_Sample.xlsx \\
        --spec  specs/purchase_invoice_summary_v1.yaml \\
        --output output/purchase_invoice_summary.sam \\
        --period 202505

설계 원칙:
    - 변환 자체는 100% 결정론. LLM 사용 안 함.
    - 신고서식별 자리수는 외부 YAML(specs/*.yaml)로 분리 → 코드 재사용.
    - 한글은 EUC-KR 인코딩 후 바이트 길이로 패딩/잘림 처리.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, TypedDict

import yaml
import openpyxl
from langgraph.graph import StateGraph, START, END


# ============================================================
# 상태
# ============================================================
class SamState(TypedDict, total=False):
    # 입력
    excel_path: str
    spec_path: str
    output_path: str
    period: str                    # YYYYMM
    filer_brn_override: str        # 신고자 사업자번호 수동 지정
    filer_name_override: str       # 신고자 상호 수동 지정

    # 런타임
    spec: dict
    raw_rows: list[dict]           # 엑셀 원본 (헤더 매핑 전)
    mapped_rows: list[dict]        # 표준 키로 매핑됨
    normalized_rows: list[dict]    # 정규화 (BRN 하이픈 제거, Y/N 변환 등)
    header_meta: dict              # 신고자 사업자번호/상호 등
    summary: dict                  # 합계 (거래처수/매수/공급가액/세액)
    sam_lines: list[bytes]         # 직렬화된 SAM 라인들 (EUC-KR bytes)

    # 결과
    errors: list[str]
    warnings: list[str]
    status: str                    # "ok" | "error"
    message: str


# ============================================================
# 인코딩/패딩 유틸 (EUC-KR 바이트 단위)
# ============================================================
ENCODING = "euc-kr"


def _encode(s: str) -> bytes:
    """문자열 → EUC-KR 바이트. 인코딩 불가 문자는 '?' 로 대체."""
    return s.encode(ENCODING, errors="replace")


def _truncate_bytes(s: str, max_bytes: int) -> str:
    """문자열을 EUC-KR 바이트 길이 max_bytes 이하로 자른다.
    한글이 중간에 잘려 깨지지 않도록 디코드 가능한 지점까지만."""
    encoded = _encode(s)
    if len(encoded) <= max_bytes:
        return s
    # 끝에서 한 바이트씩 줄여가며 디코드 시도
    for n in range(max_bytes, 0, -1):
        try:
            return encoded[:n].decode(ENCODING)
        except UnicodeDecodeError:
            continue
    return ""


def pad_text_field(value: Any, width_bytes: int, justify: str = "left",
                   pad: str = " ") -> bytes:
    """문자 필드: EUC-KR 바이트 width 로 패딩/잘림."""
    s = "" if value is None else str(value)
    s = _truncate_bytes(s, width_bytes)
    encoded = _encode(s)
    pad_byte = pad.encode(ENCODING)
    short = width_bytes - len(encoded)
    if short <= 0:
        return encoded
    filler = pad_byte * short
    return (encoded + filler) if justify == "left" else (filler + encoded)


def pad_numeric_field(value: Any, width_bytes: int, pad: str = "0") -> bytes:
    """숫자 필드: 우측 정렬 + '0' 패딩. None/빈값은 0 으로."""
    if value is None or value == "":
        n = 0
    else:
        try:
            n = int(value)
        except (TypeError, ValueError):
            # '15,000,000' 같은 콤마 처리
            cleaned = re.sub(r"[^\d-]", "", str(value))
            n = int(cleaned) if cleaned else 0
    text = str(abs(n))
    encoded = _encode(text)
    short = width_bytes - len(encoded)
    if short < 0:
        # 자리수 초과 → 우측 잘림 (오버플로우 경고는 호출부에서)
        encoded = encoded[-width_bytes:]
        short = 0
    filler = pad.encode(ENCODING) * short
    return filler + encoded


def serialize_record(record_def: dict, values: dict) -> tuple[bytes, list[str]]:
    """레코드 정의(YAML)와 값 dict 를 받아 EUC-KR 바이트 라인 + 경고 리스트 반환."""
    parts: list[bytes] = []
    warnings: list[str] = []
    for f in record_def["fields"]:
        name = f["name"]
        width = f["bytes"]
        # 고정값 (record_type 등)
        val = f.get("value", values.get(name))
        if f["type"] == "numeric":
            encoded = pad_numeric_field(val, width, f.get("pad", "0"))
            # 오버플로우 검출
            try:
                n = int(val) if val not in (None, "") else 0
                if len(_encode(str(abs(n)))) > width:
                    warnings.append(f"필드 '{name}' 오버플로우: {n} (max {width} bytes)")
            except (TypeError, ValueError):
                pass
        else:  # text
            encoded = pad_text_field(val, width, f.get("justify", "left"),
                                     f.get("pad", " "))
            raw_bytes = _encode("" if val is None else str(val))
            if len(raw_bytes) > width:
                warnings.append(
                    f"필드 '{name}' 잘림: '{val}' ({len(raw_bytes)}b → {width}b)"
                )
        if len(encoded) != width:
            raise RuntimeError(
                f"필드 '{name}' 직렬화 길이 불일치: 기대 {width}, 실제 {len(encoded)}"
            )
        parts.append(encoded)
    return b"".join(parts), warnings


# ============================================================
# 노드 1: 스펙 로드
# ============================================================
def node_load_spec(state: SamState) -> SamState:
    path = Path(state["spec_path"])
    with path.open("r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    state["spec"] = spec
    print(f"[load_spec] '{spec.get('name')}' v{spec.get('version')}")
    return state


# ============================================================
# 노드 2: 엑셀 로드 (헤더 메타 + 데이터 행)
# ============================================================
def node_load_excel(state: SamState) -> SamState:
    path = Path(state["excel_path"])
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))

    # 헤더 메타 추출: 셀 A1, A2 에서 정규식으로
    meta_text = " ".join(
        str(rows[i][0]) for i in range(min(2, len(rows))) if rows[i] and rows[i][0]
    )
    header_meta: dict = {}
    m_brn = re.search(r"사업자번호[:\s]*([\d\-]+)", meta_text)
    m_name = re.search(r"상호[:\s]*([^|]+?)\s*(?:\||$)", meta_text)
    if m_brn:
        header_meta["filer_brn_raw"] = m_brn.group(1).strip()
    if m_name:
        header_meta["filer_name"] = m_name.group(1).strip()
    state["header_meta"] = header_meta
    print(f"[load_excel] 헤더 메타: {header_meta}")

    # 컬럼 헤더 행 자동 탐지 ('번호' 또는 '사업자등록번호' 가 있는 첫 행)
    header_idx = None
    for i, row in enumerate(rows):
        if not row:
            continue
        cells = [str(c).strip() if c is not None else "" for c in row]
        if "사업자등록번호" in cells or "사업자번호" in cells or "번호" in cells:
            header_idx = i
            break
    if header_idx is None:
        state["status"] = "error"
        state["message"] = "엑셀 컬럼 헤더 행을 찾지 못했습니다."
        return state

    headers = [str(c).strip() if c is not None else "" for c in rows[header_idx]]
    raw_rows: list[dict] = []
    for row in rows[header_idx + 1:]:
        if not row or all(c is None or c == "" for c in row):
            continue
        d = {headers[i]: row[i] for i in range(len(headers)) if headers[i]}
        raw_rows.append(d)

    state["raw_rows"] = raw_rows
    print(f"[load_excel] 데이터 행: {len(raw_rows)}개, 헤더: {headers}")
    return state


# ============================================================
# 노드 3: 컬럼명 → 표준 키 매핑
# ============================================================
def node_map_columns(state: SamState) -> SamState:
    spec = state["spec"]
    mapping = spec.get("column_mapping", {})
    mapped: list[dict] = []
    unknown_cols: set[str] = set()
    for row in state["raw_rows"]:
        out: dict = {}
        for k, v in row.items():
            std = mapping.get(k)
            if std is None:
                unknown_cols.add(k)
                continue
            out[std] = v
        mapped.append(out)
    state["mapped_rows"] = mapped
    if unknown_cols:
        state.setdefault("warnings", []).append(
            f"매핑되지 않은 컬럼(무시됨): {sorted(unknown_cols)}"
        )
    print(f"[map_columns] 표준 키로 변환된 행: {len(mapped)}, 무시된 컬럼: {sorted(unknown_cols)}")
    return state


# ============================================================
# 노드 4: 정규화 (BRN, 금액, 전자여부)
# ============================================================
def node_normalize(state: SamState) -> SamState:
    spec = state["spec"]
    transforms = spec.get("transforms", {})
    e_map = transforms.get("e_tax_invoice_map", {})
    strip_dash = transforms.get("brn_strip_dash", True)

    normalized: list[dict] = []
    for r in state["mapped_rows"]:
        n = dict(r)
        # 사업자번호 정규화
        brn = n.get("supplier_brn")
        if brn is not None and strip_dash:
            n["supplier_brn"] = re.sub(r"[^\d]", "", str(brn))
        # 금액류 → int
        for k in ("invoice_count", "supply_amount", "tax_amount"):
            v = n.get(k)
            if v is None or v == "":
                n[k] = 0
            else:
                try:
                    n[k] = int(v)
                except (TypeError, ValueError):
                    cleaned = re.sub(r"[^\d-]", "", str(v))
                    n[k] = int(cleaned) if cleaned else 0
        # 전자여부 매핑
        if "e_tax_invoice" in n and n["e_tax_invoice"] is not None:
            n["e_tax_invoice"] = e_map.get(str(n["e_tax_invoice"]).strip(), "N")
        else:
            n["e_tax_invoice"] = "N"
        normalized.append(n)

    state["normalized_rows"] = normalized

    # 신고자 BRN 도 정규화
    meta = state.get("header_meta", {})
    raw = state.get("filer_brn_override") or meta.get("filer_brn_raw") or ""
    if raw and strip_dash:
        meta["filer_brn"] = re.sub(r"[^\d]", "", raw)
    elif raw:
        meta["filer_brn"] = raw
    if state.get("filer_name_override"):
        meta["filer_name"] = state["filer_name_override"]
    state["header_meta"] = meta
    print(f"[normalize] 행 {len(normalized)}건, 신고자 BRN={meta.get('filer_brn')}")
    return state


# ============================================================
# 노드 5: 검증 (사업자번호 체크섬, 합계 등)
# ============================================================
_BRN_WEIGHTS = [1, 3, 7, 1, 3, 7, 1, 3, 5]


def _brn_checksum_ok(brn: str) -> bool:
    """한국 사업자등록번호 10자리 체크섬 검증."""
    if not brn or not brn.isdigit() or len(brn) != 10:
        return False
    nums = [int(c) for c in brn]
    s = sum(nums[i] * _BRN_WEIGHTS[i] for i in range(9))
    s += (nums[8] * 5) // 10
    check = (10 - (s % 10)) % 10
    return check == nums[9]


def node_validate(state: SamState) -> SamState:
    errors: list[str] = list(state.get("errors") or [])
    warnings: list[str] = list(state.get("warnings") or [])

    meta = state.get("header_meta", {})
    if not meta.get("filer_brn"):
        errors.append("신고자 사업자번호 누락 (엑셀 헤더 또는 --filer-brn 으로 지정)")
    elif not _brn_checksum_ok(meta["filer_brn"]):
        warnings.append(f"신고자 BRN 체크섬 실패: {meta['filer_brn']}")

    if not state.get("period"):
        errors.append("--period (YYYYMM) 미지정")
    elif not re.fullmatch(r"\d{6}", state["period"]):
        errors.append(f"--period 형식 오류 (YYYYMM): {state['period']}")

    rows = state.get("normalized_rows", [])
    if not rows:
        errors.append("데이터 행이 0개입니다.")

    for i, r in enumerate(rows, 1):
        brn = r.get("supplier_brn", "")
        if not brn or not brn.isdigit() or len(brn) != 10:
            errors.append(f"행 {i}: 거래처 BRN 형식 오류 ('{brn}')")
        elif not _brn_checksum_ok(brn):
            warnings.append(f"행 {i}: 거래처 BRN 체크섬 실패 ({brn})")
        if r.get("supply_amount", 0) < 0:
            errors.append(f"행 {i}: 공급가액 음수 ({r['supply_amount']})")

    state["errors"] = errors
    state["warnings"] = warnings
    if errors:
        state["status"] = "error"
        state["message"] = f"검증 실패 {len(errors)}건"
    print(f"[validate] errors={len(errors)}, warnings={len(warnings)}")
    return state


# ============================================================
# 노드 6: 레코드 빌드 (H + D... + T)
# ============================================================
def node_build_records(state: SamState) -> SamState:
    spec = state["spec"]
    rows = state["normalized_rows"]

    supplier_count = len(rows)
    total_count = sum(int(r.get("invoice_count") or 0) for r in rows)
    total_supply = sum(int(r.get("supply_amount") or 0) for r in rows)
    total_tax = sum(int(r.get("tax_amount") or 0) for r in rows)

    summary = {
        "supplier_count": supplier_count,
        "total_invoice_count": total_count,
        "total_supply": total_supply,
        "total_tax": total_tax,
    }
    state["summary"] = summary

    meta = state["header_meta"]
    sam_lines: list[bytes] = []
    warnings: list[str] = list(state.get("warnings") or [])

    # H 레코드
    h_values = {
        "filer_brn": meta.get("filer_brn", ""),
        "filer_name": meta.get("filer_name", ""),
        "period": state["period"],
        **summary,
    }
    line, w = serialize_record(spec["records"]["H"], h_values)
    sam_lines.append(line)
    warnings.extend(w)

    # D 레코드들
    d_def = spec["records"]["D"]
    for i, r in enumerate(rows, start=1):
        d_values = dict(r)
        d_values["seq"] = i
        line, w = serialize_record(d_def, d_values)
        sam_lines.append(line)
        warnings.extend(w)

    # T 레코드
    line, w = serialize_record(spec["records"]["T"], summary)
    sam_lines.append(line)
    warnings.extend(w)

    state["sam_lines"] = sam_lines
    state["warnings"] = warnings
    print(f"[build_records] H 1 + D {len(rows)} + T 1 = {len(sam_lines)} 레코드")
    print(f"               합계: 거래처 {supplier_count}건 / 매수 {total_count} / "
          f"공급가액 {total_supply:,} / 세액 {total_tax:,}")
    return state


# ============================================================
# 노드 7: SAM 파일 출력
# ============================================================
def node_emit_sam(state: SamState) -> SamState:
    spec = state["spec"]
    out_path = Path(state["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    terminator = spec.get("line_terminator", "\r\n").encode(ENCODING)
    payload = terminator.join(state["sam_lines"]) + terminator
    with out_path.open("wb") as f:
        f.write(payload)
    state["status"] = "ok"
    state["message"] = f"SAM 파일 생성: {out_path} ({len(payload)} bytes)"
    print(f"[emit_sam] {state['message']}")
    return state


# ============================================================
# 노드 8: 리포트
# ============================================================
def node_report(state: SamState) -> SamState:
    print("\n=========== 변환 결과 ===========")
    print(f"상태:    {state.get('status')}")
    print(f"메시지:  {state.get('message')}")
    s = state.get("summary") or {}
    if s:
        print(f"\n[합계]")
        print(f"  거래처수      : {s.get('supplier_count')}")
        print(f"  총 매수       : {s.get('total_invoice_count')}")
        print(f"  총 공급가액   : {s.get('total_supply'):,}")
        print(f"  총 세액       : {s.get('total_tax'):,}")
    if state.get("errors"):
        print(f"\n[에러 {len(state['errors'])}건]")
        for e in state["errors"]:
            print(f"  - {e}")
    if state.get("warnings"):
        print(f"\n[경고 {len(state['warnings'])}건]")
        for w in state["warnings"]:
            print(f"  - {w}")
    if state.get("sam_lines") and state.get("status") == "ok":
        print("\n[SAM 미리보기 (첫 3줄, EUC-KR 디코드)]")
        for line in state["sam_lines"][:3]:
            print(f"  {line.decode(ENCODING, errors='replace')!r}")
        spec = state["spec"]
        # 자리수 검증 표시
        for rtype, rdef in spec["records"].items():
            total = sum(f["bytes"] for f in rdef["fields"])
            print(f"  · {rtype} 레코드 폭: {total} bytes")
    return state


# ============================================================
# 라우팅
# ============================================================
def route_after_load_excel(state: SamState) -> str:
    return END if state.get("status") == "error" else "map_columns"


def route_after_validate(state: SamState) -> str:
    return "report" if state.get("status") == "error" else "build_records"


# ============================================================
# 그래프 빌드
# ============================================================
def build_graph():
    g = StateGraph(SamState)
    g.add_node("load_spec", node_load_spec)
    g.add_node("load_excel", node_load_excel)
    g.add_node("map_columns", node_map_columns)
    g.add_node("normalize", node_normalize)
    g.add_node("validate", node_validate)
    g.add_node("build_records", node_build_records)
    g.add_node("emit_sam", node_emit_sam)
    g.add_node("report", node_report)

    g.add_edge(START, "load_spec")
    g.add_edge("load_spec", "load_excel")
    g.add_conditional_edges("load_excel", route_after_load_excel,
                            {"map_columns": "map_columns", END: END})
    g.add_edge("map_columns", "normalize")
    g.add_edge("normalize", "validate")
    g.add_conditional_edges("validate", route_after_validate,
                            {"build_records": "build_records", "report": "report"})
    g.add_edge("build_records", "emit_sam")
    g.add_edge("emit_sam", "report")
    g.add_edge("report", END)
    return g.compile()


# ============================================================
# CLI
# ============================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="국세청 SAM 변환기 (LangGraph)")
    p.add_argument("--excel", required=True, help="입력 엑셀 파일")
    p.add_argument("--spec", required=True, help="SAM 스펙 YAML")
    p.add_argument("--output", required=True, help="출력 SAM 파일 경로")
    p.add_argument("--period", required=True, help="신고기간 YYYYMM (예: 202505)")
    p.add_argument("--filer-brn", default="", help="신고자 사업자번호 수동 지정")
    p.add_argument("--filer-name", default="", help="신고자 상호 수동 지정")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    initial: SamState = {
        "excel_path": args.excel,
        "spec_path": args.spec,
        "output_path": args.output,
        "period": args.period,
        "filer_brn_override": args.filer_brn,
        "filer_name_override": args.filer_name,
        "errors": [],
        "warnings": [],
        "status": "",
        "message": "",
    }
    graph = build_graph()
    final = graph.invoke(initial)
    sys.exit(0 if final.get("status") == "ok" else 1)


if __name__ == "__main__":
    main()
