"""
법제처 링크에서 직접 본문 가져오기
- type=HTML : BeautifulSoup 파싱
- type=XML  : xml.etree 파싱 (구조화된 데이터)
- type=JSON : json 파싱 (가장 편리)
"""

import json
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

import requests
from bs4 import BeautifulSoup

OC_KEY = "cngone1"
HEADERS = {
    "Referer": "https://www.law.go.kr",
    "User-Agent": "Mozilla/5.0",
}


def _switch_type(url: str, new_type: str) -> str:
    """URL의 type 파라미터를 교체"""
    parsed = urlparse(url)
    params = parse_qs(parsed.query, keep_blank_values=True)
    params["type"] = [new_type]
    new_query = urlencode({k: v[0] for k, v in params.items()})
    return urlunparse(parsed._replace(query=new_query))


def fetch_html(url: str) -> str:
    """HTML 페이지 전체 텍스트 추출"""
    html_url = _switch_type(url, "HTML")
    res = requests.get(html_url, headers=HEADERS, timeout=30)
    res.raise_for_status()
    res.encoding = "utf-8"
    soup = BeautifulSoup(res.text, "html.parser")

    # 불필요한 태그 제거
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    return soup.get_text(separator="\n", strip=True)


def fetch_xml(url: str) -> dict:
    """XML 응답을 dict로 파싱"""
    xml_url = _switch_type(url, "XML")
    res = requests.get(xml_url, headers=HEADERS, timeout=30)
    res.raise_for_status()
    res.encoding = "utf-8"

    root = ET.fromstring(res.text)

    def _node_to_dict(node):
        result = {}
        for child in node:
            tag = child.tag
            value = _node_to_dict(child) if len(child) else (child.text or "").strip()
            if tag in result:
                if not isinstance(result[tag], list):
                    result[tag] = [result[tag]]
                result[tag].append(value)
            else:
                result[tag] = value
        return result

    return _node_to_dict(root)


def fetch_json(url: str) -> dict:
    """JSON 응답 파싱 (가장 편리)"""
    json_url = _switch_type(url, "JSON")
    res = requests.get(json_url, headers=HEADERS, timeout=30)
    res.raise_for_status()
    return res.json()


def fetch_auto(url: str) -> dict:
    """
    JSON → XML → HTML 순으로 시도해서 가장 구조화된 데이터 반환
    반환: {"type": "json"|"xml"|"html", "data": ...}
    """
    for fmt, fn in [("json", fetch_json), ("xml", fetch_xml), ("html", fetch_html)]:
        try:
            data = fn(url)
            return {"type": fmt, "data": data}
        except Exception:
            continue
    raise RuntimeError(f"모든 포맷 파싱 실패: {url}")


# ── 실행 예제 ────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="법제처 링크 본문 가져오기")
    parser.add_argument("url", help="법제처 링크 (https://www.law.go.kr/DRF/...)")
    parser.add_argument(
        "--format", choices=["auto", "html", "xml", "json"], default="auto",
        help="파싱 포맷 (기본: auto)"
    )
    args = parser.parse_args()

    print(f"URL: {args.url}")
    print(f"포맷: {args.format}\n")

    if args.format == "auto":
        result = fetch_auto(args.url)
        print(f"[{result['type'].upper()} 파싱 성공]")
        data = result["data"]
    elif args.format == "html":
        data = fetch_html(args.url)
    elif args.format == "xml":
        data = fetch_xml(args.url)
    else:
        data = fetch_json(args.url)

    if isinstance(data, (dict, list)):
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(data)
