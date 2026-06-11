"""
Korean Law MCP Client
국가법령정보센터 Open API MCP 서버 클라이언트

서버를 HTTP 모드로 실행한 후 사용하세요:
    HTTP_MODE=1 python -m src.main
또는:
    start_server.ps1
"""

import json
import requests
from typing import Any, Optional


class KoreanLawClient:
    """
    Korean Law MCP HTTP 클라이언트
    MCP 서버를 HTTP_MODE=1 로 실행한 뒤 사용
    """

    def __init__(self, base_url: str = "http://localhost:8096"):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}

    def health(self) -> dict:
        """서비스 상태 확인"""
        res = requests.get(f"{self.base_url}/health", timeout=10)
        res.raise_for_status()
        return res.json()

    def list_tools(self) -> list[dict]:
        """사용 가능한 도구 목록"""
        res = requests.get(f"{self.base_url}/tools", timeout=10)
        res.raise_for_status()
        return res.json()

    def call_tool(self, tool_name: str, params: dict) -> Any:
        """도구 호출 공통 메서드"""
        res = requests.post(
            f"{self.base_url}/tools/{tool_name}",
            json=params,
            headers=self.headers,
            timeout=60
        )
        res.raise_for_status()
        return res.json()

    # ── 법령 ──────────────────────────────────────────────────

    def search_law(self, query: str, page: int = 1, page_size: int = 10) -> dict:
        """
        법령 키워드 검색

        Args:
            query: 검색 키워드 (예: '민법', '근로기준법')
            page: 페이지 번호
            page_size: 페이지당 결과 수 (최대 50)

        Returns:
            {"total": int, "page": int, "page_size": int, "laws": [...]}
        """
        return self.call_tool("search_law_tool", {
            "query": query,
            "page": page,
            "page_size": page_size
        })

    def get_law_detail(self, law_id: str) -> dict:
        """
        법령 상세 조회 (조문 포함)

        Args:
            law_id: 법령ID (search_law 결과의 '법령ID' 값)

        Returns:
            법령 기본정보 + 조문 목록
        """
        return self.call_tool("get_law_detail_tool", {"law_id": law_id})

    # ── 판례 ──────────────────────────────────────────────────

    def search_precedent(self, query: str, page: int = 1, page_size: int = 10,
                         court: Optional[str] = None) -> dict:
        """
        판례 키워드 검색

        Args:
            query: 검색 키워드 (예: '손해배상', '부당해고')
            page: 페이지 번호
            page_size: 페이지당 결과 수 (최대 50)
            court: 법원 필터 (예: '대법원', '헌법재판소')

        Returns:
            {"total": int, "page": int, "page_size": int, "precedents": [...]}
        """
        params: dict = {"query": query, "page": page, "page_size": page_size}
        if court:
            params["court"] = court
        return self.call_tool("search_precedent_tool", params)

    def get_precedent_detail(self, precedent_id: str) -> dict:
        """
        판례 상세 조회

        Args:
            precedent_id: 판례일련번호 (search_precedent 결과의 '판례일련번호' 값)

        Returns:
            판례 상세 정보 (판결요지, 판례내용 등)
        """
        return self.call_tool("get_precedent_detail_tool", {"precedent_id": precedent_id})

    # ── 행정규칙 ───────────────────────────────────────────────

    def search_administrative_rule(self, query: str, page: int = 1, page_size: int = 10) -> dict:
        """
        행정규칙 키워드 검색 (훈령/예규/고시 등)

        Args:
            query: 검색 키워드
            page: 페이지 번호
            page_size: 페이지당 결과 수 (최대 50)

        Returns:
            {"total": int, "page": int, "page_size": int, "rules": [...]}
        """
        return self.call_tool("search_administrative_rule_tool", {
            "query": query,
            "page": page,
            "page_size": page_size
        })


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Korean Law MCP 클라이언트 테스트")
    parser.add_argument("--url", default="http://localhost:8096", help="MCP 서버 URL")
    parser.add_argument("--query", default="민법", help="검색 키워드")
    parser.add_argument("--tool", default="search_law",
                        choices=["health", "list_tools", "search_law", "search_precedent",
                                 "search_administrative_rule"],
                        help="호출할 도구")
    args = parser.parse_args()

    client = KoreanLawClient(base_url=args.url)

    print(f"서버: {args.url}")
    try:
        status = client.health()
        print(f"상태: {status['status']} — API키: {status['environment']['law_api_key']}\n")
    except Exception as e:
        print(f"[오류] 서버에 연결할 수 없습니다: {e}")
        print("start_server.ps1 로 서버를 먼저 실행하세요.")
        raise SystemExit(1)

    if args.tool == "health":
        print(json.dumps(status, ensure_ascii=False, indent=2))
    elif args.tool == "list_tools":
        tools = client.list_tools()
        for t in tools:
            print(f"  - {t['name']}: {t['description']}")
    elif args.tool == "search_law":
        result = client.search_law(args.query)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.tool == "search_precedent":
        result = client.search_precedent(args.query)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.tool == "search_administrative_rule":
        result = client.search_administrative_rule(args.query)
        print(json.dumps(result, ensure_ascii=False, indent=2))
