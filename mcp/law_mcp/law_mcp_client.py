"""
Korean Law MCP Client
법제처 MCP 서버의 모든 도구를 Python에서 호출하는 클라이언트
"""

import html
import json
import requests
from typing import Any, Optional

LAW_BASE_URL = "https://www.law.go.kr"


def resolve_law_url(link: str) -> str:
    """법제처 상대 링크 → 완전한 URL 변환 (&amp; 디코딩 포함)"""
    if not link:
        return link
    decoded = html.unescape(link)
    if decoded.startswith("http"):
        return decoded
    return LAW_BASE_URL + decoded


def resolve_links_in(data: Any) -> Any:
    """결과 dict/list 내 모든 link 필드를 완전한 URL로 변환"""
    if isinstance(data, dict):
        return {
            k: resolve_law_url(v) if ("link" in k.lower() or "url" in k.lower()) and isinstance(v, str)
            else resolve_links_in(v)
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [resolve_links_in(item) for item in data]
    return data


class KoreanLawMCPClient:
    """
    Korean Law MCP HTTP 클라이언트
    MCP 서버를 --mode http 로 실행한 뒤 사용
    """

    def __init__(self, base_url: str = "http://localhost:8000", api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.mcp_url = f"{self.base_url}/mcp"
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if api_key:
            self.headers["X-Law-OC"] = api_key
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def call(self, tool_name: str, args: dict[str, Any] = {}) -> Any:
        """도구 호출 공통 메서드"""
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": args},
        }
        res = requests.post(self.mcp_url, json=payload, headers=self.headers, timeout=60)
        res.raise_for_status()
        data = res.json()
        if "error" in data:
            raise RuntimeError(f"MCP 오류: {data['error']}")
        content = data.get("result", {}).get("content", [])
        if content and content[0].get("type") == "text":
            text = content[0]["text"]
            # 텍스트 내 상대 링크를 완전한 URL로 치환 (&amp; 포함)
            text = text.replace(
                "/DRF/lawService.do?OC=",
                f"{LAW_BASE_URL}/DRF/lawService.do?OC="
            ).replace("&amp;", "&")
            try:
                return resolve_links_in(json.loads(text))
            except json.JSONDecodeError:
                return text
        return data.get("result")

    def list_tools(self) -> list[dict]:
        """사용 가능한 도구 목록"""
        payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": "tools/list", "params": {}}
        res = requests.post(self.mcp_url, json=payload, headers=self.headers, timeout=30)
        res.raise_for_status()
        return res.json().get("result", {}).get("tools", [])

    # =========================================================
    # 법령 검색/조회
    # =========================================================

    def search_law(self, query: str, page: int = 1, size: int = 10) -> Any:
        """법령명 키워드 검색 → lawId, mst 획득"""
        return self.call("search_law", {"query": query, "page": page, "size": size})

    def get_law_text(self, mst: Optional[str] = None, law_id: Optional[str] = None,
                     jo: Optional[str] = None) -> Any:
        """조문 전문 조회. mst 또는 law_id 필수"""
        args: dict = {}
        if mst:
            args["mst"] = mst
        if law_id:
            args["lawId"] = law_id
        if jo:
            args["jo"] = jo
        return self.call("get_law_text", args)

    def get_article_detail(self, mst: str, jo: str,
                           hang: Optional[str] = None,
                           ho: Optional[str] = None,
                           mok: Optional[str] = None) -> Any:
        """조항호목 단위 정밀 조회 (예: 제38조 제2항 제3호)"""
        args: dict = {"mst": mst, "jo": jo}
        if hang:
            args["hang"] = hang
        if ho:
            args["ho"] = ho
        if mok:
            args["mok"] = mok
        return self.call("get_article_detail", args)

    def search_all(self, query: str, page: int = 1, size: int = 10) -> Any:
        """법령+행정규칙+자치법규 통합 검색"""
        return self.call("search_all", {"query": query, "page": page, "size": size})

    def advanced_search(self, query: str, law_type: Optional[str] = None,
                        department: Optional[str] = None,
                        from_date: Optional[str] = None,
                        to_date: Optional[str] = None) -> Any:
        """법령종류/부처/시행일 필터 고급 검색"""
        args: dict = {"query": query}
        if law_type:
            args["lawType"] = law_type
        if department:
            args["department"] = department
        if from_date:
            args["fromDate"] = from_date
        if to_date:
            args["toDate"] = to_date
        return self.call("advanced_search", args)

    def suggest_law_names(self, query: str) -> Any:
        """법령명 자동완성 (일부 입력 시 후보 목록)"""
        return self.call("suggest_law_names", {"query": query})

    # =========================================================
    # 행정규칙 (훈령/예규/고시/지침)
    # =========================================================

    def search_admin_rule(self, query: str, knd: Optional[str] = None,
                          page: int = 1, size: int = 10) -> Any:
        """행정규칙 검색. knd: 1=훈령, 2=예규, 3=고시"""
        args: dict = {"query": query, "page": page, "size": size}
        if knd:
            args["knd"] = knd
        return self.call("search_admin_rule", args)

    def get_admin_rule(self, rule_id: str) -> Any:
        """행정규칙 전문 조회"""
        return self.call("get_admin_rule", {"id": rule_id})

    def compare_admin_rule_old_new(self, query: str) -> Any:
        """행정규칙 신구법 비교"""
        return self.call("compare_admin_rule_old_new", {"query": query})

    # =========================================================
    # 자치법규 (조례/규칙)
    # =========================================================

    def search_ordinance(self, query: str, page: int = 1, size: int = 10) -> Any:
        """조례/규칙 검색. 지역명 포함 권장"""
        return self.call("search_ordinance", {"query": query, "page": page, "size": size})

    def get_ordinance(self, ordinance_id: str, jo: Optional[str] = None) -> Any:
        """조례/규칙 전문 조회"""
        args: dict = {"id": ordinance_id}
        if jo:
            args["jo"] = jo
        return self.call("get_ordinance", args)

    # =========================================================
    # 법령-자치법규 연계
    # =========================================================

    def get_linked_ordinances(self, mst: str) -> Any:
        """법령 기준 자치법규 연계 목록 (전국 조례/규칙)"""
        return self.call("get_linked_ordinances", {"mst": mst})

    def get_linked_ordinance_articles(self, mst: str, jo: str) -> Any:
        """법령-자치법규 조문 연계"""
        return self.call("get_linked_ordinance_articles", {"mst": mst, "jo": jo})

    def get_delegated_laws(self, department: Optional[str] = None) -> Any:
        """위임법령 목록 (미제정 하위법령 포함)"""
        args: dict = {}
        if department:
            args["department"] = department
        return self.call("get_delegated_laws", args)

    def get_linked_laws_from_ordinance(self, ordinance_id: str) -> Any:
        """자치법규 기준 상위법령 조회"""
        return self.call("get_linked_laws_from_ordinance", {"id": ordinance_id})

    # =========================================================
    # 비교/분석
    # =========================================================

    def compare_old_new(self, mst: str) -> Any:
        """신구법 대조표 조회"""
        return self.call("compare_old_new", {"mst": mst})

    def get_three_tier(self, query: str) -> Any:
        """3단비교 (법률-시행령-시행규칙) 위임조문/인용조문"""
        return self.call("get_three_tier", {"query": query})

    def compare_articles(self, law_id1: str, law_id2: str,
                         jo1: Optional[str] = None, jo2: Optional[str] = None) -> Any:
        """두 법령 조문 비교"""
        args: dict = {"lawId1": law_id1, "lawId2": law_id2}
        if jo1:
            args["jo1"] = jo1
        if jo2:
            args["jo2"] = jo2
        return self.call("compare_articles", args)

    # =========================================================
    # 부가정보
    # =========================================================

    def get_annexes(self, law_name: str, annex_no: Optional[str] = None) -> Any:
        """별표/서식 조회"""
        args: dict = {"lawName": law_name}
        if annex_no:
            args["annexNo"] = annex_no
        return self.call("get_annexes", args)

    def get_law_tree(self, mst: str) -> Any:
        """법령 목차 구조 (편·장·절) 조회"""
        return self.call("get_law_tree", {"mst": mst})

    def get_law_system_tree(self, mst: str) -> Any:
        """상위법·하위법·관련법령 관계 조회"""
        return self.call("get_law_system_tree", {"mst": mst})

    def get_law_statistics(self, days: int = 30, top_n: int = 10) -> Any:
        """최근 개정 법령 TOP N 조회"""
        return self.call("get_law_statistics", {"days": days, "topN": top_n})

    def get_external_links(self, mst: str) -> Any:
        """법령 외부 참조 링크"""
        return self.call("get_external_links", {"mst": mst})

    def parse_article_links(self, text: str) -> Any:
        """조문 내 법령 참조 추출"""
        return self.call("parse_article_links", {"text": text})

    # =========================================================
    # 이력
    # =========================================================

    def get_article_history(self, mst: str, jo: str) -> Any:
        """조문별 개정 이력"""
        return self.call("get_article_history", {"mst": mst, "jo": jo})

    def get_law_history(self, mst: str) -> Any:
        """법령 변경이력 목록"""
        return self.call("get_law_history", {"mst": mst})

    def get_historical_law(self, mst: str, date: str) -> Any:
        """특정 시점 연혁법령 조회. date: YYYYMMDD"""
        return self.call("get_historical_law", {"mst": mst, "date": date})

    def search_historical_law(self, query: str, date: str) -> Any:
        """연혁법령 검색. date: YYYYMMDD"""
        return self.call("search_historical_law", {"query": query, "date": date})

    # =========================================================
    # 판례
    # =========================================================

    def search_precedents(self, query: str, page: int = 1, size: int = 10) -> Any:
        """대법원 판례 검색"""
        return self.call("search_precedents", {"query": query, "page": page, "size": size})

    def get_precedent_text(self, precedent_id: str) -> Any:
        """판례 전문 조회"""
        return self.call("get_precedent_text", {"id": precedent_id})

    def summarize_precedent(self, precedent_id: str) -> Any:
        """판례 요약 생성"""
        return self.call("summarize_precedent", {"id": precedent_id})

    def extract_precedent_keywords(self, precedent_id: str) -> Any:
        """판례 키워드 추출"""
        return self.call("extract_precedent_keywords", {"id": precedent_id})

    def find_similar_precedents(self, precedent_id: str, size: int = 5) -> Any:
        """유사 판례 검색"""
        return self.call("find_similar_precedents", {"id": precedent_id, "size": size})

    # =========================================================
    # 통합 결정문 검색 (search_decisions)
    # =========================================================

    def search_decisions(self, query: str, domain: str = "precedent",
                         page: int = 1, size: int = 10,
                         include_text: bool = False) -> Any:
        """
        통합 결정문 검색
        domain: precedent | constitutional | admin_appeal | tax_tribunal |
                customs | ftc | pipc | nlrc | acr | school_rule |
                public_corp | public_institution | appeal_review |
                acr_special | treaty | english | interpretation
        """
        return self.call("search_decisions", {
            "query": query,
            "domain": domain,
            "page": page,
            "size": size,
            "options": {"includeText": include_text},
        })

    def get_decision_text(self, decision_id: str, domain: str = "precedent") -> Any:
        """통합 결정문 전문 조회"""
        return self.call("get_decision_text", {"id": decision_id, "domain": domain})

    # =========================================================
    # 해석례
    # =========================================================

    def search_interpretations(self, query: str, page: int = 1, size: int = 10) -> Any:
        """법령해석례 검색"""
        return self.call("search_interpretations", {"query": query, "page": page, "size": size})

    def get_interpretation_text(self, interpretation_id: str) -> Any:
        """해석례 전문 조회"""
        return self.call("get_interpretation_text", {"id": interpretation_id})

    # =========================================================
    # 조세심판 / 관세해석
    # =========================================================

    def search_tax_tribunal_decisions(self, query: str, page: int = 1, size: int = 10) -> Any:
        """조세심판원 결정례 검색"""
        return self.call("search_tax_tribunal_decisions", {"query": query, "page": page, "size": size})

    def get_tax_tribunal_decision_text(self, decision_id: str) -> Any:
        """조세심판 결정례 전문"""
        return self.call("get_tax_tribunal_decision_text", {"id": decision_id})

    def search_customs_interpretations(self, query: str, page: int = 1, size: int = 10) -> Any:
        """관세청 법령해석(관세 해석례) 검색"""
        return self.call("search_customs_interpretations", {"query": query, "page": page, "size": size})

    def get_customs_interpretation_text(self, interpretation_id: str) -> Any:
        """관세 해석례 전문"""
        return self.call("get_customs_interpretation_text", {"id": interpretation_id})

    # =========================================================
    # 헌재 / 행정심판
    # =========================================================

    def search_constitutional_decisions(self, query: str, page: int = 1, size: int = 10) -> Any:
        """헌법재판소 결정례 검색"""
        return self.call("search_constitutional_decisions", {"query": query, "page": page, "size": size})

    def get_constitutional_decision_text(self, decision_id: str) -> Any:
        """헌재 결정례 전문"""
        return self.call("get_constitutional_decision_text", {"id": decision_id})

    def search_admin_appeals(self, query: str, page: int = 1, size: int = 10) -> Any:
        """행정심판례 검색"""
        return self.call("search_admin_appeals", {"query": query, "page": page, "size": size})

    def get_admin_appeal_text(self, appeal_id: str) -> Any:
        """행정심판례 전문"""
        return self.call("get_admin_appeal_text", {"id": appeal_id})

    # =========================================================
    # 위원회 결정문
    # =========================================================

    def search_ftc_decisions(self, query: str, page: int = 1, size: int = 10) -> Any:
        """공정거래위원회 결정문 검색"""
        return self.call("search_ftc_decisions", {"query": query, "page": page, "size": size})

    def get_ftc_decision_text(self, decision_id: str) -> Any:
        """공정위 결정문 전문"""
        return self.call("get_ftc_decision_text", {"id": decision_id})

    def search_pipc_decisions(self, query: str, page: int = 1, size: int = 10) -> Any:
        """개인정보보호위원회 결정문 검색"""
        return self.call("search_pipc_decisions", {"query": query, "page": page, "size": size})

    def get_pipc_decision_text(self, decision_id: str) -> Any:
        """개인정보위 결정문 전문"""
        return self.call("get_pipc_decision_text", {"id": decision_id})

    def search_nlrc_decisions(self, query: str, page: int = 1, size: int = 10) -> Any:
        """중앙노동위원회 결정문 검색"""
        return self.call("search_nlrc_decisions", {"query": query, "page": page, "size": size})

    def get_nlrc_decision_text(self, decision_id: str) -> Any:
        """노동위 결정문 전문"""
        return self.call("get_nlrc_decision_text", {"id": decision_id})

    def search_acr_decisions(self, query: str, page: int = 1, size: int = 10) -> Any:
        """국민권익위원회 결정문 검색"""
        return self.call("search_acr_decisions", {"query": query, "page": page, "size": size})

    def get_acr_decision_text(self, decision_id: str) -> Any:
        """권익위 결정문 전문"""
        return self.call("get_acr_decision_text", {"id": decision_id})

    # =========================================================
    # 학칙 / 공사공단 / 공공기관 규정
    # =========================================================

    def search_school_rules(self, query: str, page: int = 1, size: int = 10) -> Any:
        """학칙 검색"""
        return self.call("search_school_rules", {"query": query, "page": page, "size": size})

    def get_school_rule_text(self, rule_id: str) -> Any:
        """학칙 본문 조회"""
        return self.call("get_school_rule_text", {"id": rule_id})

    def search_public_corp_rules(self, query: str, page: int = 1, size: int = 10) -> Any:
        """지방공사공단 규정 검색"""
        return self.call("search_public_corp_rules", {"query": query, "page": page, "size": size})

    def get_public_corp_rule_text(self, rule_id: str) -> Any:
        """지방공사공단 규정 본문"""
        return self.call("get_public_corp_rule_text", {"id": rule_id})

    def search_public_institution_rules(self, query: str, page: int = 1, size: int = 10) -> Any:
        """공공기관 규정 검색"""
        return self.call("search_public_institution_rules", {"query": query, "page": page, "size": size})

    def get_public_institution_rule_text(self, rule_id: str) -> Any:
        """공공기관 규정 본문"""
        return self.call("get_public_institution_rule_text", {"id": rule_id})

    # =========================================================
    # 특별행정심판 (소청심사 / 권익위 특별심판)
    # =========================================================

    def search_appeal_review_decisions(self, query: str, page: int = 1, size: int = 10) -> Any:
        """소청심사위원회 재결례 검색"""
        return self.call("search_appeal_review_decisions", {"query": query, "page": page, "size": size})

    def get_appeal_review_decision_text(self, decision_id: str) -> Any:
        """소청심사위원회 재결례 전문"""
        return self.call("get_appeal_review_decision_text", {"id": decision_id})

    def search_acr_special_appeals(self, query: str, page: int = 1, size: int = 10) -> Any:
        """국민권익위 특별행정심판 재결례 검색"""
        return self.call("search_acr_special_appeals", {"query": query, "page": page, "size": size})

    def get_acr_special_appeal_text(self, decision_id: str) -> Any:
        """국민권익위 특별심판 재결례 전문"""
        return self.call("get_acr_special_appeal_text", {"id": decision_id})

    # =========================================================
    # 조약
    # =========================================================

    def search_treaties(self, query: str, country_code: Optional[str] = None,
                        page: int = 1, size: int = 10) -> Any:
        """조약(양자/다자) 검색"""
        args: dict = {"query": query, "page": page, "size": size}
        if country_code:
            args["countryCode"] = country_code
        return self.call("search_treaties", args)

    def get_treaty_text(self, treaty_id: str, lang: str = "ko") -> Any:
        """조약 본문 조회. lang: ko | en"""
        return self.call("get_treaty_text", {"id": treaty_id, "lang": lang})

    # =========================================================
    # 영문법령 / 법령용어
    # =========================================================

    def search_english_law(self, query: str, page: int = 1, size: int = 10) -> Any:
        """영문 법령 검색"""
        return self.call("search_english_law", {"query": query, "page": page, "size": size})

    def get_english_law_text(self, law_id: str) -> Any:
        """영문 법령 전문"""
        return self.call("get_english_law_text", {"id": law_id})

    def search_legal_terms(self, query: str) -> Any:
        """법령용어 정의·해설 검색"""
        return self.call("search_legal_terms", {"query": query})

    # =========================================================
    # 생활법령 / AI 검색
    # =========================================================

    def search_ai_law(self, query: str) -> Any:
        """자연어로 관련 조문 의미 검색 (법령명 몰라도 가능)"""
        return self.call("search_ai_law", {"query": query})

    # =========================================================
    # 법령용어 지식베이스
    # =========================================================

    def get_legal_term_kb(self, query: str) -> Any:
        """법령용어 검색 (동음이의어·용어관계 포함)"""
        return self.call("get_legal_term_kb", {"query": query})

    def get_legal_term_detail(self, term_id: str) -> Any:
        """법령용어 상세정보"""
        return self.call("get_legal_term_detail", {"id": term_id})

    def get_daily_term(self, query: str) -> Any:
        """일상용어로 법령용어 검색 (예: 월세, 뺑소니)"""
        return self.call("get_daily_term", {"query": query})

    def get_daily_to_legal(self, daily_term: str) -> Any:
        """일상용어 → 법령용어 매핑"""
        return self.call("get_daily_to_legal", {"term": daily_term})

    def get_legal_to_daily(self, legal_term: str) -> Any:
        """법령용어 → 일상용어 매핑"""
        return self.call("get_legal_to_daily", {"term": legal_term})

    def get_term_articles(self, term_id: str) -> Any:
        """용어 사용 조문 목록"""
        return self.call("get_term_articles", {"id": term_id})

    def get_related_laws(self, term_id: str) -> Any:
        """용어 관련 법령 목록"""
        return self.call("get_related_laws", {"id": term_id})

    # =========================================================
    # 유틸리티
    # =========================================================

    def parse_jo_code(self, jo: str) -> Any:
        """조문번호 ↔ JO코드 변환 (예: '제38조' → '003800')"""
        return self.call("parse_jo_code", {"jo": jo})

    def get_law_abbreviations(self, std_dt: Optional[str] = None,
                              end_dt: Optional[str] = None) -> Any:
        """법령 약칭 전체 목록 (예: 화관법 → 화학물질관리법)"""
        args: dict = {}
        if std_dt:
            args["stdDt"] = std_dt
        if end_dt:
            args["endDt"] = end_dt
        return self.call("get_law_abbreviations", args)

    def get_batch_articles(self, mst: str, articles: list[str]) -> Any:
        """여러 조문 일괄 조회"""
        return self.call("get_batch_articles", {"mst": mst, "articles": articles})

    def get_article_with_precedents(self, mst: str, jo: str) -> Any:
        """조문 + 관련 판례 동시 조회"""
        return self.call("get_article_with_precedents", {"mst": mst, "jo": jo})

    # =========================================================
    # v4.0 킬러 기능
    # =========================================================

    def verify_citations(self, text: str) -> Any:
        """LLM 환각 방지 — AI가 생성한 법령 인용 검증"""
        return self.call("verify_citations", {"text": text})

    def impact_map(self, law_name: str, jo: str) -> Any:
        """조문 영향 그래프 + mermaid 시각화 (역방향·정방향 탐색)"""
        return self.call("impact_map", {"lawName": law_name, "jo": jo})

    def discover_tools(self, category: Optional[str] = None) -> Any:
        """숨겨진 76개 내부 도구 목록 조회"""
        args: dict = {}
        if category:
            args["category"] = category
        return self.call("discover_tools", args)

    def execute_tool(self, tool_name: str, args: dict = {}) -> Any:
        """내부 도구 직접 실행"""
        return self.call("execute_tool", {"name": tool_name, "args": args})

    # =========================================================
    # 체인 도구 (다단계 자동 실행)
    # =========================================================

    def chain_law_system(self, query: str, scenario: Optional[str] = None) -> Any:
        """
        법령 전체 구조 종합 (법률+시행령+시행규칙+위임+별표)
        scenario: delegation | impact
        """
        args: dict = {"query": query}
        if scenario:
            args["scenario"] = scenario
        return self.call("chain_law_system", args)

    def chain_action_basis(self, query: str, scenario: Optional[str] = None) -> Any:
        """
        행정처분·허가·인가 법적 근거 종합 (3단비교+해석례+판례+행심)
        scenario: penalty
        """
        args: dict = {"query": query}
        if scenario:
            args["scenario"] = scenario
        return self.call("chain_action_basis", args)

    def chain_dispute_prep(self, query: str) -> Any:
        """불복·소송·심판 준비 (판례+행심+도메인별 결정례 병렬)"""
        return self.call("chain_dispute_prep", {"query": query})

    def chain_amendment_track(self, query: str, scenario: Optional[str] = None) -> Any:
        """
        법령·조문 개정 이력 종합 (신구대조+조문이력+연혁)
        scenario: timeline
        """
        args: dict = {"query": query}
        if scenario:
            args["scenario"] = scenario
        return self.call("chain_amendment_track", args)

    def chain_ordinance_compare(self, query: str) -> Any:
        """자치법규 비교 (지역별 조례 차이)"""
        return self.call("chain_ordinance_compare", {"query": query})

    def chain_full_research(self, query: str) -> Any:
        """종합 법령 리서치 (모든 관련 정보 자동 수집)"""
        return self.call("chain_full_research", {"query": query})

    def chain_procedure_detail(self, query: str) -> Any:
        """행정 절차 상세 (신청→처리→불복까지 전 과정)"""
        return self.call("chain_procedure_detail", {"query": query})

    def chain_document_review(self, text: str) -> Any:
        """계약서/문서 법적 리스크 검토"""
        return self.call("chain_document_review", {"text": text})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Korean Law MCP 클라이언트 테스트")
    parser.add_argument("--url", default="http://localhost:8000", help="MCP 서버 URL")
    parser.add_argument("--query", default="민법", help="검색할 키워드")
    parser.add_argument("--tool", default="search_law", help="호출할 도구 이름")
    args = parser.parse_args()

    client = KoreanLawMCPClient(base_url=args.url)

    # 서버 연결 확인
    print(f"서버 연결 확인: {args.url}")
    try:
        tools = client.list_tools()
        print(f"사용 가능한 도구 수: {len(tools)}개\n")
    except Exception as e:
        print(f"[오류] 서버에 연결할 수 없습니다: {e}")
        print("start_server.py 로 서버를 먼저 실행하세요.")
        raise SystemExit(1)

    # 도구 호출
    print(f"도구: {args.tool}  쿼리: {args.query}")
    result = client.call(args.tool, {"query": args.query})
    print(json.dumps(result, ensure_ascii=False, indent=2) if isinstance(result, (dict, list)) else result)
