"""
Korean Law MCP 사용 예제
먼저 start_server.py 로 MCP 서버를 실행한 뒤 이 파일을 실행하세요.
"""

import json
from law_mcp_client import KoreanLawMCPClient

client = KoreanLawMCPClient(base_url="http://localhost:8000")

MAX_SIZE = 100  # 법제처 API 최대 조회 건수


def pretty(data):
    if isinstance(data, (dict, list)):
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(data)


# ── 1. 법령 검색 ─────────────────────────────────────────────
print("\n[1] 민법 검색")
result = client.search_law("민법", size=MAX_SIZE)
pretty(result)

# ── 2. 법령 본문 조회 ─────────────────────────────────────────
print("\n[2] 민법 제1조 조회")
result = client.get_law_text(mst="160001", jo="제1조")
pretty(result)

# ── 3. 자연어 AI 검색 ─────────────────────────────────────────
print("\n[3] '전세금 못 받았어' AI 검색")
result = client.search_ai_law("전세금 못 받았어")
pretty(result)

# ── 4. 판례 검색 ─────────────────────────────────────────────
print("\n[4] 음주운전 판례 검색")
result = client.search_precedents("음주운전 처벌", size=MAX_SIZE)
pretty(result)

# ── 5. 조례 검색 ─────────────────────────────────────────────
print("\n[5] 서울시 주차 조례")
result = client.search_ordinance("서울시 주차", size=MAX_SIZE)
pretty(result)

# ── 6. 행정규칙 검색 ─────────────────────────────────────────
print("\n[6] 식품위생 고시 검색")
result = client.search_admin_rule("식품위생", knd="3", size=MAX_SIZE)
pretty(result)

# ── 7. 헌재 결정 검색 ────────────────────────────────────────
print("\n[7] 헌재 낙태죄 결정")
result = client.search_constitutional_decisions("낙태죄", size=MAX_SIZE)
pretty(result)

# ── 8. 법령용어 일상→법령 매핑 ──────────────────────────────
print("\n[8] '월세' → 법령용어")
result = client.get_daily_to_legal("월세")
pretty(result)

# ── 9. 조문 영향 그래프 (v4.0) ──────────────────────────────
print("\n[9] 민법 제103조 영향 그래프")
result = client.impact_map("민법", "제103조")
pretty(result)

# ── 10. 종합 리서치 체인 ─────────────────────────────────────
print("\n[10] '건축허가 거부' 종합 리서치")
result = client.chain_full_research("건축허가 거부 판례와 행정심판")
pretty(result)

# ── 11. LLM 인용 검증 ────────────────────────────────────────
print("\n[11] AI 생성 텍스트 인용 검증")
ai_text = "민법 제750조는 불법행위에 대한 손해배상을 규정하고 있습니다."
result = client.verify_citations(ai_text)
pretty(result)

# ── 12. 법령 약칭 목록 ───────────────────────────────────────
print("\n[12] 법령 약칭 전체 목록")
result = client.get_law_abbreviations()
pretty(result)

# ── 13. 통합검색 (법령+행정규칙+자치법규 동시) ──────────────
print("\n[13] '음주운전' 통합검색")
result = client.search_all("음주운전", size=MAX_SIZE)
pretty(result)

# ── 14. 판례 통합검색 (search_decisions) ─────────────────────
print("\n[14] '음주운전' 판례 통합검색 (본문 포함)")
result = client.search_decisions("음주운전", domain="precedent",
                                 size=MAX_SIZE, include_text=True)
pretty(result)

# ── 15. 행정심판 검색 ────────────────────────────────────────
print("\n[15] 음주운전 행정심판 검색")
result = client.search_admin_appeals("음주운전", size=MAX_SIZE)
pretty(result)

# ── 16. 해석례 검색 ──────────────────────────────────────────
print("\n[16] 도로교통법 해석례")
result = client.search_interpretations("도로교통법", size=MAX_SIZE)
pretty(result)

# ── 17. 고급 검색 (부처/기간 필터) ──────────────────────────
print("\n[17] 경찰청 소관 법령 고급검색")
result = client.advanced_search("음주운전", department="경찰청")
pretty(result)
