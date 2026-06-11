"use strict";
const pptxgen = require("pptxgenjs");

// ── 색상 팔레트 ──────────────────────────────────────────────────
const C = {
  navy:    "1F3864",
  navyMid: "2E4D8A",
  gold:    "C9A84C",
  goldLt:  "F0D080",
  white:   "FFFFFF",
  offWhite:"F5F7FA",
  gray:    "4A4A4A",
  grayLt:  "E8ECF2",
  grayMid: "8494A8",
  teal:    "1A7FA1",
  orange:  "D45D00",
  green:   "1A7A4A",
  red:     "C0392B",
};

const FONT = "Malgun Gothic";  // 맑은 고딕

// ── 공통 헬퍼 ────────────────────────────────────────────────────
function makeShadow() {
  return { type: "outer", color: "000000", blur: 8, offset: 3, angle: 135, opacity: 0.12 };
}

/** 슬라이드 공통 헤더 바 (navy 상단 바 + 타이틀) */
function addHeader(slide, title) {
  slide.addShape("rect", { x: 0, y: 0, w: 13.3, h: 0.72, fill: { color: C.navy } });
  slide.addText(title, {
    x: 0.4, y: 0, w: 12.5, h: 0.72, margin: 0,
    fontSize: 22, fontFace: FONT, bold: true, color: C.white,
    valign: "middle",
  });
}

/** 슬라이드 공통 하단 바 */
function addFooter(slide, pageNum, total) {
  slide.addShape("rect", { x: 0, y: 7.22, w: 13.3, h: 0.28, fill: { color: C.grayLt } });
  slide.addText(`${pageNum} / ${total}`, {
    x: 12.0, y: 7.22, w: 1.1, h: 0.28, margin: 0,
    fontSize: 9, fontFace: FONT, color: C.grayMid, align: "right", valign: "middle",
  });
  slide.addText("LangGraph 기반 AI 에이전트 업무 자동화 시스템", {
    x: 0.4, y: 7.22, w: 10, h: 0.28, margin: 0,
    fontSize: 9, fontFace: FONT, color: C.grayMid, valign: "middle",
  });
}

/** 흐름도 박스 단일 항목 */
function addFlowBox(slide, x, y, w, h, text, bg, fg) {
  slide.addShape("rect", { x, y, w, h, fill: { color: bg }, shadow: makeShadow() });
  slide.addText(text, {
    x, y, w, h, margin: 0.06,
    fontSize: 11, fontFace: FONT, bold: true, color: fg,
    align: "center", valign: "middle",
  });
}

/** 화살표 (→) */
function addArrow(slide, x, y) {
  slide.addText("→", {
    x, y, w: 0.35, h: 0.35, margin: 0,
    fontSize: 14, fontFace: FONT, color: C.navyMid, align: "center", valign: "middle",
  });
}

/** 카드 박스 (배경 + 제목 + 내용 배열) */
function addCard(slide, x, y, w, h, title, titleBg, lines) {
  slide.addShape("rect", { x, y, w, h, fill: { color: titleBg }, shadow: makeShadow() });
  slide.addShape("rect", { x, y: y + 0.38, w, h: h - 0.38, fill: { color: C.offWhite } });
  slide.addText(title, {
    x: x + 0.1, y, w: w - 0.2, h: 0.38, margin: 0,
    fontSize: 12, fontFace: FONT, bold: true, color: C.white, valign: "middle",
  });
  const items = lines.map((t, i) => ({
    text: t,
    options: { bullet: true, breakLine: i < lines.length - 1, fontSize: 11, fontFace: FONT, color: C.gray },
  }));
  slide.addText(items, {
    x: x + 0.12, y: y + 0.42, w: w - 0.24, h: h - 0.52,
    valign: "top",
  });
}

// ── 프레젠테이션 생성 ─────────────────────────────────────────────
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";   // 13.3" × 7.5"
pres.title  = "LangGraph 기반 AI 에이전트 업무 자동화 시스템";
pres.author = "AI Automation Team";

const TOTAL = 13;

// ════════════════════════════════════════════════════════════════
// Slide 1 · 표지
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.navy };

  // 왼쪽 골드 세로 라인
  s.addShape("rect", { x: 0.55, y: 1.5, w: 0.06, h: 4.2, fill: { color: C.gold } });

  // 상단 장식 도형
  s.addShape("rect", { x: 0, y: 0, w: 13.3, h: 0.18, fill: { color: C.gold } });

  // 오른쪽 장식 원형 패턴
  s.addShape("ellipse", { x: 9.5, y: -1.2, w: 5.5, h: 5.5,
    fill: { color: C.navyMid }, line: { color: C.navyMid } });
  s.addShape("ellipse", { x: 10.8, y: 3.2, w: 3.8, h: 3.8,
    fill: { color: "253F7A" }, line: { color: "253F7A" } });

  // AI / 아이콘 텍스트
  s.addText("AI", {
    x: 10.8, y: 0.9, w: 2.2, h: 2.2, margin: 0,
    fontSize: 72, fontFace: FONT, bold: true, color: C.goldLt,
    align: "center", valign: "middle",
  });

  // 메인 타이틀
  s.addText([
    { text: "LangGraph 기반 AI 에이전트를 활용한", options: { breakLine: true } },
    { text: "차세대 업무 자동화 시스템 구축",      options: {} },
  ], {
    x: 0.75, y: 1.7, w: 8.8, h: 1.9,
    fontSize: 30, fontFace: FONT, bold: true, color: C.white,
    align: "left", valign: "middle",
  });

  // 골드 구분선
  s.addShape("rect", { x: 0.75, y: 3.75, w: 7.5, h: 0.04, fill: { color: C.gold } });

  // 부제
  s.addText("고성능 GPU 온프레미스 인프라와 에이전틱 워크플로우의 결합", {
    x: 0.75, y: 3.88, w: 8.8, h: 0.5,
    fontSize: 14, fontFace: FONT, color: "B8C8E8", italic: true,
  });

  // 날짜 + 버전
  s.addText("2026년 5월", {
    x: 0.75, y: 6.5, w: 3, h: 0.4,
    fontSize: 12, fontFace: FONT, color: C.grayMid,
  });

  // 하단 골드 바
  s.addShape("rect", { x: 0, y: 7.32, w: 13.3, h: 0.18, fill: { color: C.gold } });
}

// ════════════════════════════════════════════════════════════════
// Slide 2 · 목차
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.offWhite };
  addHeader(s, "목  차");
  addFooter(s, 2, TOTAL);

  const items = [
    ["01", "사업 배경 및 필요성"],
    ["02", "제안 솔루션 개요"],
    ["03", "시스템 아키텍처"],
    ["04", "구현 사례 ① — 문서 자동화"],
    ["05", "구현 사례 ② — 데이터 통합"],
    ["06", "구현 사례 ③ — 브라우저 자동화"],
    ["07", "구현 사례 ④ — 보고서 자동 생성"],
    ["08", "보안 및 운영 안정성"],
    ["09", "기대 효과"],
    ["10", "구축 로드맵"],
    ["11", "결론 및 비전"],
  ];

  const half = Math.ceil(items.length / 2);
  items.forEach(([num, label], i) => {
    const col = i < half ? 0 : 1;
    const row = i < half ? i : i - half;
    const x = col === 0 ? 0.5 : 6.95;
    const y = 0.95 + row * 0.58;
    const isActive = (i === 0);

    s.addShape("rect", {
      x, y, w: 6.1, h: 0.48,
      fill: { color: isActive ? C.navy : C.white },
      shadow: makeShadow(),
    });
    s.addShape("rect", {
      x, y, w: 0.52, h: 0.48,
      fill: { color: isActive ? C.gold : C.grayLt },
    });
    s.addText(num, {
      x, y, w: 0.52, h: 0.48, margin: 0,
      fontSize: 13, fontFace: FONT, bold: true,
      color: isActive ? C.navy : C.grayMid,
      align: "center", valign: "middle",
    });
    s.addText(label, {
      x: x + 0.6, y, w: 5.4, h: 0.48, margin: 0,
      fontSize: 13, fontFace: FONT,
      color: isActive ? C.white : C.gray,
      valign: "middle",
    });
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 3 · 사업 배경 및 필요성
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "사업 배경 및 필요성");
  addFooter(s, 3, TOTAL);

  // 3개 카드
  addCard(s, 0.35, 0.88, 3.9, 3.5, "① 반복 업무의 과중", C.orange, [
    "직원 1인 하루 2~4시간 단순 작업 소비",
    "수작업 오류율 3~5% 반복 발생",
    "바쁜 시즌 핵심 업무 집중 불가",
    "야근·주말 근무로 인한 번아웃 심화",
  ]);
  addCard(s, 4.7, 0.88, 3.9, 3.5, "② 데이터 형식의 난립", C.navyMid, [
    "엑셀·PDF·이미지·XML 혼재로 통합 어려움",
    "거래처·부서별 상이한 양식 매번 수동 변환",
    "표준화되지 않은 외부 자료 반복 처리",
    "버전 관리 미비로 데이터 정합성 저하",
  ]);
  addCard(s, 9.05, 0.88, 3.9, 3.5, "③ 외부 AI 도입의 장벽", C.teal, [
    "업무 데이터 클라우드 전송 시 보안 리스크",
    "API 사용량 증가에 따른 비용 통제 어려움",
    "외부 서비스 장애·정책 변경에 의존",
    "민감 데이터 취급 기준 저촉 가능성",
  ]);

  // 하단 결론 박스
  s.addShape("rect", { x: 0.35, y: 4.55, w: 12.6, h: 0.62,
    fill: { color: C.navy }, shadow: makeShadow() });
  s.addShape("rect", { x: 0.35, y: 4.55, w: 0.55, h: 0.62, fill: { color: C.gold } });
  s.addText("→", { x: 0.35, y: 4.55, w: 0.55, h: 0.62, margin: 0,
    fontSize: 18, fontFace: FONT, bold: true, color: C.navy, align: "center", valign: "middle" });
  s.addText("사내 서버 기반 로컬 AI 에이전트 도입으로 보안 · 비용 · 속도 세 가지를 동시에 해결", {
    x: 1.0, y: 4.55, w: 12.0, h: 0.62, margin: 0,
    fontSize: 14, fontFace: FONT, bold: true, color: C.white, valign: "middle",
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 4 · 제안 솔루션 개요
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "제안 솔루션 — LangGraph 에이전트");
  addFooter(s, 4, TOTAL);

  // 비교 테이블
  const rows = [
    [
      { text: "구  분",      options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 12, fontFace: FONT, align: "center" } },
      { text: "기존 RPA / 매크로", options: { bold: true, color: C.white, fill: { color: C.red }, fontSize: 12, fontFace: FONT, align: "center" } },
      { text: "LangGraph 에이전트", options: { bold: true, color: C.white, fill: { color: C.green }, fontSize: 12, fontFace: FONT, align: "center" } },
    ],
    ["처리 방식", "정해진 순서대로 반복 실행", "상황 판단 후 스스로 경로 결정"],
    ["예외 처리", "오류 발생 시 전체 중단", "자동 감지 → 재시도 → 완료"],
    ["형식 적응", "양식 변경 시 전체 재설정 필요", "자연어 이해로 다양한 형식 자동 처리"],
    ["연결 범위", "특정 프로그램에 한정", "웹 · 파일 · DB · API · 브라우저 모두 연결"],
    ["확장성",   "개별 프로그램 추가 필요", "에이전트 추가만으로 무한 확장"],
  ];

  const tableRows = rows.map((row, ri) => {
    if (ri === 0) return row;
    return row.map((cell, ci) => ({
      text: cell,
      options: {
        fontSize: 11, fontFace: FONT, color: C.gray,
        fill: { color: ri % 2 === 0 ? C.offWhite : C.white },
        align: ci === 0 ? "center" : "left",
        bold: ci === 0,
        color: ci === 0 ? C.navy : C.gray,
      },
    }));
  });

  s.addTable(tableRows, {
    x: 0.35, y: 0.88, w: 12.6, h: 3.0,
    colW: [2.2, 5.0, 5.4],
    border: { pt: 1, color: C.grayLt },
  });

  // 흐름도
  s.addText("에이전트 실행 흐름", {
    x: 0.35, y: 4.05, w: 5, h: 0.35, margin: 0,
    fontSize: 12, fontFace: FONT, bold: true, color: C.navy,
  });

  const flowItems = ["입력 수신", "도구 선택", "실행", "결과 검증", "완료"];
  const flowColors = [C.navyMid, C.teal, C.teal, C.orange, C.green];
  flowItems.forEach((label, i) => {
    const x = 0.35 + i * 2.47;
    addFlowBox(s, x, 4.48, 2.1, 0.55, label, flowColors[i], C.white);
    if (i < flowItems.length - 1) addArrow(s, x + 2.12, 4.56);
  });

  // 재시도 화살표 (아래 루프)
  s.addShape("rect", { x: 6.0, y: 5.15, w: 2.1, h: 0.04, fill: { color: C.orange } });
  s.addShape("rect", { x: 6.0, y: 5.15, w: 0.04, h: 0.45, fill: { color: C.orange } });
  s.addShape("rect", { x: 2.82, y: 5.57, w: 3.22, h: 0.04, fill: { color: C.orange } });
  s.addShape("rect", { x: 2.82, y: 5.57, w: 0.04, h: 0.45, fill: { color: C.orange } });
  s.addShape("rect", { x: 2.82, y: 5.98, w: 0.04, h: 0.04, fill: { color: C.orange } });
  s.addText("오류 시 자동 재시도", {
    x: 3.0, y: 5.6, w: 2.8, h: 0.32, margin: 0,
    fontSize: 10, fontFace: FONT, color: C.orange, italic: true,
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 5 · 시스템 아키텍처
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "시스템 아키텍처");
  addFooter(s, 5, TOTAL);

  // ── 왼쪽 아키텍처 다이어그램 ──
  const lw = 8.5;

  // 사용자 요청
  s.addShape("rect", { x: 0.35, y: 0.9, w: lw, h: 0.52,
    fill: { color: C.gold }, shadow: makeShadow() });
  s.addText("사용자 요청  (텍스트 명령 / 파일 업로드 / 스케줄 실행)", {
    x: 0.35, y: 0.9, w: lw, h: 0.52, margin: 0,
    fontSize: 13, fontFace: FONT, bold: true, color: C.navy, align: "center", valign: "middle",
  });

  // 아래 화살표
  s.addShape("rect", { x: 4.45, y: 1.44, w: 0.5, h: 0.38, fill: { color: C.grayMid } });

  // LangGraph 에이전트
  s.addShape("rect", { x: 0.35, y: 1.84, w: lw, h: 0.62,
    fill: { color: C.navy }, shadow: makeShadow() });
  s.addText("LangGraph 에이전트  —  상태 기반 워크플로우 제어 엔진", {
    x: 0.35, y: 1.84, w: lw, h: 0.62, margin: 0,
    fontSize: 14, fontFace: FONT, bold: true, color: C.white, align: "center", valign: "middle",
  });

  // 화살표
  s.addShape("rect", { x: 4.45, y: 2.48, w: 0.5, h: 0.35, fill: { color: C.grayMid } });

  // 도구 레이어
  const tools = [
    { label: "OCR 엔진",    sub: "이미지·PDF\n→ 텍스트",    color: C.teal },
    { label: "파일 처리",   sub: "Excel·CSV\nXML·PDF",    color: C.navyMid },
    { label: "웹 브라우저", sub: "자동 조작\n데이터 수집", color: C.orange },
    { label: "외부 API",    sub: "Gemini\n선택적 연동",    color: "7B3FAD" },
    { label: "데이터베이스",sub: "이력 저장\n결과 조회",   color: C.green },
  ];
  tools.forEach((t, i) => {
    const x = 0.35 + i * 1.73;
    s.addShape("rect", { x, y: 2.85, w: 1.6, h: 0.9,
      fill: { color: t.color }, shadow: makeShadow() });
    s.addText([
      { text: t.label, options: { bold: true, breakLine: true } },
      { text: t.sub,   options: { fontSize: 9, italic: true } },
    ], {
      x, y: 2.85, w: 1.6, h: 0.9, margin: 0.05,
      fontSize: 11, fontFace: FONT, color: C.white, align: "center", valign: "middle",
    });
    if (i < tools.length - 1) {
      s.addShape("rect", { x: x + 1.61, y: 3.22, w: 0.11, h: 0.18,
        fill: { color: C.grayMid } });
    }
  });

  // 화살표
  s.addShape("rect", { x: 4.45, y: 3.77, w: 0.5, h: 0.35, fill: { color: C.grayMid } });

  // vLLM 서버
  s.addShape("rect", { x: 0.35, y: 4.14, w: lw, h: 0.55,
    fill: { color: "2D3A4A" }, shadow: makeShadow() });
  s.addText("vLLM 추론 서버  (GPU 서버 내부 구동 — 완전 온프레미스)", {
    x: 0.35, y: 4.14, w: lw, h: 0.55, margin: 0,
    fontSize: 13, fontFace: FONT, bold: true, color: "90B8E0", align: "center", valign: "middle",
  });

  // 화살표
  s.addShape("rect", { x: 4.45, y: 4.71, w: 0.5, h: 0.35, fill: { color: C.grayMid } });

  // 로컬 AI 모델
  s.addShape("rect", { x: 0.35, y: 5.08, w: lw, h: 0.52,
    fill: { color: C.navyMid }, shadow: makeShadow() });
  s.addText("로컬 AI 모델:  Llama 3  /  Qwen  /  Mistral  (오픈소스, 비용 Zero)", {
    x: 0.35, y: 5.08, w: lw, h: 0.52, margin: 0,
    fontSize: 13, fontFace: FONT, bold: true, color: C.goldLt, align: "center", valign: "middle",
  });

  // ── 오른쪽 장점 카드 ──
  const features = [
    { icon: "✓", title: "완전 온프레미스 운영", desc: "인터넷 차단 환경에서도 정상 작동" },
    { icon: "✓", title: "외부 데이터 유출 차단", desc: "모든 처리가 사내 서버 내부에서 완결" },
    { icon: "✓", title: "GPU 가속 대량 처리", desc: "대용량 이미지·PDF 빠르게 처리" },
    { icon: "✓", title: "API 비용 절감", desc: "오픈소스 모델로 월 사용료 없음" },
  ];
  features.forEach((f, i) => {
    const y = 0.9 + i * 1.55;
    s.addShape("rect", { x: 9.15, y, w: 4.0, h: 1.35,
      fill: { color: C.offWhite }, shadow: makeShadow() });
    s.addShape("rect", { x: 9.15, y, w: 0.35, h: 1.35, fill: { color: C.gold } });
    s.addText(f.icon, {
      x: 9.15, y, w: 0.35, h: 1.35, margin: 0,
      fontSize: 14, fontFace: FONT, bold: true, color: C.navy, align: "center", valign: "middle",
    });
    s.addText([
      { text: f.title, options: { bold: true, breakLine: true, fontSize: 12 } },
      { text: f.desc,  options: { fontSize: 10, color: C.grayMid } },
    ], {
      x: 9.58, y, w: 3.5, h: 1.35,
      fontSize: 12, fontFace: FONT, color: C.gray, valign: "middle",
    });
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 6 · 구현 사례 ① 문서 인식 및 변환
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "구현 사례 ① — 문서 인식 및 변환");
  addFooter(s, 6, TOTAL);

  // 왼쪽 스크립트 테이블
  s.addText("구현 스크립트", {
    x: 0.35, y: 0.88, w: 5.2, h: 0.35,
    fontSize: 13, fontFace: FONT, bold: true, color: C.navy,
  });

  const scriptRows = [
    [
      { text: "스크립트",    options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "기능",        options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
    ],
    [
      { text: "gemini_ocr.py",              options: { fontSize: 10, fontFace: "Courier New", color: C.teal, fill: { color: C.offWhite } } },
      { text: "이미지 → 텍스트 추출",        options: { fontSize: 10, fontFace: FONT, color: C.gray, fill: { color: C.offWhite } } },
    ],
    [
      { text: "pdf_extractor.py",           options: { fontSize: 10, fontFace: "Courier New", color: C.teal } },
      { text: "PDF → 텍스트 변환",           options: { fontSize: 10, fontFace: FONT, color: C.gray } },
    ],
    [
      { text: "xml-pdf_converter_excel.py", options: { fontSize: 9, fontFace: "Courier New", color: C.teal, fill: { color: C.offWhite } } },
      { text: "XML · PDF → Excel 변환",     options: { fontSize: 10, fontFace: FONT, color: C.gray, fill: { color: C.offWhite } } },
    ],
  ];
  s.addTable(scriptRows, {
    x: 0.35, y: 1.28, w: 5.2, h: 1.6,
    colW: [2.8, 2.4],
    border: { pt: 1, color: C.grayLt },
  });

  // Gemini API 뱃지
  s.addShape("rect", { x: 0.35, y: 3.02, w: 5.2, h: 0.48,
    fill: { color: "E8F4FD" }, shadow: makeShadow() });
  s.addText("🔑  Gemini Pro Vision API 활용 — 고정밀 이미지 인식 (스캔 PDF 포함)", {
    x: 0.35, y: 3.02, w: 5.2, h: 0.48, margin: 0.1,
    fontSize: 11, fontFace: FONT, color: C.teal, valign: "middle",
  });

  // 오른쪽 흐름도
  s.addText("처리 흐름", {
    x: 6.0, y: 0.88, w: 7.0, h: 0.35,
    fontSize: 13, fontFace: FONT, bold: true, color: C.navy,
  });

  const flow6 = [
    { label: "파일\n업로드",      color: C.navyMid },
    { label: "Gemini\nVision 인식", color: C.teal },
    { label: "데이터\n구조화",    color: C.orange },
    { label: "Excel\n자동 생성",  color: C.green },
  ];
  flow6.forEach((f, i) => {
    const x = 6.0 + i * 1.78;
    addFlowBox(s, x, 1.3, 1.55, 0.9, f.label, f.color, C.white);
    if (i < flow6.length - 1) addArrow(s, x + 1.57, 1.68);
  });

  // 처리 가능 형식
  s.addText("처리 가능 입력 형식", {
    x: 6.0, y: 2.4, w: 7.0, h: 0.35,
    fontSize: 12, fontFace: FONT, bold: true, color: C.navy,
  });
  const formats = [
    { type: "이미지",   exts: "JPG / PNG / TIFF / BMP",     color: C.orange },
    { type: "PDF",      exts: "텍스트 PDF / 스캔 PDF",        color: C.red },
    { type: "XML",      exts: "전자세금계산서 / 전자문서",    color: C.teal },
    { type: "Excel",    exts: "카드사별 내역 / 사내 양식",    color: C.green },
  ];
  formats.forEach((f, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 6.0 + col * 3.55;
    const y = 2.85 + row * 0.72;
    s.addShape("rect", { x, y, w: 3.3, h: 0.58, fill: { color: C.offWhite }, shadow: makeShadow() });
    s.addShape("rect", { x, y, w: 0.35, h: 0.58, fill: { color: f.color } });
    s.addText([
      { text: f.type, options: { bold: true, breakLine: true, fontSize: 11 } },
      { text: f.exts, options: { fontSize: 9, color: C.grayMid } },
    ], {
      x: x + 0.42, y, w: 2.8, h: 0.58,
      fontSize: 11, fontFace: FONT, color: C.gray, valign: "middle",
    });
  });

  // 하단 핵심 포인트
  s.addShape("rect", { x: 0.35, y: 5.65, w: 12.6, h: 0.88,
    fill: { color: C.navy }, shadow: makeShadow() });
  s.addShape("rect", { x: 0.35, y: 5.65, w: 0.5, h: 0.88, fill: { color: C.gold } });
  s.addText([
    { text: "핵심 포인트", options: { bold: true, breakLine: true } },
    { text: "복잡한 표 구조·셀 병합·다단 레이아웃 정확 인식  |  한글 인코딩 자동 감지 (UTF-8 / EUC-KR)  |  검증 루프로 오류 자동 재처리", options: { fontSize: 11 } },
  ], {
    x: 0.95, y: 5.65, w: 12.0, h: 0.88,
    fontSize: 12, fontFace: FONT, color: C.white, valign: "middle",
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 7 · 구현 사례 ② 외부 양식 자동 통합
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "구현 사례 ② — 다양한 외부 양식 자동 통합  (creditcard_to_douzone.py)");
  addFooter(s, 7, TOTAL);

  // 카드사 지원 테이블
  s.addText("카드사별 자동 컬럼 감지 및 매핑", {
    x: 0.35, y: 0.85, w: 8.5, h: 0.35,
    fontSize: 13, fontFace: FONT, bold: true, color: C.navy,
  });

  const cardRows = [
    [
      { text: "카드사", options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "원본 컬럼명 예시",    options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "자동 매핑 결과",      options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
    ],
    ["신한카드", "이용일시 · 이용금액 · 가맹점명",   "날짜 / 금액 / 거래처"],
    ["KB국민카드", "거래일자 · 거래금액 · 이용처",  "날짜 / 금액 / 거래처"],
    ["현대카드", "승인일시 · 결제금액 · 상호명",    "날짜 / 금액 / 거래처"],
    ["삼성/롯데/BC/농협/우리/하나", "카드사별 고유 컬럼명 자동 인식", "날짜 / 금액 / 거래처"],
  ];
  const cardTableRows = cardRows.map((row, ri) => {
    if (ri === 0) return row;
    return row.map((cell, ci) => ({
      text: cell,
      options: {
        fontSize: 11, fontFace: FONT,
        color: ci === 0 ? C.navy : C.gray,
        fill: { color: ri % 2 === 0 ? C.offWhite : C.white },
        bold: ci === 0,
      },
    }));
  });
  s.addTable(cardTableRows, {
    x: 0.35, y: 1.25, w: 8.5, h: 2.2,
    colW: [2.2, 3.6, 2.7],
    border: { pt: 1, color: C.grayLt },
  });

  // 사용 명령어
  s.addText("사용 예시", {
    x: 0.35, y: 3.6, w: 8.5, h: 0.35,
    fontSize: 12, fontFace: FONT, bold: true, color: C.navy,
  });
  const cmds = [
    "python creditcard_to_douzone.py  ShinhanCard_2025Q1.xlsx",
    "python creditcard_to_douzone.py  KB국민카드_내역.xlsx",
    "python creditcard_to_douzone.py  카드내역.xlsx  --card \"현대카드\"",
  ];
  cmds.forEach((cmd, i) => {
    s.addShape("rect", { x: 0.35, y: 4.02 + i * 0.52, w: 8.5, h: 0.42,
      fill: { color: "1E2A36" }, shadow: makeShadow() });
    s.addText("$ " + cmd, {
      x: 0.55, y: 4.02 + i * 0.52, w: 8.1, h: 0.42, margin: 0,
      fontSize: 10.5, fontFace: "Courier New", color: "7EC8A0", valign: "middle",
    });
  });

  // 오른쪽 — 지원 카드사 뱃지
  s.addText("지원 카드사 (9개)", {
    x: 9.15, y: 0.85, w: 4.0, h: 0.35,
    fontSize: 13, fontFace: FONT, bold: true, color: C.navy,
  });
  const cards = ["신한","삼성","KB국민","현대","롯데","BC","농협","우리","하나"];
  const cardColors = [C.teal, C.orange, C.navyMid, C.red, C.orange, "7B3FAD", C.green, C.teal, C.navyMid];
  cards.forEach((name, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    s.addShape("rect", { x: 9.15 + col * 1.35, y: 1.3 + row * 0.7, w: 1.22, h: 0.55,
      fill: { color: cardColors[i] }, shadow: makeShadow() });
    s.addText(name, {
      x: 9.15 + col * 1.35, y: 1.3 + row * 0.7, w: 1.22, h: 0.55, margin: 0,
      fontSize: 12, fontFace: FONT, bold: true, color: C.white, align: "center", valign: "middle",
    });
  });

  // 오른쪽 출력 예시
  s.addText("출력 결과", {
    x: 9.15, y: 3.65, w: 4.0, h: 0.35,
    fontSize: 12, fontFace: FONT, bold: true, color: C.navy,
  });
  s.addShape("rect", { x: 9.15, y: 4.05, w: 4.0, h: 1.52,
    fill: { color: C.offWhite }, shadow: makeShadow() });
  s.addShape("rect", { x: 9.15, y: 4.05, w: 4.0, h: 0.38, fill: { color: C.gold } });
  s.addText("📄  ShinhanCard_더존업로드.xlsx", {
    x: 9.15, y: 4.05, w: 4.0, h: 0.38, margin: 0.08,
    fontSize: 10.5, fontFace: FONT, bold: true, color: C.navy, valign: "middle",
  });
  s.addText([
    { text: "• 취소 거래 자동 제외", options: { bullet: true, breakLine: true } },
    { text: "• 빈 항목 (계정과목 등) 여백 유지 → 시스템에서 직접 입력", options: { bullet: true, breakLine: true } },
    { text: "• 파일명에서 카드사명 자동 추정", options: { bullet: true } },
  ], {
    x: 9.25, y: 4.48, w: 3.8, h: 1.0,
    fontSize: 10, fontFace: FONT, color: C.gray, valign: "top",
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 8 · 구현 사례 ③ 브라우저 자동화
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "구현 사례 ③ — 브라우저 자동화");
  addFooter(s, 8, TOTAL);

  // 왼쪽 — 업체 정보 수집
  s.addShape("rect", { x: 0.35, y: 0.85, w: 6.15, h: 5.5,
    fill: { color: C.offWhite }, shadow: makeShadow() });
  s.addShape("rect", { x: 0.35, y: 0.85, w: 6.15, h: 0.45, fill: { color: C.teal } });
  s.addText("업체 정보 자동 수집  (collect_accountants.py)", {
    x: 0.45, y: 0.85, w: 6.0, h: 0.45, margin: 0,
    fontSize: 12, fontFace: FONT, bold: true, color: C.white, valign: "middle",
  });

  // 명령어
  s.addShape("rect", { x: 0.5, y: 1.42, w: 5.9, h: 0.4, fill: { color: "1E2A36" } });
  s.addText("$ python collect_accountants.py --query \"강남 회계법인\" --count 10", {
    x: 0.6, y: 1.42, w: 5.7, h: 0.4, margin: 0,
    fontSize: 9, fontFace: "Courier New", color: "7EC8A0", valign: "middle",
  });

  // 흐름도 (세로)
  const steps8a = [
    { text: "네이버 지도 검색", color: C.navyMid },
    { text: "업체 목록 자동 수집", color: C.teal },
    { text: "상세 페이지 클릭 진입", color: C.teal },
    { text: "연락처·주소·홈페이지 추출", color: C.orange },
    { text: "홈페이지 방문 → 이메일 수집", color: C.orange },
    { text: "결과 TXT 파일 저장", color: C.green },
  ];
  steps8a.forEach((step, i) => {
    s.addShape("rect", { x: 0.55, y: 1.98 + i * 0.6, w: 5.7, h: 0.46,
      fill: { color: step.color }, shadow: makeShadow() });
    s.addText(step.text, {
      x: 0.55, y: 1.98 + i * 0.6, w: 5.7, h: 0.46, margin: 0,
      fontSize: 11, fontFace: FONT, bold: true, color: C.white, align: "center", valign: "middle",
    });
    if (i < steps8a.length - 1) {
      s.addText("↓", {
        x: 2.8, y: 2.38 + i * 0.6, w: 0.5, h: 0.2, margin: 0,
        fontSize: 10, fontFace: FONT, color: C.grayMid, align: "center",
      });
    }
  });

  // 오른쪽 — 네이버 예약
  s.addShape("rect", { x: 6.8, y: 0.85, w: 6.15, h: 5.5,
    fill: { color: C.offWhite }, shadow: makeShadow() });
  s.addShape("rect", { x: 6.8, y: 0.85, w: 6.15, h: 0.45, fill: { color: C.navyMid } });
  s.addText("네이버 예약 자동화  (naver_booking_agent.py)", {
    x: 6.9, y: 0.85, w: 6.0, h: 0.45, margin: 0,
    fontSize: 12, fontFace: FONT, bold: true, color: C.white, valign: "middle",
  });

  const cmds8 = [
    "# 예약 가능 여부 확인",
    "$ python naver_booking_agent.py --date 2026-05-30 --time 16:00",
    "",
    "# 실제 예약 버튼까지 자동 클릭",
    "$ python naver_booking_agent.py --date 2026-05-30 --time 16:00 --confirm",
  ];
  s.addShape("rect", { x: 6.95, y: 1.42, w: 5.85, h: 1.12, fill: { color: "1E2A36" } });
  s.addText(cmds8.join("\n"), {
    x: 7.05, y: 1.42, w: 5.65, h: 1.12,
    fontSize: 8.5, fontFace: "Courier New", color: "7EC8A0", valign: "middle",
  });

  const steps8b = [
    { text: "예약 페이지 자동 접속", color: C.navyMid },
    { text: "날짜·시간 조건 선택", color: C.teal },
    { text: "예약 가능 여부 확인", color: C.teal },
    { text: "예약 완료 클릭 (--confirm)", color: C.green },
  ];
  steps8b.forEach((step, i) => {
    s.addShape("rect", { x: 7.0, y: 2.68 + i * 0.62, w: 5.7, h: 0.48,
      fill: { color: step.color }, shadow: makeShadow() });
    s.addText(step.text, {
      x: 7.0, y: 2.68 + i * 0.62, w: 5.7, h: 0.48, margin: 0,
      fontSize: 11, fontFace: FONT, bold: true, color: C.white, align: "center", valign: "middle",
    });
    if (i < steps8b.length - 1) {
      s.addText("↓", {
        x: 9.5, y: 3.1 + i * 0.62, w: 0.5, h: 0.2, margin: 0,
        fontSize: 10, fontFace: FONT, color: C.grayMid, align: "center",
      });
    }
  });

  // 공통 하단 노트
  s.addShape("rect", { x: 6.8, y: 5.22, w: 6.15, h: 0.88,
    fill: { color: C.navy }, shadow: makeShadow() });
  s.addText([
    { text: "🔑  기술 포인트:", options: { bold: true, breakLine: true } },
    { text: "최초 1회 수동 로그인 후 프로필 저장 → 이후 완전 자동  |  iframe 중첩 구조 자동 탐색  |  동적 로딩 대기 자동 처리 (Playwright)", options: { fontSize: 10 } },
  ], {
    x: 6.95, y: 5.22, w: 5.85, h: 0.88,
    fontSize: 11, fontFace: FONT, color: C.white, valign: "middle",
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 9 · 구현 사례 ④ PPT 자동 생성
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "구현 사례 ④ — 보고서 · PPT 자동 생성  (text_to_pptx.py)");
  addFooter(s, 9, TOTAL);

  // LangGraph 노드 테이블
  s.addText("LangGraph 파이프라인 구성 (5-Node)", {
    x: 0.35, y: 0.88, w: 8.5, h: 0.35,
    fontSize: 13, fontFace: FONT, bold: true, color: C.navy,
  });

  const nodeRows = [
    [
      { text: "노드", options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "역할", options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT } },
    ],
    ["load_node",    "텍스트(.txt/.md) + 템플릿 PPTX 로드  (UTF-8/CP949 자동 감지)"],
    ["analyze_node", "템플릿 레이아웃 · placeholder 타입 · 마스터 폰트 분석"],
    ["outline_node", "Gemini가 슬라이드별 구성 · 레이아웃 index 자동 결정"],
    ["build_node",   "python-pptx 빌드  —  템플릿 디자인 유지한 채 내용만 교체"],
    ["save_node",    "결과 파일 검증 및 저장"],
  ];
  const nodeTableRows = nodeRows.map((row, ri) => {
    if (ri === 0) return row;
    return [
      { text: row[0], options: { fontSize: 10.5, fontFace: "Courier New", color: C.teal, fill: { color: ri % 2 === 0 ? C.offWhite : C.white }, bold: true } },
      { text: row[1], options: { fontSize: 10.5, fontFace: FONT, color: C.gray, fill: { color: ri % 2 === 0 ? C.offWhite : C.white } } },
    ];
  });
  s.addTable(nodeTableRows, {
    x: 0.35, y: 1.28, w: 8.5, h: 2.5,
    colW: [2.2, 6.3],
    border: { pt: 1, color: C.grayLt },
  });

  // 사용 패턴
  s.addText("사용 패턴", {
    x: 0.35, y: 3.92, w: 8.5, h: 0.35,
    fontSize: 12, fontFace: FONT, bold: true, color: C.navy,
  });
  const cmds9 = [
    ["# 기본 생성 (내장 디자인)",             "python text_to_pptx.py 발표내용.txt"],
    ["# 회사 템플릿 적용",                   "python text_to_pptx.py 발표내용.txt --template 회사양식.pptx"],
    ["# 슬라이드 수·출력 경로 지정",          "python text_to_pptx.py 발표내용.txt --slides 12 --output 결과.pptx"],
  ];
  cmds9.forEach(([comment, cmd], i) => {
    s.addShape("rect", { x: 0.35, y: 4.32 + i * 0.52, w: 8.5, h: 0.42, fill: { color: "1E2A36" } });
    s.addText([
      { text: comment + "\n", options: { color: "6A8FAF", fontSize: 9 } },
      { text: cmd,             options: { color: "7EC8A0", fontSize: 10 } },
    ], {
      x: 0.55, y: 4.32 + i * 0.52, w: 8.1, h: 0.42,
      fontFace: "Courier New", valign: "middle",
    });
  });

  // 오른쪽 — 특징 카드
  const features9 = [
    { title: "자동 레이아웃 선택",    desc: "Gemini가 각 슬라이드 성격에 맞는\n레이아웃 번호 자동 결정", color: C.teal },
    { title: "템플릿 디자인 보존",    desc: "기존 슬라이드 텍스트만 교체\n배경·이미지·도형 그대로 유지", color: C.navyMid },
    { title: "다국어 인코딩 지원",    desc: "UTF-8 / EUC-KR 자동 감지\n한글 문서 완벽 처리", color: C.orange },
    { title: "30초 내 완성",         desc: "텍스트 입력 → Gemini 분석\n→ PPTX 생성까지 30초", color: C.green },
  ];
  features9.forEach((f, i) => {
    const row = Math.floor(i / 2), col = i % 2;
    const x = 9.15 + col * 2.08;
    const y = 0.88 + row * 2.05;
    s.addShape("rect", { x, y, w: 1.95, h: 1.85, fill: { color: C.offWhite }, shadow: makeShadow() });
    s.addShape("rect", { x, y, w: 1.95, h: 0.38, fill: { color: f.color } });
    s.addText(f.title, {
      x, y, w: 1.95, h: 0.38, margin: 0.05,
      fontSize: 10, fontFace: FONT, bold: true, color: C.white, valign: "middle", align: "center",
    });
    s.addText(f.desc, {
      x: x + 0.08, y: y + 0.42, w: 1.8, h: 1.3,
      fontSize: 10, fontFace: FONT, color: C.gray, valign: "middle", align: "center",
    });
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 10 · 보안 및 운영 안정성
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "보안 및 운영 안정성");
  addFooter(s, 10, TOTAL);

  // 보안 테이블 (왼쪽)
  const secRows = [
    [
      { text: "항목",  options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 12, fontFace: FONT, align: "center" } },
      { text: "내용",  options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 12, fontFace: FONT } },
    ],
    ["데이터 격리",   "모든 처리가 사내 서버 내부에서 완결  —  외부 전송 없음"],
    ["접근 제어",     "에이전트별·사용자별 권한 설정으로 업무 범위 통제"],
    ["처리 이력",     "모든 작업 로그 내부 DB 보관, 언제든 감사 추적 가능"],
    ["모델 독립성",   "오픈소스 모델 사용  —  외부 벤더 정책 변경에 완전 무관"],
    ["비용 예측",     "API 종량제 아닌 서버 고정 운영비  →  예산 통제 가능"],
  ];
  const secTableRows = secRows.map((row, ri) => {
    if (ri === 0) return row;
    return row.map((cell, ci) => ({
      text: cell,
      options: {
        fontSize: 11, fontFace: FONT,
        color: ci === 0 ? C.navy : C.gray,
        fill: { color: ri % 2 === 0 ? C.offWhite : C.white },
        bold: ci === 0,
      },
    }));
  });
  s.addTable(secTableRows, {
    x: 0.35, y: 0.88, w: 8.5, h: 3.1,
    colW: [2.0, 6.5],
    border: { pt: 1, color: C.grayLt },
  });

  // 오른쪽 하이라이트 카드 3개
  const highlights = [
    { icon: "🔒", title: "인터넷 차단 환경에서도 작동", desc: "완전 온프레미스 구성으로\n네트워크 격리 환경에서도 운영 가능", color: C.navy },
    { icon: "🔄", title: "처리 실패 시 자동 재시도",    desc: "에러 감지 → 자동 재시도\n실패 시 담당자 알림으로 누락 방지", color: C.teal },
    { icon: "☁️", title: "외부 API 선택적 연동",        desc: "Gemini 등 필요 시에만 연동\n민감 데이터 처리는 항상 로컬", color: C.orange },
  ];
  highlights.forEach((h, i) => {
    s.addShape("rect", { x: 9.15, y: 0.88 + i * 1.08, w: 4.0, h: 0.95,
      fill: { color: C.offWhite }, shadow: makeShadow() });
    s.addShape("rect", { x: 9.15, y: 0.88 + i * 1.08, w: 0.55, h: 0.95, fill: { color: h.color } });
    s.addText(h.icon, {
      x: 9.15, y: 0.88 + i * 1.08, w: 0.55, h: 0.95, margin: 0,
      fontSize: 18, align: "center", valign: "middle",
    });
    s.addText([
      { text: h.title, options: { bold: true, breakLine: true, fontSize: 11 } },
      { text: h.desc,  options: { fontSize: 10, color: C.grayMid } },
    ], {
      x: 9.78, y: 0.88 + i * 1.08, w: 3.28, h: 0.95,
      fontSize: 11, fontFace: FONT, color: C.gray, valign: "middle",
    });
  });

  // 하단 — 외부 vs 로컬 비교
  s.addText("외부 클라우드 AI vs 로컬 AI 에이전트", {
    x: 0.35, y: 4.12, w: 8.5, h: 0.35,
    fontSize: 12, fontFace: FONT, bold: true, color: C.navy,
  });
  const vsRows = [
    [
      { text: "구분",         options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "외부 클라우드 AI", options: { bold: true, color: C.white, fill: { color: C.red }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "로컬 AI 에이전트", options: { bold: true, color: C.white, fill: { color: C.green }, fontSize: 11, fontFace: FONT, align: "center" } },
    ],
    ["데이터 위치", "외부 서버 저장", "사내 서버 내부"],
    ["비용 구조",   "사용량 비례 과금", "서버 고정비만"],
    ["장애 의존성", "외부 서비스에 종속", "완전 자체 운영"],
  ];
  const vsTableRows = vsRows.map((row, ri) => {
    if (ri === 0) return row;
    return row.map((cell, ci) => ({
      text: cell,
      options: {
        fontSize: 11, fontFace: FONT,
        color: ci === 0 ? C.navy : C.gray,
        fill: { color: ri % 2 === 0 ? C.offWhite : C.white },
        bold: ci === 0, align: ci === 0 ? "left" : "center",
      },
    }));
  });
  s.addTable(vsTableRows, {
    x: 0.35, y: 4.52, w: 8.5, h: 1.5,
    colW: [2.2, 3.15, 3.15],
    border: { pt: 1, color: C.grayLt },
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 11 · 기대 효과
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "기대 효과");
  addFooter(s, 11, TOTAL);

  // 수치 테이블
  const effRows = [
    [
      { text: "항목",       options: { bold: true, color: C.white, fill: { color: C.navy }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "현재",       options: { bold: true, color: C.white, fill: { color: C.red }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "도입 후",    options: { bold: true, color: C.white, fill: { color: C.green }, fontSize: 11, fontFace: FONT, align: "center" } },
      { text: "개선율",     options: { bold: true, color: C.white, fill: { color: C.gold }, fontSize: 11, fontFace: FONT, align: "center", color: C.navy } },
    ],
    ["문서 1건 변환 시간",  "5~15분 수동 작업",         "30초 이내 자동 처리",   "95% 단축"],
    ["외부 양식 통합",      "카드사별 수동 컬럼 정리",   "자동 감지·변환",        "100% 자동화"],
    ["웹 데이터 수집",      "반나절 수작업",             "완전 무인 처리",        "100% 자동화"],
    ["보고서·PPT 작성",    "2~3시간 소요",              "수분 내 완성",          "90% 단축"],
    ["야간·주말 처리",      "불가 (인력 필요)",          "24시간 무인 처리",      "무한 확장"],
    ["오류 발생률",         "3~5% (수동 오입력)",        "1% 미만",              "80% 감소"],
  ];
  const effTableRows = effRows.map((row, ri) => {
    if (ri === 0) return row;
    return row.map((cell, ci) => ({
      text: cell,
      options: {
        fontSize: 11, fontFace: FONT,
        color: ci === 3 ? C.navy : (ci === 0 ? C.navy : C.gray),
        fill: { color: ri % 2 === 0 ? C.offWhite : C.white },
        bold: ci === 0 || ci === 3,
        align: ci === 0 ? "left" : "center",
      },
    }));
  });
  s.addTable(effTableRows, {
    x: 0.35, y: 0.88, w: 12.6, h: 3.5,
    colW: [3.0, 3.2, 3.2, 3.2],
    border: { pt: 1, color: C.grayLt },
  });

  // 정성적 효과 카드 4개
  const qualItems = [
    { icon: "🎯", title: "핵심 업무 집중",   desc: "단순 반복에서 해방 → 가치 창출 업무에 집중" },
    { icon: "⚡", title: "대응 속도 향상",   desc: "빠른 처리로 고객·내부 요청 즉시 대응 가능" },
    { icon: "💡", title: "기술 자산 확보",   desc: "사내 AI 인프라 구축으로 장기 경쟁력 강화" },
    { icon: "📈", title: "인력 효율 극대화", desc: "인력 충원 없이 처리 용량 무한 확장 가능" },
  ];
  qualItems.forEach((item, i) => {
    const x = 0.35 + i * 3.22;
    s.addShape("rect", { x, y: 4.52, w: 3.0, h: 1.38,
      fill: { color: C.offWhite }, shadow: makeShadow() });
    s.addShape("rect", { x, y: 4.52, w: 3.0, h: 0.42, fill: { color: C.navy } });
    s.addText(item.icon + "  " + item.title, {
      x: x + 0.1, y: 4.52, w: 2.8, h: 0.42, margin: 0,
      fontSize: 11, fontFace: FONT, bold: true, color: C.white, valign: "middle",
    });
    s.addText(item.desc, {
      x: x + 0.1, y: 4.98, w: 2.8, h: 0.85,
      fontSize: 11, fontFace: FONT, color: C.gray, valign: "middle",
    });
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 12 · 구축 로드맵
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.white };
  addHeader(s, "구축 로드맵");
  addFooter(s, 12, TOTAL);

  const phases = [
    {
      phase: "Phase 1",  period: "1~2개월",
      title: "기반 구축",
      items: ["GPU 서버 환경 구성", "vLLM + 로컬 LLM 설치", "기본 에이전트 구동 테스트", "텔레그램 봇 초기 연동"],
      color: C.navyMid,
    },
    {
      phase: "Phase 2",  period: "2~4개월",
      title: "핵심 업무 자동화",
      items: ["문서 변환 에이전트 완성", "웹 수집 에이전트 완성", "PPT 생성 파이프라인 완성", "실무 검증 및 고도화"],
      color: C.teal,
    },
    {
      phase: "Phase 3",  period: "4~6개월",
      title: "확장 및 연계",
      items: ["에이전트 간 연계 워크플로우", "스케줄 자동 실행 구성", "결과 알림 시스템 완성", "멀티 에이전트 병렬 처리"],
      color: C.orange,
    },
    {
      phase: "Phase 4",  period: "6개월 이후",
      title: "자립 운영",
      items: ["내부 운영 인력 교육 완료", "신규 에이전트 자체 개발", "전사 통합 플랫폼 구성", "지속 개선 체계 확립"],
      color: C.green,
    },
  ];

  // 상단 타임라인 바
  s.addShape("rect", { x: 0.35, y: 1.05, w: 12.6, h: 0.08, fill: { color: C.grayLt } });
  phases.forEach((p, i) => {
    const x = 0.35 + i * 3.22;
    // 원
    s.addShape("ellipse", { x: x + 1.3, y: 0.85, w: 0.48, h: 0.48, fill: { color: p.color } });
    s.addText(String(i + 1), {
      x: x + 1.3, y: 0.85, w: 0.48, h: 0.48, margin: 0,
      fontSize: 14, fontFace: FONT, bold: true, color: C.white, align: "center", valign: "middle",
    });
  });

  phases.forEach((p, i) => {
    const x = 0.35 + i * 3.22;
    // 카드
    s.addShape("rect", { x, y: 1.42, w: 3.0, h: 4.95,
      fill: { color: C.offWhite }, shadow: makeShadow() });
    s.addShape("rect", { x, y: 1.42, w: 3.0, h: 0.72, fill: { color: p.color } });
    s.addText([
      { text: p.phase, options: { bold: true, breakLine: true, fontSize: 13 } },
      { text: p.period, options: { fontSize: 10, italic: true } },
    ], {
      x: x + 0.1, y: 1.42, w: 2.8, h: 0.72, margin: 0,
      fontFace: FONT, color: C.white, valign: "middle",
    });
    s.addText(p.title, {
      x: x + 0.1, y: 2.2, w: 2.8, h: 0.42,
      fontSize: 13, fontFace: FONT, bold: true, color: p.color, valign: "middle",
    });
    const bulletItems = p.items.map((item, ii) => ({
      text: item,
      options: { bullet: true, breakLine: ii < p.items.length - 1, fontSize: 11, fontFace: FONT, color: C.gray },
    }));
    s.addText(bulletItems, {
      x: x + 0.15, y: 2.68, w: 2.7, h: 3.5, valign: "top",
    });

    // 화살표 (마지막 제외)
    if (i < phases.length - 1) {
      s.addText("→", {
        x: x + 3.02, y: 3.5, w: 0.18, h: 0.4, margin: 0,
        fontSize: 18, fontFace: FONT, color: C.grayMid, align: "center",
      });
    }
  });
}

// ════════════════════════════════════════════════════════════════
// Slide 13 · 결론 및 비전
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  s.background = { color: C.navy };

  // 상단 골드 바
  s.addShape("rect", { x: 0, y: 0, w: 13.3, h: 0.18, fill: { color: C.gold } });

  // 타이틀
  s.addText("결론 및 향후 비전", {
    x: 0.5, y: 0.3, w: 12.3, h: 0.55,
    fontSize: 22, fontFace: FONT, bold: true, color: C.white, valign: "middle",
  });

  // 왼쪽 — 구현 완료 박스
  s.addShape("rect", { x: 0.35, y: 1.0, w: 6.15, h: 5.55,
    fill: { color: "253F7A" }, shadow: makeShadow() });
  s.addShape("rect", { x: 0.35, y: 1.0, w: 6.15, h: 0.48, fill: { color: C.gold } });
  s.addText("✅  현재 구현 완료된 자동화 스크립트", {
    x: 0.45, y: 1.0, w: 6.0, h: 0.48, margin: 0,
    fontSize: 12, fontFace: FONT, bold: true, color: C.navy, valign: "middle",
  });

  const scripts = [
    ["gemini_ocr.py",              "이미지 OCR 자동화"],
    ["pdf_extractor.py",           "PDF 텍스트 추출"],
    ["xml-pdf_converter_excel.py", "전자문서 Excel 변환"],
    ["creditcard_to_douzone.py",   "다중 카드사 내역 변환 (9개사)"],
    ["collect_accountants.py",     "브라우저 기반 업체 정보 수집"],
    ["naver_booking_agent.py",     "네이버 예약 자동화"],
    ["text_to_pptx.py",           "텍스트 → PPT 자동 생성"],
  ];
  scripts.forEach(([name, desc], i) => {
    s.addText([
      { text: "✓  ", options: { color: C.gold, bold: true, fontSize: 12 } },
      { text: name + "  ", options: { color: "A0C8FF", bold: true, fontSize: 10.5, fontFace: "Courier New" } },
      { text: "— " + desc, options: { color: "B8D0F0", fontSize: 10.5 } },
    ], {
      x: 0.5, y: 1.58 + i * 0.58, w: 5.9, h: 0.5,
      fontFace: FONT, valign: "middle",
    });
    if (i < scripts.length - 1) {
      s.addShape("rect", { x: 0.5, y: 2.04 + i * 0.58, w: 5.9, h: 0.01, fill: { color: "304060" } });
    }
  });

  // 오른쪽 — 향후 비전
  s.addShape("rect", { x: 6.8, y: 1.0, w: 6.15, h: 5.55,
    fill: { color: "253F7A" }, shadow: makeShadow() });
  s.addShape("rect", { x: 6.8, y: 1.0, w: 6.15, h: 0.48, fill: { color: C.teal } });
  s.addText("🚀  향후 발전 방향", {
    x: 6.9, y: 1.0, w: 6.0, h: 0.48, margin: 0,
    fontSize: 12, fontFace: FONT, bold: true, color: C.white, valign: "middle",
  });

  const visions = [
    { num: "01", title: "멀티 에이전트 협업",   desc: "여러 에이전트가 역할을 나눠 대형 업무를 병렬 처리 — 처리 속도 N배 향상" },
    { num: "02", title: "텔레그램 봇 통합",     desc: "메시지 한 줄로 모든 에이전트 호출 — 언제 어디서나 업무 지시 가능" },
    { num: "03", title: "스케줄 자동 실행",     desc: "지정 시간에 에이전트 자동 구동 및 결과 리포트 — 무인 야간 처리" },
    { num: "04", title: "전사 통합 플랫폼",     desc: "모든 에이전트를 하나의 대시보드에서 관리 · 모니터링 · 신규 추가" },
  ];
  visions.forEach((v, i) => {
    s.addShape("rect", { x: 6.95, y: 1.6 + i * 1.18, w: 5.85, h: 1.0,
      fill: { color: "1A2F5A" }, shadow: makeShadow() });
    s.addShape("rect", { x: 6.95, y: 1.6 + i * 1.18, w: 0.55, h: 1.0, fill: { color: C.gold } });
    s.addText(v.num, {
      x: 6.95, y: 1.6 + i * 1.18, w: 0.55, h: 1.0, margin: 0,
      fontSize: 13, fontFace: FONT, bold: true, color: C.navy, align: "center", valign: "middle",
    });
    s.addText([
      { text: v.title, options: { bold: true, breakLine: true, fontSize: 12 } },
      { text: v.desc,  options: { fontSize: 10, color: "B0C8E8" } },
    ], {
      x: 7.58, y: 1.6 + i * 1.18, w: 5.14, h: 1.0,
      fontSize: 12, fontFace: FONT, color: C.white, valign: "middle",
    });
  });

  // 하단 태그라인
  s.addShape("rect", { x: 0, y: 6.72, w: 13.3, h: 0.78, fill: { color: C.gold } });
  s.addText("AI 에이전트는 도구가 아니라, 함께 일하는 동료입니다", {
    x: 0.5, y: 6.72, w: 12.3, h: 0.78, margin: 0,
    fontSize: 18, fontFace: FONT, bold: true, color: C.navy, align: "center", valign: "middle",
  });
}

// ════════════════════════════════════════════════════════════════
// 저장
// ════════════════════════════════════════════════════════════════
pres.writeFile({ fileName: "C:\\Users\\lkh\\langgraph-agent\\ppt\\AI_Agent_Automation_Proposal.pptx" })
  .then(() => console.log("✅  저장 완료: ppt/AI_Agent_Automation_Proposal.pptx"))
  .catch(e => { console.error("❌ 오류:", e); process.exit(1); });
