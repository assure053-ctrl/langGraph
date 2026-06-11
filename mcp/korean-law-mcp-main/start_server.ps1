# Korean Law MCP Server - HTTP 모드 시작 스크립트
# .env 파일에 LAW_API_KEY를 설정한 후 실행하세요.

$env:HTTP_MODE = "1"
$env:PORT = "8096"

Write-Host "Korean Law MCP Server starting on http://localhost:8096" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow

python -m src.main
