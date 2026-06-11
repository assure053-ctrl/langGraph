# Korean Law MCP 서버 시작 스크립트
# 사용법: .\start_server.ps1

$env:LAW_OC = "cngone1"
$SERVER_DIR = "C:\Users\lkh\Desktop\korean-law-mcp-main\korean-law-mcp-main"
$PORT = 8000

Write-Host "Korean Law MCP 서버 시작 중... (포트: $PORT)" -ForegroundColor Green
Write-Host "종료: Ctrl+C" -ForegroundColor Yellow

Set-Location $SERVER_DIR
node build/index.js --mode http --port $PORT
