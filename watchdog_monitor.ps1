# watchdog_monitor.ps1
# slack_main_bots.py (llm / agent watchdog)가 죽어있으면 자동 재시작
# Windows 작업 스케줄러에 의해 5분마다 실행됨

$BaseDir     = "C:\langgraph-agent"
$PythonExe   = "C:\Users\lkh\AppData\Local\Programs\Python\Python312\python.exe"
$WatchdogScript = "$BaseDir\slack_main_bots.py"
$LogFile     = "$BaseDir\watchdog_monitor.log"

function Write-Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts $msg" | Out-File -FilePath $LogFile -Append -Encoding utf8
}

function Check-And-Restart($botKey, $label) {
    $running = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "slack_main_bots\.py" -and $_.CommandLine -match $botKey }

    if ($running) {
        Write-Log "[OK] $label watchdog 실행 중 (PID: $($running.ProcessId))"
    } else {
        Write-Log "[WARN] $label watchdog 미실행 감지 → 재시작 시도"
        try {
            Start-Process -FilePath $PythonExe `
                -ArgumentList $WatchdogScript, $botKey `
                -WorkingDirectory $BaseDir `
                -WindowStyle Hidden
            Start-Sleep -Seconds 5
            $check = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
                Where-Object { $_.CommandLine -match "slack_main_bots\.py" -and $_.CommandLine -match $botKey }
            if ($check) {
                Write-Log "[OK] $label watchdog 재시작 성공 (PID: $($check.ProcessId))"
            } else {
                Write-Log "[ERROR] $label watchdog 재시작 후에도 프로세스 없음 - 확인 필요"
            }
        } catch {
            Write-Log "[ERROR] $label watchdog 재시작 실패: $_"
        }
    }
}

# llm 봇 (cngone_llm) 체크
Check-And-Restart "llm" "LLM"

# agent 봇 (cngone_agent) 체크
Check-And-Restart "agent" "Agent"
