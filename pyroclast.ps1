# Start or stop the Pyroclast server (text, pictures, tools).
#   -Model   nemochonk (NemoChonk Nano 95B), qwen4 (Qwen4 35B-A3B, 8-bit), qwen4-4bit, qwen4-3bit, muse (Muse Glimmer 1.5 30B Unbound) or muse-int4 (the official INT4 file)
#   start    http://127.0.0.1:8083/v1 (also 8082, where opencode's engine-switch plugin looks what is running)
#   stop     stop whatever engine is running
#   status   print what is running
# Only one engine fits in VRAM and RAM, so a running one is stopped first (engines\nemochonk.ps1 does that for all of them).
param([ValidateSet('start', 'stop', 'status')][string]$Do = 'start', [ValidateSet('nemochonk', 'qwen4', 'qwen4-4bit', 'qwen4-3bit', 'muse', 'muse-int4')][string]$Model = 'nemochonk')
$ErrorActionPreference = 'Continue'
$AI   = Split-Path -Parent $PSScriptRoot
$EXE  = "$PSScriptRoot\target\release\pyroclast.exe"
$LOGS = "$PSScriptRoot\logs"
$LABEL = @{ 'nemochonk' = 'NemoChonk Nano 95B MXFP4_MOE'; 'qwen4' = 'Qwen4 35B-A3B UD-Q8_K_XL'; 'qwen4-4bit' = 'Qwen4 35B-A3B UD-Q4_K_XL'; 'qwen4-3bit' = 'Qwen4 35B-A3B UD-Q3_K_XL'; 'muse' = 'Muse Glimmer 1.5 30B Q4_K_M'; 'muse-int4' = 'Muse Glimmer 1.5 30B INT4' }[$Model]
$FILE = @{ 'nemochonk' = 'NemoChonk'; 'qwen4' = 'UD-Q8_K_XL'; 'qwen4-4bit' = 'UD-Q4_K_XL'; 'qwen4-3bit' = 'UD-Q3_K_XL'; 'muse' = 'Muse-Glimmer-1.5-30B-Unbound'; 'muse-int4' = 'Muse-Glimmer-1.5-30B-INT4' }[$Model]  # part of the running model's name
# [nemochonk], [qwen4], [qwen4-4bit], [qwen4-3bit], [muse], [muse-int4]: the names opencode's avalon-speed plugin knows; it shows these lines as pop-ups (starting, ready, failed)
function Say($m) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [$Model] $m"; $line; Add-Content -Path "$AI\engines\engines.log" -Value $line -Encoding utf8 }
# While the model loads, /health answers with code 503, which Invoke-RestMethod treats as an error: the answer is in ErrorDetails then.
function Health {
  $h = $null
  try { $h = Invoke-RestMethod 'http://127.0.0.1:8083/health' -TimeoutSec 3 } catch { $b = $_.ErrorDetails.Message; if ($b) { try { $h = ConvertFrom-Json $b } catch { } } }
  if ($h.engine -eq 'pyroclast') { return $h }
  return $null
}

# The ports are free at once, but Windows needs a moment to take back ~70 GB of RAM: wait for that too.
function StopAll {
  & powershell -NoProfile -ExecutionPolicy Bypass -File "$AI\engines\nemochonk.ps1" -Engine stop
  for ($i = 0; $i -lt 60; $i++) { if (-not (Get-Process pyroclast -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $EXE })) { return }; Start-Sleep -Milliseconds 500 }
  Say 'the old Pyroclast process has not ended after 30 s'
}

# The live display (tools\monitor.py): one window, however often this is called. PYROCLAST_MONITOR=0 switches it off.
function OpenMonitor {
  if ($env:PYROCLAST_MONITOR -eq '0') { return }
  try { Start-Process -FilePath (Get-Command pythonw.exe -ErrorAction Stop).Source -ArgumentList "`"$PSScriptRoot\tools\monitor.py`" --open" -ErrorAction Stop }
  catch { Say "the live display could not be opened: $_" }
}

$h = Health
if ($Do -eq 'status') { if ($h) { "running: pyroclast ($($h.status)) $($h.model)" } else { & "$AI\engines\nemochonk.ps1" -Engine status }; exit 0 }
if ($Do -eq 'stop') { StopAll; exit 0 }
if ($h -and $h.model -like "*$FILE*") { OpenMonitor; Say "already running ($($h.status))"; exit 0 }
if (-not (Test-Path -LiteralPath $EXE)) { Say "not built: $EXE (run cargo build --release in $PSScriptRoot)"; exit 1 }

StopAll
$null = New-Item -ItemType Directory -Force $LOGS
foreach ($f in 'server', 'engine') { if (Test-Path -LiteralPath "$LOGS\$f.log") { Move-Item -LiteralPath "$LOGS\$f.log" -Destination "$LOGS\$f.prev.log" -Force } }
Say "starting Pyroclast ($LABEL) on http://127.0.0.1:8083/v1"
$p = Start-Process -FilePath $EXE -ArgumentList "serve --model $Model" -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
     -RedirectStandardOutput "$LOGS\server.log" -RedirectStandardError "$LOGS\engine.log"
$null = $p.Handle
OpenMonitor
for ($i = 0; $i -lt 300; $i++) {
  Start-Sleep 1
  if ($p.HasExited) { Say "exited during start (code $($p.ExitCode)); see Pyroclast\logs\engine.log"; Get-Content "$LOGS\engine.log" -Tail 8; exit 1 }
  $h = Health
  if ($h -and $h.status -eq 'ok') { Say "ready after $($i + 1) s (Pyroclast, context $($h.max_ctx)$(if ($h.total_experts) { ", $($h.vram_experts) of $($h.total_experts) experts in VRAM" }))"; exit 0 }
}
Say 'not ready after 5 min'; exit 1
