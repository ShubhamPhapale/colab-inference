# One-shot Windows setup for the Colab/Kaggle Qwen3.8-27B server (macOS/Linux: setup.sh).
#   powershell -ExecutionPolicy Bypass -File $HOME\colab-inference\clients\setup.ps1
#   $env:QWEN_URL='your-name.ngrok-free.app'; $env:QWEN_KEY='...'; powershell -ExecutionPolicy Bypass -File setup.ps1
# Adds the shortcuts qopencode, qclaude, qcodex and qpi. Your own client configs stay as they are: each
# shortcut passes the Qwen settings for its own launch only. Safe to re-run: press Enter to keep the
# current URL/key; files are backed up only when the setup changes them.
#
# The server URL and key live in your user environment variables COLAB_QWEN_URL and COLAB_QWEN_KEY,
# which every shortcut reads. Cloudflare fallback URL (new each run)? Run:  qurl <new-url>
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Ctx = if ($env:CTX) { $env:CTX } else { '49152' }   # context from the READY banner
$Utf8 = New-Object System.Text.UTF8Encoding $false   # no BOM: Codex's TOML parser rejects one

function Write-Utf8($Path, $Text) {
    New-Item -ItemType Directory -Force -Path (Split-Path $Path) | Out-Null
    [IO.File]::WriteAllText($Path, $Text, $Utf8)
}
function Backup($Path) {
    if (Test-Path $Path) {
        Copy-Item $Path "$Path.bak.$([DateTimeOffset]::Now.ToUnixTimeSeconds())"
        Write-Host "backed up $Path"
    }
}

# current values, so a re-run can keep them
$OldUrl = [Environment]::GetEnvironmentVariable('COLAB_QWEN_URL', 'User')
$OldKey = [Environment]::GetEnvironmentVariable('COLAB_QWEN_KEY', 'User')

$Url = $env:QWEN_URL; $Key = $env:QWEN_KEY
if (-not $Url) {
    $hint = if ($OldUrl) { " [Enter = $OldUrl]" } else { '' }
    $Url = Read-Host "Server URL or ngrok domain$hint"
    if (-not $Url) { $Url = $OldUrl }
}
if (-not $Key) {
    $hint = if ($OldKey) { ' [Enter = keep current]' } else { '' }
    $secure = Read-Host "API key, the QWEN_API_KEY notebook secret$hint (hidden)" -AsSecureString
    $Key = [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
    if (-not $Key) { $Key = $OldKey }
}
if (-not $Url -or -not $Key) { throw 'URL and key are required' }
$Url = $Url.Trim().TrimEnd('/')
if ($Url.EndsWith('/v1')) { $Url = $Url.Substring(0, $Url.Length - 3).TrimEnd('/') }
if ($Url -notmatch '^https?://') { $Url = "https://$Url" }

# 1) key + URL as user environment variables (the single source of truth)
foreach ($pair in @(@('COLAB_QWEN_URL', $Url), @('COLAB_QWEN_KEY', $Key))) {
    [Environment]::SetEnvironmentVariable($pair[0], $pair[1], 'User')
    [Environment]::SetEnvironmentVariable($pair[0], $pair[1], 'Process')
}

# 2) PowerShell shortcuts, in the profile of both Windows PowerShell 5.1 and PowerShell 7.
#    Any previous colab-inference block is replaced, so re-runs pick up fixes.
$Block = @'
# --- colab-inference (Qwen3.8-27B on Colab/Kaggle) ---
function _QwenTailscale {   # path of the Tailscale CLI, if installed
    $c = Get-Command tailscale -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe'
    if (Test-Path $p) { return $p }
}
function _QwenContext($Url) {   # context size the server at $Url reports, or $null
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri "$Url/v1/models" `
            -Headers @{ Authorization = "Bearer $env:COLAB_QWEN_KEY"; 'ngrok-skip-browser-warning' = '1' }
        $m = [regex]::Match($r.Content, '"(n_ctx|max_model_len)":(\d+)')
        if ($m.Success) { return [int]$m.Groups[2].Value }
    } catch {}
}
function qservers {   # servers that answer, best (largest context) first
    $cands = @([pscustomobject]@{ Name = 'public'; Url = $env:COLAB_QWEN_URL; Rank = 1 })
    $ts = _QwenTailscale
    if ($ts) {
        try {
            $st = (& $ts status --json) | Out-String | ConvertFrom-Json
            foreach ($peer in $st.Peer.PSObject.Properties.Value) {
                $name = ($peer.DNSName -split '\.')[0]
                if ($name -like 'qwen-*' -and $peer.Online) {
                    $cands += [pscustomobject]@{ Name = $name; Url = "http://$($peer.TailscaleIPs[0]):8091"; Rank = 0 }
                }
            }
        } catch {}
    }
    $found = foreach ($c in $cands) {
        $ctx = _QwenContext $c.Url
        if ($ctx) { [pscustomobject]@{ Context = $ctx; Name = $c.Name; Url = $c.Url; Rank = $c.Rank } }
    }
    $found | Sort-Object @{ Expression = 'Context'; Descending = $true }, Rank | Select-Object Context, Name, Url
}
function _QwenPick {   # best server, or the first whose name contains $env:QWEN_SERVER
    $best = qservers | Where-Object { -not $env:QWEN_SERVER -or $_.Name -like "*$env:QWEN_SERVER*" } | Select-Object -First 1
    if ($best) {
        Write-Host "qwen: $($best.Name) ($($best.Url)), context $($best.Context)"
        return $best
    }
    $ctx = if ($env:QWEN_CTX) { [int]$env:QWEN_CTX } else { 49152 }
    Write-Host "qwen: no server answered; trying $env:COLAB_QWEN_URL"
    [pscustomobject]@{ Context = $ctx; Name = 'public'; Url = $env:COLAB_QWEN_URL }
}
function _QwenPython {   # a real Python 3 (not the Microsoft Store shortcut), as Exe + Args
    if (Get-Command py -ErrorAction SilentlyContinue) { return [pscustomobject]@{ Exe = 'py'; Args = @('-3') } }
    $p = Get-Command python -All -ErrorAction SilentlyContinue | Where-Object { $_.Source -notlike '*\WindowsApps\*' } | Select-Object -First 1
    if ($p) { return [pscustomobject]@{ Exe = $p.Source; Args = @() } }
}
function _QwenHello($Port) {
    try {
        $u = "http://127.0.0.1:$Port/router/hello?server=$env:QWEN_SERVER"
        return (Invoke-WebRequest -UseBasicParsing -TimeoutSec 30 -Uri $u).Content.Trim()
    } catch { return $null }
}
function _QwenRoute {   # point this launch at the local router (qwen-router.py), started if needed. It sends each
                        # conversation to the server that has it cached, new ones (subagents too) to the idle server,
                        # and never more to a server than fits. $env:QWEN_ROUTER='0': straight to one server.
    param([string]$client = '')   # pi, claude, codex, opencode; others: a client the router knows nothing about
    $py = _QwenPython
    $port = if ($env:QWEN_ROUTER_PORT) { $env:QWEN_ROUTER_PORT } else { '18091' }
    $cfg = Join-Path $HOME '.config\colab-qwen'
    if ($env:QWEN_ROUTER -ne '0' -and $env:QWEN_RELAY -ne '0' -and $py) {
        $script = Join-Path $cfg 'qwen-router.py'
        $want = [regex]::Match((Get-Content $script -Raw), '(?m)^VERSION = "(.*)"').Groups[1].Value
        $r = _QwenHello $port
        if (-not $r -or ($r -split ' ')[0] -ne $want) {
            if ($r) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 -Uri "http://127.0.0.1:$port/router/quit" | Out-Null } catch {} }
            $argv = $py.Args + @($script, '--port', $port)
            Start-Process -FilePath $py.Exe -ArgumentList ($argv | ForEach-Object { '"' + $_ + '"' }) -WindowStyle Hidden
            $r = $null
            for ($i = 0; $i -lt 100 -and -not $r; $i++) { Start-Sleep -Milliseconds 100; $r = _QwenHello $port }
        }
        if ($r) {
            $ver, $ctx, $names = $r -split ' ', 3
            $l = $null
            try { $l = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 30 -Uri "http://127.0.0.1:$port/router/launch?server=$env:QWEN_SERVER&client=$client").Content.Trim() } catch {}
            $lid, $home, $lctx = "$l" -split ' ', 3
            if ($lid -and $lid -ne '-') {
                Write-Host "qwen: this session on $home, context $lctx (servers: $names; subagents go to whichever is free)"
                return [pscustomobject]@{ Context = [int]$lctx; Name = $home; Url = "http://127.0.0.1:$port/l/$lid"; Launch = $lid; Port = $port }
            }
            $ctx = if ($env:QWEN_CTX) { [int]$env:QWEN_CTX } else { 49152 }
            $url = "http://127.0.0.1:$port" + $(if ($env:QWEN_SERVER) { "/s/$env:QWEN_SERVER" } else { '' })
            Write-Host "qwen: no server answers yet; the router keeps looking"
            return [pscustomobject]@{ Context = $ctx; Name = 'router'; Url = $url }
        }
        Write-Host "qwen: router did not start (see $cfg\router.log); connecting directly"
    }
    return _QwenPick
}
function _QwenDone($s) {   # tell the router this launch ended, so its server counts as free; the router keeps running
    if ($s.Launch) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Uri "http://127.0.0.1:$($s.Port)/router/done?launch=$($s.Launch)" | Out-Null } catch {} }
}
function _QwenWithEnv($Vars, [scriptblock]$Run) {   # run with extra environment variables, then restore
    $saved = @{}
    foreach ($k in $Vars.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
        [Environment]::SetEnvironmentVariable($k, [string]$Vars[$k], 'Process')
    }
    try { & $Run } finally { foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') } }
}
function qctx { (_QwenPick 6>$null).Context }
function qclaude {   # Claude Code on the best server; plain `claude` is unchanged
    $s = _QwenRoute claude
    $vars = @{   # same settings as clients/claude-code.sh
        ANTHROPIC_BASE_URL             = $s.Url   # no /v1: Claude Code adds /v1/messages
        ANTHROPIC_AUTH_TOKEN           = $env:COLAB_QWEN_KEY
        ANTHROPIC_MODEL                = 'qwen3.8-27b'
        ANTHROPIC_DEFAULT_OPUS_MODEL   = 'qwen3.8-27b'
        ANTHROPIC_DEFAULT_SONNET_MODEL = 'qwen3.8-27b'
        ANTHROPIC_DEFAULT_HAIKU_MODEL  = 'qwen3.8-27b'
        CLAUDE_CODE_SUBAGENT_MODEL     = 'qwen3.8-27b'
        CLAUDE_CODE_MAX_CONTEXT_TOKENS = $s.Context   # without it Claude Code assumes 1M and never auto-compacts
        CLAUDE_CODE_MAX_OUTPUT_TOKENS  = '8192'       # replies up to 8k; also sets the compaction buffer (see /context)
        API_TIMEOUT_MS                 = '900000'     # long prompts take a while on a T4
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = '1'
    }
    $a = $args
    try { _QwenWithEnv $vars { claude --effort medium @a } }   # a later `qclaude --effort xhigh` or /effort overrides it
    finally { _QwenDone $s }
}
function qcodex {   # Codex on the best server; plain `codex` is unchanged
    $s = _QwenRoute codex
    $compact = [int]($s.Context * 0.8)   # compact at 80% of this server: Codex's defaults are set for its own models
    try { codex -p colab -c "model_providers.colab.base_url=$($s.Url)/v1" -c "model_context_window=$($s.Context)" -c "model_auto_compact_token_limit=$compact" @args }
    finally { _QwenDone $s }
}
function qopencode {   # opencode on the best server; plain `opencode` is unchanged
    $s = _QwenRoute opencode
    $a = $args
    $vars = @{ OPENCODE_CONFIG = (Join-Path $HOME '.config\colab-qwen\opencode.jsonc'); COLAB_QWEN_URL = $s.Url; QWEN_CTX = $s.Context }
    try { _QwenWithEnv $vars { opencode @a } } finally { _QwenDone $s }
}
function qpi {   # pi on the best server; plain `pi` is unchanged
    $s = _QwenRoute pi
    $cfg = Join-Path $HOME '.config\colab-qwen'
    try {
        node (Join-Path $cfg 'pi-models.mjs') (Join-Path $cfg 'pi.models.json') $s.Url $s.Context "colab-$PID"
        if ($LASTEXITCODE -eq 0) { pi --model "colab-$PID/qwen3.8-27b" --thinking medium @args }   # its own provider entry
    } finally { _QwenDone $s }
}
function qrun {   # any other client: qrun <command> [args...]; the command reads QWEN_BASE_URL, QWEN_API_KEY, QWEN_MODEL, QWEN_CTX
    if (-not $args) { Write-Host 'usage: qrun <command> [args...]'; return }
    $s = _QwenRoute
    $cmd, $rest = $args
    $vars = @{ QWEN_BASE_URL = $s.Url; QWEN_API_KEY = $env:COLAB_QWEN_KEY; QWEN_MODEL = 'qwen3.8-27b'; QWEN_CTX = $s.Context }
    try { _QwenWithEnv $vars { & $cmd @rest } } finally { _QwenDone $s }
}
function qcheck {
    $list = qservers
    if (-not $list) { Write-Host 'no server answered (notebook not READY yet, wrong key, or wrong URL: qurl <url>)'; return }
    Write-Host 'servers, best first:'
    $list | Format-Table -AutoSize | Out-String | Write-Host
}
function qurl {   # qurl https://<new>.trycloudflare.com   -> point the public URL at a new server URL
    param([string]$Url)
    if (-not $Url) { return $env:COLAB_QWEN_URL }
    $u = $Url.Trim().TrimEnd('/')
    if ($u.EndsWith('/v1')) { $u = $u.Substring(0, $u.Length - 3).TrimEnd('/') }
    if ($u -notmatch '^https?://') { $u = "https://$u" }
    [Environment]::SetEnvironmentVariable('COLAB_QWEN_URL', $u, 'User')
    $env:COLAB_QWEN_URL = $u
    Write-Host "COLAB_QWEN_URL=$u"; qcheck
}
# --- end colab-inference ---
'@
$Docs = [Environment]::GetFolderPath('MyDocuments')
$Profiles = @((Join-Path $Docs 'WindowsPowerShell\profile.ps1'), (Join-Path $Docs 'PowerShell\profile.ps1'))
foreach ($p in $Profiles) {
    $old = if (Test-Path $p) { [IO.File]::ReadAllText($p) } else { '' }
    $kept = [regex]::Replace($old, '(?s)# --- colab-inference.*?# --- end colab-inference ---\r?\n?', '').TrimEnd()
    $new = (@($kept, $Block) | Where-Object { $_ }) -join "`r`n`r`n"
    if ($new -ne $old) { Backup $p; Write-Utf8 $p $new }   # touched only if the block changed
}

# 3) the client configs the shortcuts pass to each launch, in ~/.config/colab-qwen.
#    Earlier versions of this setup replaced ~/.config/opencode/opencode.jsonc; move that copy aside.
$Cfg = Join-Path $HOME '.config\colab-qwen'
New-Item -ItemType Directory -Force -Path $Cfg | Out-Null
Copy-Item (Join-Path $Here 'opencode.jsonc'), (Join-Path $Here 'pi.models.json'), (Join-Path $Here 'pi-models.mjs'),
    (Join-Path $Here 'qwen-router.py') $Cfg
$Ocg = Join-Path $HOME '.config\opencode\opencode.jsonc'
if ((Test-Path $Ocg) -and ((Get-Content $Ocg -TotalCount 1) -match '^// (opencode config, written by clients/setup|Mac: (save as )?~/.config/opencode)')) {
    Move-Item $Ocg "$Ocg.bak.$([DateTimeOffset]::Now.ToUnixTimeSeconds())"
    Write-Host "moved aside the opencode config an earlier version of this setup wrote ($Ocg.bak.*);"
    Write-Host "  plain opencode now uses your own settings. Had a config of your own before? Restore it from the oldest $Ocg.bak.*"
}

# 4) Codex: a "colab" profile in its own file, ~/.codex/colab.config.toml, so your default Codex
#    setup stays the default. qcodex passes the current URL on every run; base_url here is the fallback.
$Cx = Join-Path $HOME '.codex\colab.config.toml'
$text = [regex]::Replace([IO.File]::ReadAllText((Join-Path $Here 'codex-colab.config.toml')),
    '(?m)^base_url = .*$', "base_url = `"$Url/v1`" # colab-inference")
Write-Utf8 $Cx $text

# 5) pi: a "colab" provider in ~/.pi/agent/models.json; your other providers are kept.
#    qpi rewrites it with the server it picks on every launch.
if (Get-Command node -ErrorAction SilentlyContinue) {
    $PiDir = if ($env:PI_CODING_AGENT_DIR) { $env:PI_CODING_AGENT_DIR } else { Join-Path $HOME '.pi\agent' }
    $Pim = Join-Path $PiDir 'models.json'
    if ((Test-Path $Pim) -and -not (Select-String -Quiet -SimpleMatch '"colab"' $Pim)) { Backup $Pim }   # first time only
    node (Join-Path $Here 'pi-models.mjs') (Join-Path $Here 'pi.models.json') $Url $Ctx
} else {
    Write-Host 'pi: Node.js not found, skipped (install pi, then re-run this script)'
}

Write-Host ''
Write-Host "Done. URL: $Url"
if ((Get-ExecutionPolicy) -in @('Restricted', 'AllSigned')) {
    Write-Host 'PowerShell is set to not run profile scripts, so the shortcuts below will not load. Allow them with:'
    Write-Host '  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned'
}
Write-Host 'Open a new terminal, then:'
Write-Host '  qcheck      # lists the servers that answer, once a notebook says READY'
Write-Host "  qopencode   # opencode on the best server (plain 'opencode' unchanged)"
Write-Host "  qclaude     # Claude Code on the best server (plain 'claude' unchanged)"
Write-Host "  qcodex      # Codex on the best server (plain 'codex' unchanged)"
Write-Host "  qpi         # pi on the best server (plain 'pi' unchanged)"
Write-Host '  qrun <cmd>  # any other client: <cmd> gets QWEN_BASE_URL, QWEN_API_KEY, QWEN_MODEL and QWEN_CTX'
Write-Host '  qurl <url>  # notebook printed a different URL (Cloudflare fallback)? point everything at it'
Write-Host '  Each launch picks the best server that answers (largest context); $env:QWEN_SERVER=''tpu'' picks one.'
Write-Host '  A launch on a tailnet server stays on it, and moves to another only if it stops answering (needs Python 3).'
