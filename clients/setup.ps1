# One-shot Windows setup for the Colab/Kaggle Qwen3.8-27B server (macOS/Linux: setup.sh).
#   powershell -ExecutionPolicy Bypass -File $HOME\colab-inference\clients\setup.ps1
#   $env:QWEN_URL='your-name.ngrok-free.app'; $env:QWEN_KEY='...'; powershell -ExecutionPolicy Bypass -File setup.ps1
# Sets up opencode, Claude Code (qclaude) and Codex (qcodex). Safe to re-run: press Enter to keep
# the current URL/key; shortcuts and configs are refreshed, replaced configs are backed up.
#
# The server URL and key live in your user environment variables COLAB_QWEN_URL and COLAB_QWEN_KEY,
# and every client reads them from there. Cloudflare fallback URL (new each run)? Run:  qurl <new-url>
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
function qctx {   # context size of the running server (it depends on the GPU) -> output; also syncs opencode's limit
    $c = $null
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 8 -Uri "$env:COLAB_QWEN_URL/v1/models" `
            -Headers @{ Authorization = "Bearer $env:COLAB_QWEN_KEY"; 'ngrok-skip-browser-warning' = '1' }
        $m = [regex]::Match($r.Content, '"(n_ctx|max_model_len)":(\d+)')
        if ($m.Success) { $c = $m.Groups[2].Value }
    } catch {}
    $oc = Join-Path $HOME '.config\opencode\opencode.jsonc'
    if ($c -and (Test-Path $oc)) {
        $text = [regex]::Replace([IO.File]::ReadAllText($oc), '("context": )\d+', "`${1}$c")
        [IO.File]::WriteAllText($oc, $text, (New-Object System.Text.UTF8Encoding $false))
    }
    if ($c) { $c } elseif ($env:QWEN_CTX) { $env:QWEN_CTX } else { '49152' }
}
function qclaude {   # Claude Code on your Qwen server; plain `claude` is unchanged
    $ctx = qctx
    $vars = @{
        ANTHROPIC_BASE_URL             = $env:COLAB_QWEN_URL   # no /v1: Claude Code adds /v1/messages
        ANTHROPIC_AUTH_TOKEN           = $env:COLAB_QWEN_KEY
        ANTHROPIC_MODEL                = 'qwen3.8-27b'
        ANTHROPIC_DEFAULT_OPUS_MODEL   = 'qwen3.8-27b'
        ANTHROPIC_DEFAULT_SONNET_MODEL = 'qwen3.8-27b'
        ANTHROPIC_DEFAULT_HAIKU_MODEL  = 'qwen3.8-27b'
        CLAUDE_CODE_SUBAGENT_MODEL     = 'qwen3.8-27b'
        CLAUDE_CODE_MAX_CONTEXT_TOKENS = "$ctx"   # without it Claude Code assumes 1M and never auto-compacts
        API_TIMEOUT_MS                 = '900000' # long prompts take a while on a T4
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = '1'
    }   # same settings as clients/claude-code.sh
    $saved = @{}
    foreach ($k in $vars.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
        [Environment]::SetEnvironmentVariable($k, $vars[$k], 'Process')
    }
    try { claude --effort medium @args }   # a later `qclaude --effort xhigh` or /effort overrides it
    finally { foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') } }
}
function qcodex {   # Codex on your Qwen server; plain `codex` is unchanged
    $ctx = qctx
    codex -p colab -c "model_providers.colab.base_url=$env:COLAB_QWEN_URL/v1" -c "model_context_window=$ctx" @args
}
function qcheck {
    try {
        (Invoke-WebRequest -UseBasicParsing -TimeoutSec 20 -Uri "$env:COLAB_QWEN_URL/v1/models" `
            -Headers @{ Authorization = "Bearer $env:COLAB_QWEN_KEY"; 'ngrok-skip-browser-warning' = '1' }).Content
    } catch { Write-Host $_.Exception.Message }
    Write-Host "context: $(qctx) tokens (opencode limit synced)"
}
function qurl {   # qurl https://<new>.trycloudflare.com   -> point every client at a new server URL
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
    if ($old -match '# --- colab-inference') { Backup $p }
    $kept = [regex]::Replace($old, '(?s)# --- colab-inference.*?# --- end colab-inference ---\r?\n?', '').TrimEnd()
    Write-Utf8 $p ((@($kept, $Block) | Where-Object { $_ }) -join "`r`n`r`n")
}

# 3) opencode (reads URL + key from the environment: {env:COLAB_QWEN_URL}, {env:COLAB_QWEN_KEY})
$Oc = Join-Path $HOME '.config\opencode'
Backup (Join-Path $Oc 'opencode.jsonc'); Backup (Join-Path $Oc 'opencode.json')
Remove-Item -ErrorAction SilentlyContinue (Join-Path $Oc 'opencode.json')
$text = [IO.File]::ReadAllText((Join-Path $Here 'opencode.jsonc')).Replace('"context": 49152', "`"context`": $Ctx")
Write-Utf8 (Join-Path $Oc 'opencode.jsonc') $text

# 4) Codex: a "colab" profile in its own file, ~/.codex/colab.config.toml, so your default Codex
#    setup stays the default. qcodex passes the current URL on every run; base_url here is the fallback.
$Cx = Join-Path $HOME '.codex\colab.config.toml'
Backup $Cx
$text = [regex]::Replace([IO.File]::ReadAllText((Join-Path $Here 'codex-colab.config.toml')),
    '(?m)^base_url = .*$', "base_url = `"$Url/v1`" # colab-inference")
Write-Utf8 $Cx $text

Write-Host ''
Write-Host "Done. URL: $Url"
if ((Get-ExecutionPolicy) -in @('Restricted', 'AllSigned')) {
    Write-Host 'PowerShell is set to not run profile scripts, so the shortcuts below will not load. Allow them with:'
    Write-Host '  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned'
}
Write-Host 'Open a new terminal, then:'
Write-Host '  qcheck      # should list qwen3.8-27b once the notebook says READY'
Write-Host '  opencode    # model: colab/qwen3.8-27b'
Write-Host "  qclaude     # Claude Code on your Qwen server (normal 'claude' unchanged)"
Write-Host "  qcodex      # Codex on your Qwen server (normal 'codex' unchanged)"
Write-Host '  qurl <url>  # notebook printed a different URL (Cloudflare fallback)? point everything at it'
Write-Host '  (context size is read from the server each time, so a bigger GPU needs no changes here)'
