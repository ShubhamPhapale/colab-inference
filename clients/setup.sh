#!/usr/bin/env bash
# One-shot macOS/Linux setup for the Colab/Kaggle Qwen3.8-27B server (Windows: setup.ps1).
#   bash ~/colab-inference/clients/setup.sh
#   QWEN_URL=your-name.ngrok-free.app QWEN_KEY=... bash setup.sh     (non-interactive)
# Sets up opencode, Claude Code (qclaude) and Codex (qcodex). Safe to re-run: press Enter to keep
# the current URL/key; shortcuts and configs are refreshed, replaced configs are backed up.
#
# The server URL lives in ONE place, ~/.config/colab-qwen/env, and every client reads it from there.
# If the notebook falls back to a Cloudflare quick tunnel (new URL each run), just run:  qurl <new-url>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CFG="$HOME/.config/colab-qwen"; mkdir -p "$CFG"; chmod 700 "$CFG"
CTX="${CTX:-49152}"   # context from the READY banner

# current values, so a re-run can keep them
OLD_URL=""; OLD_KEY=""
if [ -f "$CFG/env" ]; then
  OLD_URL="$(sed -n "s/^export COLAB_QWEN_URL='\(.*\)'.*/\1/p" "$CFG/env" | head -1)"
  OLD_KEY="$(sed -n "s/^export COLAB_QWEN_KEY='\(.*\)'.*/\1/p" "$CFG/env" | head -1)"
fi

URL="${QWEN_URL:-}"; KEY="${QWEN_KEY:-}"
if [ -z "$URL" ]; then
  read -r -p "Server URL or ngrok domain${OLD_URL:+ [Enter = $OLD_URL]}: " URL
  URL="${URL:-$OLD_URL}"
fi
if [ -z "$KEY" ]; then
  read -r -s -p "API key, the QWEN_API_KEY notebook secret${OLD_KEY:+ [Enter = keep current]} (hidden): " KEY; echo
  KEY="${KEY:-$OLD_KEY}"
fi
[ -n "$URL" ] && [ -n "$KEY" ] || { echo "URL and key are required"; exit 1; }
URL="${URL%/}"; URL="${URL%/v1}"; URL="${URL%/}"
case "$URL" in http://*|https://*) ;; *) URL="https://$URL" ;; esac

backup() { [ -f "$1" ] && cp "$1" "$1.bak.$(date +%s)" && echo "backed up $1" || true; }

# 1) key + URL in a private env file (the single source of truth)
( umask 077; cat > "$CFG/env" <<ENV
export COLAB_QWEN_KEY='$KEY'
export COLAB_QWEN_URL='$URL'
ENV
)
cp "$HERE/claude-code.sh" "$CFG/claude-code.sh"

# 2) shell shortcuts: replace any previous colab-inference block, so re-runs pick up fixes
RC="$HOME/.zshrc"; [ "$(basename "${SHELL:-}")" = bash ] && RC="$HOME/.bashrc"
touch "$RC"
if grep -q '^# --- colab-inference' "$RC"; then
  backup "$RC"
  awk '/^# --- colab-inference/{skip=1} !skip{print} /^# --- end colab-inference ---/{skip=0}' "$RC" > "$RC.tmp"
  cat "$RC.tmp" > "$RC"; rm -f "$RC.tmp"
fi
cat >> "$RC" <<'RCEOF'
# --- colab-inference (Qwen3.8-27B on Colab/Kaggle) ---
[ -f ~/.config/colab-qwen/env ] && source ~/.config/colab-qwen/env
qctx()    {   # context size of the running server (it depends on the GPU) -> stdout; also syncs opencode's limit
  source ~/.config/colab-qwen/env
  local c oc=~/.config/opencode/opencode.jsonc
  c=$(curl -s -m 8 "$COLAB_QWEN_URL/v1/models" -H "Authorization: Bearer $COLAB_QWEN_KEY" -H "ngrok-skip-browser-warning: 1" | grep -oE '"(n_ctx|max_model_len)":[0-9]+' | head -1 | cut -d: -f2)
  if [ -n "$c" ] && [ -f "$oc" ]; then
    sed -E "s/(\"context\": )[0-9]+/\1$c/" "$oc" > "$oc.tmp" && cat "$oc.tmp" > "$oc"; rm -f "$oc.tmp"
  fi
  echo "${c:-${QWEN_CTX:-49152}}"
}
qclaude() { local c; c=$(qctx); ( export QWEN_CTX=$c; source ~/.config/colab-qwen/claude-code.sh && claude --effort medium "$@" ) }
qcodex()  { local c; c=$(qctx); source ~/.config/colab-qwen/env; codex -p colab -c "model_providers.colab.base_url=\"$COLAB_QWEN_URL/v1\"" -c model_context_window=$c "$@"; }
qcheck()  { source ~/.config/colab-qwen/env; curl -s -m 20 "$COLAB_QWEN_URL/v1/models" -H "Authorization: Bearer $COLAB_QWEN_KEY" -H "ngrok-skip-browser-warning: 1"; echo; echo "context: $(qctx) tokens (opencode limit synced)"; }
qurl()    {   # qurl https://<new>.trycloudflare.com   -> point every client at a new server URL
  [ -n "${1:-}" ] || { source ~/.config/colab-qwen/env; echo "$COLAB_QWEN_URL"; return; }
  local u="${1%/}"; u="${u%/v1}"; case "$u" in http*) ;; *) u="https://$u" ;; esac
  local f=~/.config/colab-qwen/env
  { grep -v '^export COLAB_QWEN_URL=' "$f"; echo "export COLAB_QWEN_URL='$u'"; } > "$f.tmp" && mv "$f.tmp" "$f" && chmod 600 "$f"
  source "$f"; echo "COLAB_QWEN_URL=$COLAB_QWEN_URL"; qcheck
}
# --- end colab-inference ---
RCEOF

# 3) opencode (reads URL + key from the environment: {env:COLAB_QWEN_URL}, {env:COLAB_QWEN_KEY})
OC="$HOME/.config/opencode"; mkdir -p "$OC"
backup "$OC/opencode.jsonc"; backup "$OC/opencode.json"
rm -f "$OC/opencode.json"
sed "s/\"context\": 49152/\"context\": $CTX/" "$HERE/opencode.jsonc" > "$OC/opencode.jsonc"

# 4) Codex: a "colab" profile in its own file, ~/.codex/colab.config.toml, so your default Codex
#    setup stays the default. qcodex passes the current URL on every run; base_url here is the fallback.
#    Newer Codex refuses [profiles.colab] inside config.toml, so remove what older versions of this script added.
mkdir -p "$HOME/.codex"
CX="$HOME/.codex/config.toml"
if [ -f "$CX" ] && grep -qE '^\[(model_providers|profiles)\.colab\]' "$CX"; then
  backup "$CX"
  awk '/^\[(model_providers|profiles)\.colab\]/{skip=1;next} /^\[/{skip=0} !skip' "$CX" | cat -s > "$CX.tmp"
  cat "$CX.tmp" > "$CX"; rm -f "$CX.tmp"
fi
backup "$HOME/.codex/colab.config.toml"
sed "s#^base_url = .*#base_url = \"$URL/v1\" \# colab-inference#" "$HERE/codex-colab.config.toml" > "$HOME/.codex/colab.config.toml"

echo
echo "Done. URL: $URL"
echo "Open a new terminal (or: source $RC), then:"
echo "  qcheck      # should list qwen3.8-27b once the notebook says READY"
echo "  opencode    # model: colab/qwen3.8-27b"
echo "  qclaude     # Claude Code on your Qwen server (normal 'claude' unchanged)"
echo "  qcodex      # Codex on your Qwen server (normal 'codex' unchanged)"
echo "  qurl <url>  # notebook printed a different URL (Cloudflare fallback)? point everything at it"
echo "  (context size is read from the server each time, so a bigger GPU needs no changes here)"
