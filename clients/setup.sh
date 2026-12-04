#!/usr/bin/env bash
# One-shot macOS/Linux setup for the Colab/Kaggle Qwen3.8-27B server (Windows: setup.ps1).
#   bash ~/colab-inference/clients/setup.sh
#   QWEN_URL=your-name.ngrok-free.app QWEN_KEY=... bash setup.sh     (non-interactive)
# Sets up opencode, Claude Code (qclaude), Codex (qcodex) and pi (qpi). Safe to re-run: press Enter to keep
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
cp "$HERE/claude-code.sh" "$HERE/pi.models.json" "$HERE/pi-models.mjs" "$CFG/"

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
_qwen_tailscale() {   # Tailscale CLI, also inside the macOS app
  if command -v tailscale >/dev/null 2>&1; then tailscale "$@"
  elif [ -x /Applications/Tailscale.app/Contents/MacOS/Tailscale ]; then /Applications/Tailscale.app/Contents/MacOS/Tailscale "$@"
  else return 1; fi
}
qservers() {  # servers that answer, best (largest context) first: "<context> <url> <name>"
  source ~/.config/colab-qwen/env
  { echo "1 $COLAB_QWEN_URL public"
    _qwen_tailscale status 2>/dev/null | awk '$2 ~ /^qwen-/ && !/offline/ {print 0, "http://" $1 ":8091", $2}'
  } | { while read -r rank url name; do
          ( c=$(curl -s --connect-timeout 4 -m 10 "$url/v1/models" -H "Authorization: Bearer $COLAB_QWEN_KEY" \
                  -H "ngrok-skip-browser-warning: 1" | grep -oE '"(n_ctx|max_model_len)":[0-9]+' | head -1 | cut -d: -f2)
            [ -n "$c" ] && echo "$c $rank $url $name" ) &
        done; wait; } | sort -k1,1nr -k2,2n | cut -d' ' -f1,3,4
}
_qwen_pick() {  # best server, or the first whose name contains $QWEN_SERVER -> QWEN_PICK_URL, QWEN_PICK_CTX
  local line oc=~/.config/opencode/opencode.jsonc
  line=$(qservers | grep -F -- "${QWEN_SERVER:-}" | head -1)
  if [ -n "$line" ]; then
    QWEN_PICK_CTX=${line%% *}; line=${line#* }; QWEN_PICK_URL=${line%% *}
    echo "qwen: ${line#* } ($QWEN_PICK_URL), context $QWEN_PICK_CTX" >&2
    if [ -f "$oc" ]; then   # opencode reads its context limit from its config
      sed -E "s/(\"context\": )[0-9]+/\1$QWEN_PICK_CTX/" "$oc" > "$oc.tmp" && cat "$oc.tmp" > "$oc"; rm -f "$oc.tmp"
    fi
  else
    QWEN_PICK_URL=$COLAB_QWEN_URL; QWEN_PICK_CTX=${QWEN_CTX:-49152}
    echo "qwen: no server answered${QWEN_SERVER:+ matching '$QWEN_SERVER'}; trying $QWEN_PICK_URL" >&2
  fi
}
qctx()      { _qwen_pick 2>/dev/null; echo "$QWEN_PICK_CTX"; }
qclaude()   { _qwen_pick; ( export QWEN_CTX=$QWEN_PICK_CTX; source ~/.config/colab-qwen/claude-code.sh &&
                export ANTHROPIC_BASE_URL=$QWEN_PICK_URL && claude --effort medium "$@" ) }
qcodex()    { _qwen_pick; codex -p colab -c "model_providers.colab.base_url=\"$QWEN_PICK_URL/v1\"" -c model_context_window=$QWEN_PICK_CTX \
                -c model_auto_compact_token_limit=$((QWEN_PICK_CTX * 8 / 10)) "$@"; }   # compact at 80% of this server: Codex's defaults are set for its own models
qopencode() { _qwen_pick; COLAB_QWEN_URL=$QWEN_PICK_URL opencode "$@"; }
qpi()       { _qwen_pick; node ~/.config/colab-qwen/pi-models.mjs ~/.config/colab-qwen/pi.models.json \
                "$QWEN_PICK_URL" "$QWEN_PICK_CTX" && pi --model colab/qwen3.8-27b --thinking medium "$@"; }
qcheck()    {
  local list; list=$(qservers)
  [ -n "$list" ] || { echo "no server answered (notebook not READY yet, wrong key, or wrong URL: qurl <url>)"; return 1; }
  echo "servers, best first:"; echo "$list" | awk '{printf "  %-24s context %-7s %s\n", $3, $1, $2}'
  _qwen_pick 2>/dev/null; echo "(opencode limit synced to $QWEN_PICK_CTX)"
}
qurl()      {  # qurl https://<new>.trycloudflare.com   -> point the public URL at a new server URL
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

# 5) pi: a "colab" provider in ~/.pi/agent/models.json (your other providers are kept).
#    qpi rewrites it with the server it picks on every launch; this is the fallback for plain pi.
if command -v node >/dev/null 2>&1; then
  backup "${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/models.json"
  node "$HERE/pi-models.mjs" "$HERE/pi.models.json" "$URL" "$CTX"
else
  echo "pi: Node.js not found, skipped (install pi, then re-run this script)"
fi

echo
echo "Done. URL: $URL"
echo "Open a new terminal (or: source $RC), then:"
echo "  qcheck      # lists the servers that answer, once a notebook says READY"
echo "  qopencode   # opencode on the best server (plain 'opencode' uses your ngrok URL)"
echo "  qclaude     # Claude Code on the best server (normal 'claude' unchanged)"
echo "  qcodex      # Codex on the best server (normal 'codex' unchanged)"
echo "  qpi         # pi on the best server (normal 'pi' unchanged)"
echo "  qurl <url>  # notebook printed a different URL (Cloudflare fallback)? point everything at it"
echo "  Each launch picks the best server that answers (largest context); QWEN_SERVER=tpu qclaude picks one."
