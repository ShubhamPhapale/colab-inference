#!/usr/bin/env bash
# One-shot macOS/Linux setup for the Colab/Kaggle Qwen3.8-27B server (Windows: setup.ps1).
#   bash ~/colab-inference/clients/setup.sh
#   QWEN_URL=your-name.ngrok-free.app QWEN_KEY=... bash setup.sh     (non-interactive)
# Adds the shortcuts qopencode, qclaude, qcodex and qpi. Your own client configs stay as they are: each
# shortcut passes the Qwen settings for its own launch only. Safe to re-run: press Enter to keep the
# current URL/key; files are backed up only when the setup changes them.
#
# The server URL and key live in ONE place, ~/.config/colab-qwen/env, which every shortcut reads.
# If the notebook falls back to a Cloudflare quick tunnel (new URL each run), just run:  qurl <new-url>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CFG="$HOME/.config/colab-qwen"; mkdir -p "$CFG"; chmod 700 "$CFG"
CTX="${CTX:-49152}"   # context from the READY banner; used only when no server answers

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

backup() { [ -s "$1" ] && cp "$1" "$1.bak.$(date +%s)" && echo "backed up $1" || true; }

# 1) key + URL in a private env file, and the client configs the shortcuts pass to each launch
( umask 077; cat > "$CFG/env" <<ENV
export COLAB_QWEN_KEY='$KEY'
export COLAB_QWEN_URL='$URL'
ENV
)
for f in claude-code.sh opencode.jsonc pi.models.json pi-models.mjs qwen-router.py; do cp "$HERE/$f" "$CFG/$f"; done
rm -f "$CFG/qwen-relay.py"   # replaced by qwen-router.py

# 2) shell shortcuts, in a marked block that a re-run replaces (the file is touched only if the block changed)
RC="$HOME/.zshrc"; [ "$(basename "${SHELL:-}")" = bash ] && RC="$HOME/.bashrc"
touch "$RC"
{ awk '/^# --- colab-inference/{skip=1} !skip{print} /^# --- end colab-inference ---/{skip=0}' "$RC"
  cat <<'RCEOF'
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
_qwen_pick() {  # best server, or the first whose name contains $QWEN_SERVER -> QWEN_PICK_URL, QWEN_PICK_CTX, QWEN_PICK_NAME
  local line
  line=$(qservers | grep -F -- "${QWEN_SERVER:-}" | head -1)
  if [ -n "$line" ]; then
    QWEN_PICK_CTX=${line%% *}; line=${line#* }; QWEN_PICK_URL=${line%% *}; QWEN_PICK_NAME=${line#* }
    echo "qwen: $QWEN_PICK_NAME ($QWEN_PICK_URL), context $QWEN_PICK_CTX" >&2
  else
    QWEN_PICK_URL=$COLAB_QWEN_URL; QWEN_PICK_CTX=${QWEN_CTX:-49152}; QWEN_PICK_NAME=public
    echo "qwen: no server answered${QWEN_SERVER:+ matching '$QWEN_SERVER'}; trying $QWEN_PICK_URL" >&2
  fi
}
_qwen_python() {  # a python3 that runs (a fresh Mac's /usr/bin/python3 only offers to install the developer tools)
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1
}
_qwen_hello() { curl -s -m 30 "http://127.0.0.1:$1/router/hello?server=${QWEN_SERVER:-}" 2>/dev/null; }
_qwen_route() {  # this launch's home server, through the local router (qwen-router.py, started if needed)
                 # -> QWEN_PICK_URL, QWEN_PICK_CTX (that server's exact context), QWEN_PICK_NAME, QWEN_LAUNCH.
                 # The session runs there; its subagents on servers at least as large. QWEN_ROUTER=0: direct.
  local port=${QWEN_ROUTER_PORT:-18091} want r ver ctx names lid home i=0
  QWEN_LAUNCH=
  if [ "${QWEN_ROUTER:-${QWEN_RELAY:-1}}" != 0 ] && _qwen_python; then
    want=$(sed -n 's/^VERSION = "\(.*\)"$/\1/p' ~/.config/colab-qwen/qwen-router.py 2>/dev/null)
    r=$(_qwen_hello "$port")
    if [ "${r%% *}" != "$want" ]; then
      [ -n "$r" ] && curl -s -m 5 "http://127.0.0.1:$port/router/quit" >/dev/null   # an older router: replace it
      ( python3 ~/.config/colab-qwen/qwen-router.py --port "$port" </dev/null >/dev/null 2>&1 & )
      r=; while [ -z "$r" ] && [ $i -lt 100 ]; do sleep 0.1; r=$(_qwen_hello "$port"); i=$((i + 1)); done
    fi
    if [ -n "$r" ]; then
      read -r ver ctx names <<< "$r"
      read -r lid home ctx <<< "$(curl -s -m 30 "http://127.0.0.1:$port/router/launch?server=${QWEN_SERVER:-}&client=${1:-}")"
      if [ -n "$lid" ] && [ "$lid" != - ]; then
        QWEN_LAUNCH=$lid; QWEN_PICK_URL=http://127.0.0.1:$port/l/$lid; QWEN_PICK_NAME=$home; QWEN_PICK_CTX=$ctx
        echo "qwen: this session on $home, context $ctx (servers: $names)" >&2
      else
        QWEN_PICK_URL=http://127.0.0.1:$port${QWEN_SERVER:+/s/$QWEN_SERVER}; QWEN_PICK_NAME=router
        QWEN_PICK_CTX=${QWEN_CTX:-49152}
        echo "qwen: no server answers yet${QWEN_SERVER:+ matching '$QWEN_SERVER'}; the router keeps looking" >&2
      fi
      return 0
    fi
    echo "qwen: router did not start (see ~/.config/colab-qwen/router.log); connecting directly" >&2
  fi
  _qwen_pick
}
_qwen_done() {  # tell the router this launch ended, so its server counts as free; the router keeps running
  local rc=$?
  [ -n "${QWEN_LAUNCH:-}" ] && curl -s -m 2 "http://127.0.0.1:${QWEN_ROUTER_PORT:-18091}/router/done?launch=$QWEN_LAUNCH" >/dev/null
  QWEN_LAUNCH=; return $rc
}
qctx()      { _qwen_pick 2>/dev/null; echo "$QWEN_PICK_CTX"; }
qclaude()   { _qwen_route claude; ( export QWEN_CTX=$QWEN_PICK_CTX; source ~/.config/colab-qwen/claude-code.sh &&
                export ANTHROPIC_BASE_URL=$QWEN_PICK_URL && claude --effort medium "$@" ); _qwen_done; }
qcodex()    { _qwen_route codex; codex -p colab -c "model_providers.colab.base_url=\"$QWEN_PICK_URL/v1\"" -c model_context_window=$QWEN_PICK_CTX \
                -c model_auto_compact_token_limit=$((QWEN_PICK_CTX * 8 / 10)) "$@"; _qwen_done; }   # compact at 80% of this server: Codex's defaults are set for its own models
qopencode() { _qwen_route opencode; OPENCODE_CONFIG=~/.config/colab-qwen/opencode.jsonc COLAB_QWEN_URL=$QWEN_PICK_URL QWEN_CTX=$QWEN_PICK_CTX opencode "$@"; _qwen_done; }
qpi()       { _qwen_route pi; node ~/.config/colab-qwen/pi-models.mjs ~/.config/colab-qwen/pi.models.json \
                "$QWEN_PICK_URL" "$QWEN_PICK_CTX" "colab-$$" && pi --model "colab-$$/qwen3.8-27b" --thinking medium "$@"
              _qwen_done; }   # its own provider entry: sessions running at once don't overwrite each other
qrun()      {  # any other client: qrun <command> [args...]; the command reads QWEN_BASE_URL, QWEN_API_KEY, QWEN_MODEL, QWEN_CTX
  [ $# -gt 0 ] || { echo "usage: qrun <command> [args...]" >&2; return 2; }
  _qwen_route
  QWEN_BASE_URL=$QWEN_PICK_URL QWEN_API_KEY=$COLAB_QWEN_KEY QWEN_MODEL=qwen3.8-27b QWEN_CTX=$QWEN_PICK_CTX "$@"
  _qwen_done
}
qcheck()    {
  local list; list=$(qservers)
  [ -n "$list" ] || { echo "no server answered (notebook not READY yet, wrong key, or wrong URL: qurl <url>)"; return 1; }
  echo "servers, best first:"; echo "$list" | awk '{printf "  %-24s context %-7s %s\n", $3, $1, $2}'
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
} > "$RC.tmp"
if cmp -s "$RC" "$RC.tmp"; then rm -f "$RC.tmp"; else backup "$RC"; cat "$RC.tmp" > "$RC"; rm -f "$RC.tmp"; fi

# 3) opencode: nothing to install, qopencode passes $CFG/opencode.jsonc as OPENCODE_CONFIG.
#    Earlier versions of this setup replaced ~/.config/opencode/opencode.jsonc; move that copy aside.
OCG="$HOME/.config/opencode/opencode.jsonc"
if [ -f "$OCG" ] && grep -qE '^// (opencode config, written by clients/setup|Mac: (save as )?~/.config/opencode)' "$OCG"; then
  mv "$OCG" "$OCG.bak.$(date +%s)"
  echo "moved aside the opencode config an earlier version of this setup wrote ($OCG.bak.*);"
  echo "  plain opencode now uses your own settings. Had a config of your own before? Restore it from the oldest $OCG.bak.*"
fi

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
sed "s#^base_url = .*#base_url = \"$URL/v1\" \# colab-inference#" "$HERE/codex-colab.config.toml" > "$HOME/.codex/colab.config.toml"

# 5) pi: a "colab" provider in ~/.pi/agent/models.json; your other providers are kept.
#    qpi rewrites it with the server it picks on every launch.
PIM="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/models.json"
if command -v node >/dev/null 2>&1; then
  if [ -f "$PIM" ] && ! grep -q '"colab"' "$PIM"; then backup "$PIM"; fi   # first time only
  node "$HERE/pi-models.mjs" "$HERE/pi.models.json" "$URL" "$CTX"
else
  echo "pi: Node.js not found, skipped (install pi, then re-run this script)"
fi

echo
echo "Done. URL: $URL"
echo "Open a new terminal (or: source $RC), then:"
echo "  qcheck      # lists the servers that answer, once a notebook says READY"
echo "  qopencode   # opencode on the best server (plain 'opencode' unchanged)"
echo "  qclaude     # Claude Code on the best server (plain 'claude' unchanged)"
echo "  qcodex      # Codex on the best server (plain 'codex' unchanged)"
echo "  qpi         # pi on the best server (plain 'pi' unchanged)"
echo "  qrun <cmd>  # any other client: <cmd> gets QWEN_BASE_URL, QWEN_API_KEY, QWEN_MODEL and QWEN_CTX"
echo "  qurl <url>  # notebook printed a different URL (Cloudflare fallback)? point everything at it"
echo "  QWEN_SERVER=t4 qclaude uses only servers whose name contains t4."
if python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
  echo "  Every launch goes through one local router (python3): each session gets a home server and is told its"
  echo "  exact context, every conversation stays on the server that has it cached, subagents go where there is room."
else
  echo "  No python3 (3.8+) found: the shortcuts connect straight to the largest server, without the router."
  echo "  For the router: macOS: xcode-select --install (or brew install python); Linux: your package manager."
fi
