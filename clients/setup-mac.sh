#!/usr/bin/env bash
# One-shot Mac setup for the Colab/Kaggle Qwen3.8-27B server.
#   bash ~/colab-inference/clients/setup-mac.sh
# Asks for your ngrok domain + API key, then sets up opencode, Claude Code (qclaude) and
# Codex (qcodex). Safe to re-run (e.g. new key or domain). Backs up configs it replaces.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CFG="$HOME/.config/colab-qwen"; mkdir -p "$CFG"; chmod 700 "$CFG"
CTX="${CTX:-49152}"   # context from the READY banner

read -r -p "ngrok domain (e.g. your-name.ngrok-free.app): " DOMAIN
DOMAIN="${DOMAIN#https://}"; DOMAIN="${DOMAIN%%/*}"
read -r -s -p "API key (the QWEN_API_KEY Colab secret, hidden): " KEY; echo
[ -n "$DOMAIN" ] && [ -n "$KEY" ] || { echo "domain and key are required"; exit 1; }
URL="https://$DOMAIN"
sub() { local s; s="$(cat "$1")"; printf '%s\n' "${s//YOUR-NGROK-DOMAIN.ngrok-free.app/$DOMAIN}"; }

# 1) key + URL in a private env file, sourced from your shell profile
umask 077
cat > "$CFG/env" <<ENV
export COLAB_QWEN_KEY='$KEY'
export COLAB_QWEN_URL='$URL'
ENV
sub "$HERE/claude-code.sh" > "$CFG/claude-code.sh"
RC="$HOME/.zshrc"; [ -n "${BASH_VERSION:-}" ] && [ "$(basename "${SHELL:-}")" = bash ] && RC="$HOME/.bashrc"
if ! grep -q "colab-qwen/env" "$RC" 2>/dev/null; then
  cat >> "$RC" <<'RCEOF'

# --- colab-inference (Qwen3.8-27B on Colab/Kaggle) ---
[ -f ~/.config/colab-qwen/env ] && source ~/.config/colab-qwen/env
qclaude() { ( source ~/.config/colab-qwen/claude-code.sh && claude "$@" ) }
qcodex()  { codex -p colab -c model_context_window=${QWEN_CTX:-49152} "$@"; }
qcheck()  { curl -s "$COLAB_QWEN_URL/v1/models" -H "Authorization: Bearer $COLAB_QWEN_KEY" -H "ngrok-skip-browser-warning: 1"; echo; }
# --- end colab-inference ---
RCEOF
fi

# 2) opencode
OC="$HOME/.config/opencode"; mkdir -p "$OC"
for f in "$OC/opencode.jsonc" "$OC/opencode.json"; do
  [ -f "$f" ] && cp "$f" "$f.bak.$(date +%s)" && echo "backed up $f"
done
rm -f "$OC/opencode.json"
sub "$HERE/opencode.jsonc" | sed "s/\"context\": 49152/\"context\": $CTX/" > "$OC/opencode.jsonc"

# 3) Codex: add provider + "colab" profile once, leaving your default Codex setup alone
CX="$HOME/.codex/config.toml"; mkdir -p "$HOME/.codex"; touch "$CX"
if grep -q '^\[model_providers.colab\]' "$CX"; then
  cp "$CX" "$CX.bak.$(date +%s)"
  sed -i '' -E "s#^base_url = \"https://[^\"]*/v1\" *\# colab-inference#base_url = \"$URL/v1\" \# colab-inference#" "$CX" 2>/dev/null || true
else
  printf '\n' >> "$CX"; sub "$HERE/codex-config.toml" | grep -v '^#' | sed "s#^base_url = .*#base_url = \"$URL/v1\" \# colab-inference#" >> "$CX"
fi

echo
echo "Done. Open a new terminal (or: source $RC), then:"
echo "  qcheck      # should list qwen3.8-27b once the notebook says READY"
echo "  opencode    # model: colab/qwen3.8-27b"
echo "  qclaude     # Claude Code on your Qwen server (normal 'claude' unchanged)"
echo "  qcodex      # Codex on your Qwen server (normal 'codex' unchanged)"
