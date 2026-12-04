# Claude Code -> your Colab/Kaggle Qwen server (Anthropic Messages API at /v1/messages).
# Reads COLAB_QWEN_URL and COLAB_QWEN_KEY from ~/.config/colab-qwen/env (written by setup.sh;
# change the URL with `qurl <new-url>`). Use it per-terminal so your normal Claude Code login is untouched:
#   qclaude() { ( source ~/.config/colab-qwen/claude-code.sh && claude --effort medium "$@" ) }
# --effort medium is the default level; a later `qclaude --effort xhigh` or /effort in the session overrides it.
[ -f ~/.config/colab-qwen/env ] && source ~/.config/colab-qwen/env
export ANTHROPIC_BASE_URL="$COLAB_QWEN_URL"           # no /v1: Claude Code adds /v1/messages
export ANTHROPIC_AUTH_TOKEN="$COLAB_QWEN_KEY"
export ANTHROPIC_MODEL="qwen3.8-27b"
export ANTHROPIC_DEFAULT_OPUS_MODEL="qwen3.8-27b"
export ANTHROPIC_DEFAULT_SONNET_MODEL="qwen3.8-27b"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="qwen3.8-27b"
export CLAUDE_CODE_SUBAGENT_MODEL="qwen3.8-27b"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="${QWEN_CTX:-49152}"   # qclaude sets QWEN_CTX from the server (qctx); without
                                                       # it Claude Code assumes 1M and never auto-compacts
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192              # replies up to 8k; it also sets the compaction buffer
                                                       # (default 32k left 6.7k usable of 49k; see /context)
export API_TIMEOUT_MS=900000                      # long prompts take a while on a T4
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
