# Claude Code -> your Colab/Kaggle Qwen server (Anthropic Messages API at /v1/messages).
# Add to ~/.zshrc, or `source` it in a terminal before running `claude`.
# Tip: wrap it in a function so your normal Claude Code login stays untouched:
#   qclaude() { ( source ~/colab-inference/clients/claude-code.sh && claude "$@" ) }
export ANTHROPIC_BASE_URL="https://YOUR-NGROK-DOMAIN.ngrok-free.app"
export ANTHROPIC_AUTH_TOKEN="$COLAB_QWEN_KEY"
export ANTHROPIC_MODEL="qwen3.8-27b"
export ANTHROPIC_DEFAULT_OPUS_MODEL="qwen3.8-27b"
export ANTHROPIC_DEFAULT_SONNET_MODEL="qwen3.8-27b"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="qwen3.8-27b"
export CLAUDE_CODE_SUBAGENT_MODEL="qwen3.8-27b"
export API_TIMEOUT_MS=900000                      # long prompts take a while on a T4
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
