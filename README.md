# tycoder

Coding Agent with emotional character

## DeepSeek smoke tests

Run the CLI with a specific env file:

```bash
cargo run -p tycoder-cli -- --env-file .env --no-stream "Reply with exactly: pong"
cargo run -p tycoder-cli -- --env-file .env_openai --no-stream "Reply with exactly: pong"
```

Run opt-in live tool calling tests:

```powershell
$env:TYCODER_LIVE_DEEPSEEK="1"
cargo test -p tycoder-ai deepseek_openai_tool_call_round_trip -- --ignored --nocapture
cargo test -p tycoder-ai deepseek_anthropic_tool_call_round_trip -- --ignored --nocapture
```