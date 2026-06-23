//! tycoder-cli — LLM 对话入口。
//!
//! ```text
//! tycoder [--env-file PATH] [--no-stream|-n] [PROMPT...]
//! ```
//!
//! **One-shot 模式**：管道 stdin 或 CLI 参数 → 一次请求/响应后退出。
//! **REPL 模式**（默认，TTY 且无参数）：交互式多轮对话。
//!
//! 环境变量（自动从 `.env` 加载；`--env-file` 可覆盖）：
//! - `TYCODER_BASE_URL`（默认按 provider：OpenAI/Anthropic/Gemini）
//! - `TYCODER_API_KEY`（必填）
//! - `TYCODER_MODEL`（默认按 provider）
//! - `TYCODER_PROVIDER`（默认 `openai`，可选 `anthropic`/`gemini`）

use std::io::{self, IsTerminal, Read, Write};

use anyhow::{Context, bail};
use tycoder_ai::create_provider;
use tycoder_core::llm::{LlmClientConfig, LlmEvent, LlmMessage};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _ = dotenvy::dotenv();

    let cli_args = parse_args(std::env::args())?;
    if let Some(env_file) = &cli_args.env_file {
        dotenvy::from_path_override(env_file)
            .with_context(|| format!("Failed to load env file: {env_file}"))?;
    }

    let provider_kind = std::env::var("TYCODER_PROVIDER").unwrap_or_else(|_| "openai".into());
    let config = build_config(&provider_kind)?;
    let provider = create_provider(&provider_kind, config);

    let input = read_input(cli_args.prompt_args)?;

    // One-shot 模式：有明确输入
    if let Some(text) = input {
        run_one_shot(&*provider, text, cli_args.no_stream).await?;
    } else {
        // REPL 模式：交互循环
        repl(&*provider).await?;
    }

    Ok(())
}

fn build_config(provider_kind: &str) -> anyhow::Result<LlmClientConfig> {
    let base_url = std::env::var("TYCODER_BASE_URL").unwrap_or_else(|_| match provider_kind {
        "anthropic" => "https://api.anthropic.com".into(),
        "gemini" => "https://generativelanguage.googleapis.com".into(),
        _ => "https://api.openai.com/v1".into(),
    });
    let api_key = std::env::var("TYCODER_API_KEY").context("TYCODER_API_KEY not set")?;
    let model = std::env::var("TYCODER_MODEL").unwrap_or_else(|_| match provider_kind {
        "anthropic" => "claude-sonnet-4-6".into(),
        "gemini" => "gemini-2.5-flash".into(),
        _ => "gpt-4o".into(),
    });

    eprintln!("[{provider_kind}] [{model}] {base_url}\n");

    Ok(LlmClientConfig {
        base_url,
        api_key,
        model_id: model,
        extras: serde_json::Value::Null,
        ..LlmClientConfig::default()
    })
}

// ─── One-shot ────────────────────────────────────────────────────────────

async fn run_one_shot(
    provider: &(dyn tycoder_core::llm::LlmProvider + '_),
    text: String,
    no_stream: bool,
) -> anyhow::Result<()> {
    let messages = vec![LlmMessage::user(text)];
    let mut rx = provider
        .generate(messages, vec![])
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let mut buffer = String::new();
    let mut thinking_shown = false;
    let mut content_started = false;

    while let Some(event) = rx.recv().await {
        match event {
            LlmEvent::ThinkingDelta { delta } => {
                if !thinking_shown {
                    thinking_shown = true;
                    eprint!("\n\x1b[90m[thinking]\x1b[0m ");
                }
                eprint!("\x1b[90m{delta}\x1b[0m");
                let _ = io::stderr().flush();
            }
            LlmEvent::ContentDelta { delta } => {
                if !content_started {
                    content_started = true;
                    if thinking_shown {
                        eprintln!();
                    }
                    if !no_stream {
                        println!("\n---------Content---------");
                    }
                }
                if no_stream {
                    buffer.push_str(&delta);
                } else {
                    print!("{delta}");
                    let _ = io::stdout().flush();
                }
            }
            LlmEvent::ToolCallStart { name, .. } => {
                eprintln!("\n\x1b[90m⚙ {name}...\x1b[0m");
            }
            LlmEvent::ToolCallEnd {
                name, arguments, ..
            } => {
                let preview = truncate(&arguments, 120);
                eprintln!("\x1b[90m⚙ {name}({preview})\x1b[0m");
            }
            LlmEvent::ToolCallDelta { .. } => {}
            LlmEvent::Usage { used_tokens } => {
                if used_tokens > 0 {
                    eprintln!("\x1b[90m[{used_tokens} tokens]\x1b[0m");
                }
            }
            LlmEvent::Done { .. } => {
                if content_started {
                    if no_stream {
                        buffer.push_str("\n---------Content Done---------");
                    } else {
                        println!("\n---------Content Done---------");
                    }
                }
                break;
            }
            LlmEvent::Error { message } => {
                bail!("LLM error: {message}");
            }
        }
    }

    if no_stream {
        print!("{buffer}");
    } else {
        println!();
    }

    Ok(())
}

// ─── REPL ────────────────────────────────────────────────────────────────

async fn repl(provider: &(dyn tycoder_core::llm::LlmProvider + '_)) -> anyhow::Result<()> {
    loop {
        print!("> ");
        let _ = io::stdout().flush();

        let mut input = String::new();
        match io::stdin().read_line(&mut input) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("read error: {e}");
                break;
            }
        }

        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/exit" || trimmed == "/quit" {
            break;
        }

        let messages = vec![LlmMessage::user(trimmed)];
        match provider.generate(messages, vec![]).await {
            Ok(mut rx) => {
                let mut thinking_shown = false;
                let mut content_started = false;

                while let Some(event) = rx.recv().await {
                    match event {
                        LlmEvent::ThinkingDelta { delta } => {
                            if !thinking_shown {
                                thinking_shown = true;
                                eprint!("\n\x1b[90m[thinking]\x1b[0m ");
                            }
                            eprint!("\x1b[90m{delta}\x1b[0m");
                            let _ = io::stderr().flush();
                        }
                        LlmEvent::ContentDelta { delta } => {
                            if !content_started {
                                content_started = true;
                                if thinking_shown {
                                    eprintln!();
                                }
                                println!("\n---------Content---------");
                            }
                            print!("{delta}");
                            let _ = io::stdout().flush();
                        }
                        LlmEvent::ToolCallStart { name, .. } => {
                            eprintln!("\n\x1b[90m⚙ {name}...\x1b[0m");
                        }
                        LlmEvent::ToolCallEnd {
                            name, arguments, ..
                        } => {
                            let preview = truncate(&arguments, 120);
                            eprintln!("\n\x1b[90m⚙ {name}({preview})\x1b[0m");
                        }
                        LlmEvent::ToolCallDelta { .. } => {}
                        LlmEvent::Usage { used_tokens } => {
                            if used_tokens > 0 {
                                eprintln!("\x1b[90m[{used_tokens} tokens]\x1b[0m");
                            }
                        }
                        LlmEvent::Done { .. } => {
                            if content_started {
                                println!("\n---------Content Done---------");
                            }
                            break;
                        }
                        LlmEvent::Error { message } => {
                            eprintln!("\x1b[91mError: {message}\x1b[0m");
                            break;
                        }
                    }
                }
                println!();
            }
            Err(e) => {
                eprintln!("\x1b[91m{e}\x1b[0m");
            }
        }
    }

    Ok(())
}

// ─── Args & Input ────────────────────────────────────────────────────────

struct CliArgs {
    no_stream: bool,
    env_file: Option<String>,
    prompt_args: Vec<String>,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> anyhow::Result<CliArgs> {
    let _bin = args.next();
    let mut no_stream = false;
    let mut env_file = None;
    let mut prompt_args = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--no-stream" | "-n" => no_stream = true,
            "--env-file" => {
                let Some(path) = args.next() else {
                    bail!(
                        "Missing value for --env-file. Usage: tycoder [--env-file PATH] [--no-stream|-n] [PROMPT...]"
                    );
                };
                env_file = Some(path);
            }
            other if other.starts_with('-') => {
                bail!(
                    "Unknown flag: {other}. Usage: tycoder [--env-file PATH] [--no-stream|-n] [PROMPT...]"
                );
            }
            _ => prompt_args.push(arg),
        }
    }

    Ok(CliArgs {
        no_stream,
        env_file,
        prompt_args,
    })
}

/// 返回 `Some(text)` 表示 one-shot，`None` 表示进入 REPL。
fn read_input(prompt_args: Vec<String>) -> anyhow::Result<Option<String>> {
    if !prompt_args.is_empty() {
        return Ok(Some(prompt_args.join(" ")));
    }

    let stdin = io::stdin();
    if !stdin.is_terminal() {
        let mut input = String::new();
        stdin
            .lock()
            .read_to_string(&mut input)
            .context("Failed to read stdin")?;
        return Ok(Some(input.trim().to_string()));
    }

    Ok(None)
}

fn truncate(s: &str, max: usize) -> &str {
    if s.len() <= max {
        s
    } else {
        let mut boundary = max.saturating_sub(3);
        while !s.is_char_boundary(boundary) {
            boundary -= 1;
        }
        &s[..boundary]
    }
}
