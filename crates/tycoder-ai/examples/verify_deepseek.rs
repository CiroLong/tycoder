//! DeepSeek 验证程序
//!
//! 从 `.env` 文件读取 DEEPSEEK_URL + DEEPSEEK_API_KEY，
//! 使用 tycoder-ai crate 发起一次非流式 + 一次流式对话验证。
//!
//! 运行方式：
//!   cargo run -p tycoder-ai --example verify_deepseek
//!
//! .env 文件格式（放在 crates/tycoder-ai/.env）：
//!   DEEPSEEK_URL=https://api.deepseek.com/v1
//!   DEEPSEEK_API_KEY=sk-your-key-here

use std::collections::HashMap;
use std::path::Path;

fn load_env(path: &Path) -> HashMap<String, String> {
    let content = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("无法读取 .env 文件 {:?}: {e}", path);
            eprintln!("请创建该文件并填入 DEEPSEEK_URL 和 DEEPSEEK_API_KEY");
            std::process::exit(1);
        }
    };

    let mut map = HashMap::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((key, value)) = trimmed.split_once('=') {
            map.insert(key.trim().to_string(), value.trim().to_string());
        }
    }
    map
}

#[tokio::main]
async fn main() {
    let env_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".env");
    let env = load_env(&env_path);

    let base_url = env
        .get("DEEPSEEK_URL")
        .cloned()
        .unwrap_or_else(|| "https://api.deepseek.com".to_string());
    let api_key = env.get("DEEPSEEK_API_KEY").cloned().unwrap_or_default();

    if api_key.is_empty() {
        eprintln!("错误：.env 中未设置 DEEPSEEK_API_KEY");
        std::process::exit(1);
    }

    println!("=== tycoder-ai DeepSeek 验证 ===\n");
    println!("base_url: {base_url}");
    println!("api_key:  {}...", &api_key[..api_key.len().min(8)]);
    println!();

    let client = tycoder_ai::AiClient::new(tycoder_ai::Protocol::OpenAI, &base_url, &api_key);

    // ── 非流式调用 ──
    println!("--- chat() 非流式 ---");
    let req = tycoder_ai::ChatRequest::new(
        "deepseek-chat",
        vec![tycoder_ai::ChatMessage::user("用一句话介绍 Rust 语言")],
    )
    .max_tokens(256);

    match client.chat(req).await {
        Ok(resp) => {
            println!("content: {}", resp.content);
            if let Some(usage) = &resp.usage {
                println!(
                    "usage:   input={} output={}",
                    usage.input_tokens, usage.output_tokens
                );
            }
        }
        Err(e) => eprintln!("非流式调用失败: {e}"),
    }

    // ── 流式调用 ──
    println!("\n--- chat_stream() 流式 ---");
    let req = tycoder_ai::ChatRequest::new(
        "deepseek-chat",
        vec![tycoder_ai::ChatMessage::user("用一句话介绍 Rust 语言")],
    )
    .max_tokens(256);

    match client.chat_stream(req).await {
        Ok(mut stream) => {
            use futures_util::StreamExt;
            print!("stream:  ");
            while let Some(chunk) = stream.next().await {
                match chunk {
                    Ok(text) => print!("{text}"),
                    Err(e) => eprint!("\n[流错误: {e}]"),
                }
            }
            println!();
        }
        Err(e) => eprintln!("流式调用失败: {e}"),
    }

    println!("\n=== 验证完成 ===");
}
