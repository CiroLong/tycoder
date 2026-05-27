//! Anthropic 验证程序
//!
//! 从 `.env` 文件读取 ANTHROPIC_URL + ANTHROPIC_API_KEY，
//! 使用 tycoder-ai crate 发起一次非流式 + 一次流式对话验证。
//!
//! 运行方式：
//!   cargo run -p tycoder-ai --example verify_anthropic
//!
//! .env 文件需要添加：
//!   ANTHROPIC_URL=https://api.anthropic.com/v1
//!   ANTHROPIC_API_KEY=sk-ant-your-key-here

use std::collections::HashMap;
use std::path::Path;

fn load_env(path: &Path) -> HashMap<String, String> {
    let content = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("无法读取 .env 文件 {:?}: {e}", path);
            eprintln!("请创建该文件并填入 ANTHROPIC_URL 和 ANTHROPIC_API_KEY");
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

fn prettify_json(raw: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(v) => serde_json::to_string_pretty(&v).unwrap_or_else(|_| raw.to_string()),
        Err(_) => raw.to_string(),
    }
}

#[tokio::main]
async fn main() {
    let env_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".env");
    let env = load_env(&env_path);

    let base_url = env
        .get("ANTHROPIC_URL")
        .cloned()
        .unwrap_or_else(|| "https://api.deepseek.com/anthropic".to_string());
    let api_key = env.get("ANTHROPIC_API_KEY").cloned().unwrap_or_default();

    if api_key.is_empty() {
        eprintln!("错误：.env 中未设置 ANTHROPIC_API_KEY");
        std::process::exit(1);
    }

    println!("=== tycoder-ai Anthropic 验证 ===\n");
    println!("base_url: {base_url}");
    println!("api_key:  {}...", &api_key[..api_key.len().min(8)]);
    println!();

    let model = "deepseek-v4-pro";
    let system_msg = "用中文回答";
    let user_msg = "用一句话介绍 Rust 语言";

    // ── 1. 原始 HTTP 请求诊断 ──
    println!("--- 原始 HTTP 请求诊断 ---");
    let url = format!("{}/messages", base_url.trim_end_matches('/'));
    println!("URL: {url}");

    let body = serde_json::json!({
        "model": model,
        "max_tokens": 256,
        "messages": [
            {"role": "user", "content": user_msg}
        ],
        "system": system_msg,
    });
    println!(
        "Request body:\n{}\n",
        serde_json::to_string_pretty(&body).unwrap()
    );

    let http = reqwest::Client::new();
    match http
        .post(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            let raw_body = resp.text().await.unwrap_or_default();
            println!("HTTP {status}");
            println!("Raw response body:\n{}\n", prettify_json(&raw_body));
        }
        Err(e) => eprintln!("原始 HTTP 请求失败: {e}"),
    }

    // ── 2. AiClient 封装调用 ──
    let client = tycoder_ai::AiClient::new(tycoder_ai::Protocol::Anthropic, &base_url, &api_key);

    println!("--- chat() 通过 AiClient ---");
    let req = tycoder_ai::ChatRequest::new(
        model,
        vec![
            tycoder_ai::ChatMessage::system(system_msg),
            tycoder_ai::ChatMessage::user(user_msg),
        ],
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

    // ── 3. 流式调用 ──
    println!("\n--- chat_stream() 流式 ---");
    let req = tycoder_ai::ChatRequest::new(
        model,
        vec![
            tycoder_ai::ChatMessage::system(system_msg),
            tycoder_ai::ChatMessage::user(user_msg),
        ],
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
