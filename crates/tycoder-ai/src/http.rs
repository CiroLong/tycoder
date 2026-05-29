//! Provider 共享基础设施：HTTP 客户端构建、流式请求重试循环、SSE 行解析。
//!
//! 所有 LLM provider 的 HTTP 流式请求都遵循相同的模式：
//! 构建 client → 带重试的 POST 请求 → 解析 SSE 字节流。
//! 本模块将这一公共骨架提取为泛型函数，各 provider 只需提供
//! SSE 事件处理和请求体构造。

use futures_util::StreamExt;
use tokio::sync::mpsc;
use tycoder_core::llm::{LlmClientConfig, LlmError, LlmEvent};

use crate::{
    providers::StreamEventParser,
    retry::RetryPolicy,
    sse_decoder::SseStreamParser,
};

/// 根据 LlmClientConfig 构建 reqwest::Client。
pub fn build_client(config: &LlmClientConfig) -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(config.connect_timeout_secs))
        .read_timeout(std::time::Duration::from_secs(config.read_timeout_secs))
        .build()
        .unwrap_or_else(|e| {
            tracing::error!("Failed to create HTTP client: {e}");
            reqwest::Client::new()
        })
}


/// 读取非 2xx 响应体；传输失败时记录并返回空串（仍附带 HTTP 状态码）。
pub async fn read_http_error_body(response: reqwest::Response, endpoint: &str) -> String {
    match response.text().await {
        Ok(text) => text,
        Err(error) => {
            tracing::warn!(
                endpoint = %redacted_endpoint(endpoint),
                error = %error,
                "failed to read LLM error response body"
            );
            String::new()
        }
    }
}



fn truncate_str(s: &str, max_chars: usize) -> &str {
    if s.len() <= max_chars {
        s
    } else {
        let mut boundary = max_chars;
        while !s.is_char_boundary(boundary) {
            boundary -= 1;
        }
        &s[..boundary]
    }
}

pub fn classify_error(status: u16, text: String) -> LlmError {
    if status >= 500 {
        LlmError::ServerError {
            status,
            message: text,
        }
    } else {
        LlmError::ClientError {
            status,
            message: text,
        }
    }
}

pub fn transport_error(stage: &str, endpoint: &str, error: reqwest::Error) -> LlmError {
    let source_chain = error_source_chain(&error);
    let endpoint = redacted_endpoint(endpoint);
    LlmError::Transport(format!(
        "{stage} failed for {endpoint}: {error}{source_chain}"
    ))
}

pub fn stream_body_error(
    endpoint: &str,
    status: u16,
    content_type: Option<&str>,
    content_encoding: Option<&str>,
    bytes_read: usize,
    error: reqwest::Error,
) -> LlmError {
    let source_chain = error_source_chain(&error);
    let endpoint = redacted_endpoint(endpoint);
    LlmError::Transport(format!(
        "read streaming response body failed for {endpoint}: status={status}, content-type={}, \
         content-encoding={}, bytes-read={bytes_read}: {error}{source_chain}",
        content_type.unwrap_or("<missing>"),
        content_encoding.unwrap_or("<missing>"),
    ))
}

fn error_source_chain(error: &reqwest::Error) -> String {
    let mut message = String::new();
    let mut source = std::error::Error::source(error);
    while let Some(error) = source {
        message.push_str("; caused by: ");
        message.push_str(&error.to_string());
        source = error.source();
    }
    message
}

fn redacted_endpoint(endpoint: &str) -> String {
    let Ok(mut url) = reqwest::Url::parse(endpoint) else {
        return endpoint
            .split_once('?')
            .map(|(base, _)| format!("{base}?<redacted>"))
            .unwrap_or_else(|| endpoint.to_string());
    };
    let Some(query) = url.query() else {
        return url.to_string();
    };
    if query.is_empty() {
        return url.to_string();
    }
    let pairs = url
        .query_pairs()
        .map(|(key, value)| {
            let redacted = is_sensitive_query_key(&key);
            (
                key.into_owned(),
                if redacted {
                    "<redacted>".to_string()
                } else {
                    value.into_owned()
                },
            )
        })
        .collect::<Vec<_>>();
    url.query_pairs_mut().clear().extend_pairs(pairs);
    url.to_string()
}

fn is_sensitive_query_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "key" | "api_key" | "apikey" | "access_token" | "token" | "authorization"
    )
}

// ─── 统一 SSE 流式请求 ─────────────────────────────────────────────────

/// 发起带重试的 HTTP POST SSE 流式请求。
///
/// 使用 [`SseStreamParser`]（Layer 1）统一处理 `data:` 和 `event:`+`data:`
/// 两种 SSE 协议，再委派给 `parser`（Layer 2，[`StreamEventParser`]）做
/// provider 特定的内容解析。
pub async fn stream_sse(
    client: reqwest::Client,
    endpoint: String,
    headers: Vec<(String, String)>,
    body: serde_json::Value,
    retry: RetryPolicy,
    tx: mpsc::UnboundedSender<LlmEvent>,
    parser: &mut impl StreamEventParser,
) -> Result<(), LlmError> {
    let mut attempt = 0;

    loop {
        attempt += 1;
        let mut req = client
            .post(&endpoint)
            .header("content-type", "application/json");
        for (key, value) in &headers {
            req = req.header(key.as_str(), value.as_str());
        }

        let response = match req.json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                if retry.should_retry_transport(attempt) {
                    let delay = retry.delay(attempt);
                    tracing::warn!(
                        "LLM request failed with transport error (attempt {attempt}/{}), retrying \
                         after {}ms: {e}",
                        retry.max_transport_retries,
                        delay.as_millis(),
                    );
                    tokio::time::sleep(delay).await;
                    continue;
                }
                return Err(transport_error("send request", &endpoint, e));
            }
        };

        let status = response.status();
        if status.is_success() {
            match parse_sse_response_body(response, &tx, parser).await {
                Ok(()) => return Ok(()),
                Err(LlmError::Transport(msg)) => {
                    if retry.should_retry_transport(attempt) {
                        let delay = retry.delay(attempt);
                        tracing::warn!(
                            "LLM stream read failed with transport error (attempt {attempt}/{}), \
                             retrying after {}ms: {msg}",
                            retry.max_transport_retries,
                            delay.as_millis(),
                        );
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(LlmError::Transport(msg));
                }
                Err(e) => return Err(e),
            }
        }

        if retry.should_retry(attempt, status.as_u16()) {
            let delay = retry.delay(attempt);
            tracing::warn!(
                "LLM request failed with {status}, retrying (attempt {attempt}/{}) after {}ms",
                retry.max_retries,
                delay.as_millis()
            );
            tokio::time::sleep(delay).await;
            continue;
        }

        let text = read_http_error_body(response, &endpoint).await;
        return Err(classify_error(status.as_u16(), text));
    }
}

/// 解析 SSE 响应体：字节 → UTF-8 → SSE 行 → `SseEvent` → `StreamEventParser`。
async fn parse_sse_response_body(
    response: reqwest::Response,
    tx: &mpsc::UnboundedSender<LlmEvent>,
    parser: &mut impl StreamEventParser,
) -> Result<(), LlmError> {
    let endpoint = response.url().to_string();
    let status = response.status();
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let content_encoding = response
        .headers()
        .get(reqwest::header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let mut stream = response.bytes_stream();
    let mut sse_parser = SseStreamParser::new();
    let mut bytes_read = 0usize;
    let mut has_data = false;
    let mut body_preview = String::new();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| {
            stream_body_error(
                &endpoint,
                status.as_u16(),
                content_type.as_deref(),
                content_encoding.as_deref(),
                bytes_read,
                e,
            )
        })?;
        bytes_read += bytes.len();
        if body_preview.is_empty() && !bytes.is_empty() {
            body_preview = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]).to_string();
        }
        for event in sse_parser.push_chunk(&bytes) {
            has_data = true;
            parser.ingest_event(event, tx);
        }
    }

    if let Some(event) = sse_parser.finish() {
        has_data = true;
        parser.ingest_event(event, tx);
    }

    parser.stream_ended(tx);

    if bytes_read > 0 && !has_data {
        return Err(LlmError::StreamParse(format!(
            "LLM returned 200 but no SSE data found. Content-Type: {}, bytes: {}, preview: {}",
            content_type.as_deref().unwrap_or("<missing>"),
            bytes_read,
            truncate_str(&body_preview, 256),
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, Mutex},
        time::Duration,
    };

    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
        sync::mpsc,
    };
    use tycoder_core::llm::{LlmClientConfig, LlmEvent};

    use crate::{providers::StreamEventParser, sse_decoder::SseEvent};

    use super::*;

    /// A simple parser that captures SSE data lines into a shared Vec.
    struct CapturingParser {
        lines: Arc<Mutex<Vec<String>>>,
        done_sent: bool,
    }

    impl StreamEventParser for CapturingParser {
        fn ingest_event(&mut self, event: SseEvent, _tx: &mpsc::UnboundedSender<LlmEvent>) {
            self.lines.lock().unwrap().push(event.data);
        }

        fn stream_ended(&mut self, tx: &mpsc::UnboundedSender<LlmEvent>) {
            if !self.done_sent {
                self.done_sent = true;
                let _ = tx.send(LlmEvent::Done {
                    finish_reason: "stop".into(),
                });
            }
        }
    }

    #[tokio::test]
    async fn streaming_client_uses_idle_read_timeout_not_total_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 1024];
            let _ = socket.read(&mut request).await.unwrap();
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\n\
                      content-type: text/event-stream\r\n\
                      connection: close\r\n\
                      \r\n",
                )
                .await
                .unwrap();
            socket.write_all(b"data: first\n\n").await.unwrap();
            socket.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(600)).await;
            socket.write_all(b"data: second\n\n").await.unwrap();
            socket.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(600)).await;
            socket.write_all(b"data: third\n\n").await.unwrap();
            socket.flush().await.unwrap();
        });

        let config = LlmClientConfig {
            connect_timeout_secs: 1,
            read_timeout_secs: 1,
            ..LlmClientConfig::default()
        };
        let client = build_client(&config);
        let (tx, _rx) = mpsc::unbounded_channel();
        let lines = Arc::new(Mutex::new(Vec::new()));

        let mut parser = CapturingParser {
            lines: Arc::clone(&lines),
            done_sent: false,
        };

        stream_sse(
            client,
            format!("http://{addr}/stream"),
            Vec::new(),
            serde_json::json!({}),
            RetryPolicy {
                max_retries: 0,
                base_delay_ms: 1,
                max_transport_retries: 0,
            },
            tx,
            &mut parser,
        )
        .await
        .unwrap();

        let lines = lines.lock().unwrap().clone();
        assert_eq!(lines, vec!["first", "second", "third"]);
    }

    #[test]
    fn transport_errors_redact_sensitive_query_values() {
        let endpoint = redacted_endpoint(
            "https://generativelanguage.googleapis.com/v1/models/m:streamGenerateContent?alt=sse&key=secret",
        );

        assert!(endpoint.contains("alt=sse"));
        assert!(endpoint.contains("key=%3Credacted%3E"));
        assert!(!endpoint.contains("secret"));
    }
}
