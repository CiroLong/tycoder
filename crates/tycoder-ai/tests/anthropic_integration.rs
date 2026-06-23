//! Anthropic provider 集成测试。
//!
//! 使用 mock HTTP server 模拟 Anthropic Messages API 的 SSE 流，
//! 验证 `AnthropicProvider` 端到端产生正确的 `LlmEvent`。

use std::time::Duration;

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};
use tycoder_ai::providers::anthropic::AnthropicProvider;
use tycoder_core::llm::{LlmClientConfig, LlmEvent, LlmProvider};

fn drain_events(rx: &mut tokio::sync::mpsc::UnboundedReceiver<LlmEvent>) -> Vec<LlmEvent> {
    let mut events = Vec::new();
    while let Ok(event) = rx.try_recv() {
        events.push(event);
    }
    events
}

fn test_config(base_url: String) -> LlmClientConfig {
    LlmClientConfig {
        base_url,
        api_key: "sk-ant-test".into(),
        model_id: "claude-sonnet-4-6".into(),
        max_tokens: Some(1024),
        context_limit: Some(200_000),
        ..LlmClientConfig::default()
    }
}

async fn serve_sse(port: u16, body: Vec<u8>) {
    let listener = TcpListener::bind(format!("127.0.0.1:{port}"))
        .await
        .unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 4096];
        let _ = socket.read(&mut request).await.unwrap();
        socket.write_all(&body).await.unwrap();
        socket.flush().await.unwrap();
    });
    // Give server time to bind
    tokio::time::sleep(Duration::from_millis(100)).await;
}

#[tokio::test]
async fn anthropic_streams_text_delta() {
    let port = 14001u16;
    let body = b"HTTP/1.1 200 OK\r\n\
        content-type: text/event-stream\r\n\
        connection: close\r\n\
        \r\n\
        event: message_start\n\
        data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"usage\":{\"input_tokens\":10}}}\n\
        \n\
        event: content_block_start\n\
        data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\
        \n\
        event: content_block_delta\n\
        data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\
        \n\
        event: content_block_delta\n\
        data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}\n\
        \n\
        event: content_block_stop\n\
        data: {\"type\":\"content_block_stop\",\"index\":0}\n\
        \n\
        event: message_delta\n\
        data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\
        \n\
        event: message_stop\n\
        data: {\"type\":\"message_stop\"}\n\
        \n";

    serve_sse(port, body.to_vec()).await;

    let config = test_config(format!("http://127.0.0.1:{port}"));
    let provider = AnthropicProvider::new(config);
    let mut rx = provider
        .generate(vec![tycoder_core::llm::LlmMessage::user("hi")], vec![])
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_secs(1)).await;
    let events = drain_events(&mut rx);

    let text: String = events
        .iter()
        .filter_map(|e| match e {
            LlmEvent::ContentDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Hello world");

    assert!(
        events
            .iter()
            .any(|e| matches!(e, LlmEvent::Done { finish_reason } if finish_reason == "end_turn")),
        "expected Done with end_turn, got: {events:?}"
    );
}

#[tokio::test]
async fn anthropic_streams_tool_use() {
    let port = 14002u16;
    let body = b"HTTP/1.1 200 OK\r\n\
        content-type: text/event-stream\r\n\
        connection: close\r\n\
        \r\n\
        event: message_start\n\
        data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"usage\":{\"input_tokens\":20}}}\n\
        \n\
        event: content_block_start\n\
        data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"read\"}}\n\
        \n\
        event: content_block_delta\n\
        data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"\"}}\n\
        \n\
        event: content_block_delta\n\
        data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"Cargo.toml\\\"}\"}}\n\
        \n\
        event: content_block_stop\n\
        data: {\"type\":\"content_block_stop\",\"index\":0}\n\
        \n\
        event: message_stop\n\
        data: {\"type\":\"message_stop\"}\n\
        \n";

    serve_sse(port, body.to_vec()).await;

    let config = test_config(format!("http://127.0.0.1:{port}"));
    let provider = AnthropicProvider::new(config);
    let mut rx = provider
        .generate(
            vec![tycoder_core::llm::LlmMessage::user("read Cargo.toml")],
            vec![],
        )
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_secs(1)).await;
    let events = drain_events(&mut rx);

    assert!(
        events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { call_id, name, .. }
            if call_id == "toolu_01" && name == "read"
        )),
        "expected ToolCallStart, got: {events:?}"
    );

    let deltas: String = events
        .iter()
        .filter_map(|e| match e {
            LlmEvent::ToolCallDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deltas, r#"{"path":"Cargo.toml"}"#);

    assert!(
        events
            .iter()
            .any(|e| matches!(e, LlmEvent::ToolCallEnd { .. }))
    );
    assert!(events.iter().any(|e| matches!(e, LlmEvent::Done { .. })));
}

#[tokio::test]
async fn anthropic_handles_error_event() {
    let port = 14003u16;
    let body = b"HTTP/1.1 200 OK\r\n\
        content-type: text/event-stream\r\n\
        connection: close\r\n\
        \r\n\
        event: message_start\n\
        data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"usage\":{\"input_tokens\":5}}}\n\
        \n\
        event: error\n\
        data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\
        \n";

    serve_sse(port, body.to_vec()).await;

    let config = test_config(format!("http://127.0.0.1:{port}"));
    let provider = AnthropicProvider::new(config);
    let mut rx = provider
        .generate(vec![tycoder_core::llm::LlmMessage::user("hi")], vec![])
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_secs(1)).await;
    let events = drain_events(&mut rx);

    assert!(
        events
            .iter()
            .any(|e| matches!(e, LlmEvent::Error { message } if message == "Overloaded")),
        "expected Error event, got: {events:?}"
    );
}
