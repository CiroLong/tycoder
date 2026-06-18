use std::collections::VecDeque;
use std::pin::Pin;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::Url;
use serde_json::Value;
use tokio::time;

use crate::codec::{WireMethod, WireRequest, WireResponse};
use crate::error::{AiError, AiErrorKind, AiResult};
use crate::provider::{AiEventStream, BoxFuture, HeaderMap};
use crate::retry::RetryPolicy;
use crate::sse::{SseEvent, SseParser};
use crate::timeout::TimeoutPolicy;

/// Reqwest-backed JSON transport for provider HTTP calls.
///
/// This layer is deliberately lower than provider adapters: it sends already
/// encoded [`WireRequest`] values and returns raw JSON [`WireResponse`] values
/// for codecs to interpret.
#[derive(Clone, Debug)]
pub struct ReqwestTransport {
    client: reqwest::Client,
    base_url: Url,
}

/// SSE stream returned by [`ReqwestTransport::send_sse`].
pub struct ReqwestSseStream {
    parser: Option<SseParser>,
    pending: VecDeque<SseEvent>,
    read_idle: Option<Duration>,
    stream: Pin<Box<dyn futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send>>,
}

impl ReqwestTransport {
    /// Builds a transport for a provider base URL.
    ///
    /// The base URL is normalized with a trailing slash so paths like `/v1`
    /// are preserved when request paths are joined.
    pub fn new(base_url: impl AsRef<str>, timeout: &TimeoutPolicy) -> AiResult<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(timeout.connect)
            .timeout(timeout.per_attempt)
            .build()
            .map_err(|error| {
                AiError::new(AiErrorKind::Network, "failed to build reqwest client")
                    .with_source(error)
            })?;

        let base_url = normalize_base_url(base_url.as_ref());
        let base_url = Url::parse(&base_url).map_err(|error| {
            AiError::invalid_request("invalid provider base URL").with_source(error)
        })?;

        Ok(Self { client, base_url })
    }

    /// Sends a JSON request and decodes a successful JSON response.
    ///
    /// Non-2xx responses are converted into [`AiError`] with a stable
    /// [`AiErrorKind`]. Response bodies are not copied verbatim into the error
    /// message to avoid leaking prompts or provider diagnostics by default.
    pub async fn send_json(
        &self,
        request: WireRequest,
        timeout: Option<&TimeoutPolicy>,
    ) -> AiResult<WireResponse> {
        self.send_json_with_policy(request, timeout, None).await
    }

    /// Sends a JSON request with retry and overall timeout policy.
    pub async fn send_json_with_policy(
        &self,
        request: WireRequest,
        timeout: Option<&TimeoutPolicy>,
        retry: Option<&RetryPolicy>,
    ) -> AiResult<WireResponse> {
        self.retry_request(request, timeout, retry, |transport, request, timeout| {
            Box::pin(async move { transport.send_json_once(request, &timeout).await })
        })
        .await
    }

    async fn send_json_once(
        &self,
        request: WireRequest,
        timeout: &TimeoutPolicy,
    ) -> AiResult<WireResponse> {
        let url = self.url_for(&request)?;
        let method = to_reqwest_method(request.method);
        let mut builder = self.client.request(method, url);

        for (name, value) in &request.headers {
            builder = builder.header(name, value);
        }

        builder = builder.timeout(timeout.per_attempt);

        if let Some(body) = request.body {
            builder = builder.json(&body);
        }

        let response = builder.send().await.map_err(map_reqwest_error)?;
        let status = response.status().as_u16();
        let headers = response_headers(response.headers());
        let request_id = request_id_from_headers(&headers);
        let retry_after = retry_after_from_headers(&headers);

        if !(200..300).contains(&status) {
            let body = response.text().await.unwrap_or_default();
            let mut error = AiError::new(
                classify_provider_error(status, &body),
                http_error_message(status, &body),
            )
            .with_status(status);
            if let Some(request_id) = request_id {
                error = error.with_request_id(request_id);
            }
            if let Some(retry_after) = retry_after {
                error = error.with_retry_after(retry_after);
            }
            return Err(error);
        }

        let body = if response.content_length() == Some(0) {
            Value::Null
        } else {
            response.json::<Value>().await.map_err(|error| {
                AiError::new(AiErrorKind::Serialization, "failed to decode JSON response")
                    .with_source(error)
            })?
        };

        Ok(WireResponse {
            status,
            headers,
            body,
        })
    }

    /// Sends a JSON request and returns parsed Server-Sent Events.
    pub async fn send_sse(
        &self,
        request: WireRequest,
        timeout: Option<&TimeoutPolicy>,
    ) -> AiResult<ReqwestSseStream> {
        self.send_sse_with_policy(request, timeout, None, false)
            .await
    }

    /// Sends an SSE request with retry and stream idle timeout policy.
    ///
    /// When `retry_before_first_event` is true, the transport waits for the
    /// first parsed event before returning. If that first read fails with a
    /// retryable error, the whole request is retried because no event has been
    /// emitted to the caller yet.
    pub async fn send_sse_with_policy(
        &self,
        request: WireRequest,
        timeout: Option<&TimeoutPolicy>,
        retry: Option<&RetryPolicy>,
        retry_before_first_event: bool,
    ) -> AiResult<ReqwestSseStream> {
        self.retry_request(request, timeout, retry, |transport, request, timeout| {
            Box::pin(async move {
                let mut stream = transport.send_sse_once(request, &timeout).await?;
                if retry_before_first_event {
                    match stream.next().await {
                        Some(Ok(event)) => stream.pending.push_back(event),
                        Some(Err(error)) => return Err(error),
                        None => {}
                    }
                }
                Ok(stream)
            })
        })
        .await
    }

    async fn send_sse_once(
        &self,
        request: WireRequest,
        timeout: &TimeoutPolicy,
    ) -> AiResult<ReqwestSseStream> {
        let mut builder = self.request_builder(&request)?;
        builder = builder.header("accept", "text/event-stream");
        builder = builder.timeout(timeout.per_attempt);

        if let Some(body) = request.body {
            builder = builder.json(&body);
        }

        let response = builder.send().await.map_err(map_reqwest_error)?;
        let status = response.status().as_u16();
        let headers = response_headers(response.headers());
        let request_id = request_id_from_headers(&headers);
        let retry_after = retry_after_from_headers(&headers);

        if !(200..300).contains(&status) {
            let body = response.text().await.unwrap_or_default();
            let mut error = AiError::new(
                classify_provider_error(status, &body),
                http_error_message(status, &body),
            )
            .with_status(status);
            if let Some(request_id) = request_id {
                error = error.with_request_id(request_id);
            }
            if let Some(retry_after) = retry_after {
                error = error.with_retry_after(retry_after);
            }
            return Err(error);
        }

        Ok(ReqwestSseStream {
            parser: Some(SseParser::new()),
            pending: VecDeque::new(),
            read_idle: timeout.read_idle,
            stream: Box::pin(response.bytes_stream()),
        })
    }

    async fn retry_request<T, F>(
        &self,
        request: WireRequest,
        timeout: Option<&TimeoutPolicy>,
        retry: Option<&RetryPolicy>,
        mut send_once: F,
    ) -> AiResult<T>
    where
        F: for<'a> FnMut(
            &'a ReqwestTransport,
            WireRequest,
            TimeoutPolicy,
        ) -> BoxFuture<'a, AiResult<T>>,
    {
        let timeout = timeout.cloned().unwrap_or_default();
        let mut retry = retry.cloned().unwrap_or_else(RetryPolicy::single_attempt);
        retry.max_attempts = retry.max_attempts.max(1);

        let started = Instant::now();
        let mut last_error = None;

        for attempt in 0..retry.max_attempts {
            let Some(remaining) = timeout.overall.checked_sub(started.elapsed()) else {
                return Err(retry_exhausted_or_timeout(attempt, last_error));
            };

            let mut attempt_timeout = timeout.clone();
            attempt_timeout.per_attempt = attempt_timeout.per_attempt.min(remaining);

            match send_once(self, request.clone(), attempt_timeout).await {
                Ok(response) => return Ok(response),
                Err(error) => {
                    let retryable = retry.should_retry_error(&error);
                    let is_last_attempt = attempt + 1 >= retry.max_attempts;
                    if is_last_attempt || !retryable {
                        return if attempt > 0 && retryable {
                            Err(retry_exhausted(attempt + 1, error))
                        } else {
                            Err(error)
                        };
                    }

                    let delay = retry.delay_for_error(attempt + 1, &error);
                    last_error = Some(error);

                    let Some(remaining_after_error) =
                        timeout.overall.checked_sub(started.elapsed())
                    else {
                        return Err(retry_exhausted_or_timeout(attempt + 1, last_error));
                    };

                    if delay > remaining_after_error {
                        return Err(retry_exhausted_or_timeout(attempt + 1, last_error));
                    }

                    if !delay.is_zero() {
                        time::sleep(delay).await;
                    }
                }
            }
        }

        Err(retry_exhausted_or_timeout(retry.max_attempts, last_error))
    }

    fn request_builder(&self, request: &WireRequest) -> AiResult<reqwest::RequestBuilder> {
        let url = self.url_for(request)?;
        let method = to_reqwest_method(request.method);
        let mut builder = self.client.request(method, url);

        for (name, value) in &request.headers {
            builder = builder.header(name, value);
        }

        Ok(builder)
    }

    fn url_for(&self, request: &WireRequest) -> AiResult<Url> {
        let mut url = self
            .base_url
            .join(request.path.trim_start_matches('/'))
            .map_err(|error| {
                AiError::invalid_request("invalid provider request path").with_source(error)
            })?;

        if !request.query.is_empty() {
            url.query_pairs_mut().extend_pairs(request.query.iter());
        }

        Ok(url)
    }
}

impl AiEventStream<SseEvent> for ReqwestSseStream {
    fn next<'a>(&'a mut self) -> BoxFuture<'a, Option<AiResult<SseEvent>>> {
        Box::pin(async move {
            loop {
                if let Some(event) = self.pending.pop_front() {
                    return Some(Ok(event));
                }

                let next_chunk = match self.read_idle {
                    Some(read_idle) => match time::timeout(read_idle, self.stream.next()).await {
                        Ok(value) => value,
                        Err(_) => {
                            return Some(Err(AiError::new(
                                AiErrorKind::Timeout,
                                "SSE stream read idle timeout expired",
                            )));
                        }
                    },
                    None => self.stream.next().await,
                };

                match next_chunk {
                    Some(Ok(chunk)) => {
                        let parser = self.parser.as_mut()?;

                        match parser.push(&chunk) {
                            Ok(events) => self.pending.extend(events),
                            Err(error) => return Some(Err(error)),
                        }
                    }
                    Some(Err(error)) => return Some(Err(map_reqwest_error(error))),
                    None => {
                        let parser = self.parser.take()?;

                        match parser.finish() {
                            Ok(events) => {
                                self.pending.extend(events);
                                if self.pending.is_empty() {
                                    return None;
                                }
                            }
                            Err(error) => return Some(Err(error)),
                        }
                    }
                }
            }
        })
    }
}

fn to_reqwest_method(method: WireMethod) -> reqwest::Method {
    match method {
        WireMethod::Get => reqwest::Method::GET,
        WireMethod::Post => reqwest::Method::POST,
        WireMethod::Put => reqwest::Method::PUT,
        WireMethod::Patch => reqwest::Method::PATCH,
        WireMethod::Delete => reqwest::Method::DELETE,
    }
}

fn normalize_base_url(base_url: &str) -> String {
    if base_url.ends_with('/') {
        base_url.to_owned()
    } else {
        format!("{base_url}/")
    }
}

fn response_headers(headers: &reqwest::header::HeaderMap) -> HeaderMap {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.as_str().to_owned(), value.to_owned()))
        })
        .collect()
}

fn request_id_from_headers(headers: &HeaderMap) -> Option<String> {
    ["x-request-id", "request-id", "cf-ray"]
        .iter()
        .find_map(|name| headers.get(*name).cloned())
}

fn retry_after_from_headers(headers: &HeaderMap) -> Option<Duration> {
    headers
        .get("retry-after")
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_secs)
}

fn map_reqwest_error(error: reqwest::Error) -> AiError {
    let kind = if error.is_timeout() {
        AiErrorKind::Timeout
    } else if error.is_decode() {
        AiErrorKind::Serialization
    } else if error.is_request() || error.is_connect() {
        AiErrorKind::Network
    } else {
        AiErrorKind::Provider
    };

    AiError::new(kind, "provider HTTP request failed").with_source(error)
}

fn retry_exhausted(attempts: usize, error: AiError) -> AiError {
    let status = error.status;
    let request_id = error.request_id.clone();
    let retry_after = error.retry_after;
    let provider = error.provider.clone();

    let mut exhausted = AiError::new(
        AiErrorKind::RetryExhausted,
        format!("provider request retry attempts exhausted after {attempts} attempts"),
    )
    .with_source(error);

    if let Some(status) = status {
        exhausted = exhausted.with_status(status);
    }
    if let Some(request_id) = request_id {
        exhausted = exhausted.with_request_id(request_id);
    }
    if let Some(retry_after) = retry_after {
        exhausted = exhausted.with_retry_after(retry_after);
    }
    if let Some(provider) = provider {
        exhausted = exhausted.with_provider(provider);
    }

    exhausted
}

fn retry_exhausted_or_timeout(attempts: usize, last_error: Option<AiError>) -> AiError {
    match last_error {
        Some(error) => retry_exhausted(attempts.max(1), error),
        None => AiError::new(
            AiErrorKind::Timeout,
            "provider request overall timeout expired before an attempt could complete",
        ),
    }
}

fn classify_status(status: u16) -> AiErrorKind {
    match status {
        400 | 413 | 422 => AiErrorKind::InvalidRequest,
        401 => AiErrorKind::Auth,
        403 => AiErrorKind::Permission,
        404 => AiErrorKind::NotFound,
        408 => AiErrorKind::Timeout,
        429 => AiErrorKind::RateLimited,
        500 | 502 | 503 | 504 => AiErrorKind::Overloaded,
        _ => AiErrorKind::Provider,
    }
}

fn classify_provider_error(status: u16, body: &str) -> AiErrorKind {
    let Some(body) = serde_json::from_str::<Value>(body).ok() else {
        return classify_status(status);
    };

    let error_type = body
        .pointer("/error/type")
        .and_then(Value::as_str)
        .or_else(|| body.pointer("/error/status").and_then(Value::as_str))
        .or_else(|| body.pointer("/error/code").and_then(Value::as_str))
        .unwrap_or_default();
    let normalized = error_type.to_ascii_lowercase();

    if normalized.contains("auth") || normalized == "unauthenticated" {
        AiErrorKind::Auth
    } else if normalized.contains("permission") || normalized == "permission_denied" {
        AiErrorKind::Permission
    } else if normalized.contains("not_found") || normalized == "not_found" {
        AiErrorKind::NotFound
    } else if normalized.contains("rate") || normalized == "resource_exhausted" {
        AiErrorKind::RateLimited
    } else if normalized.contains("overloaded") || normalized == "unavailable" {
        AiErrorKind::Overloaded
    } else if normalized.contains("invalid") || normalized == "invalid_argument" {
        AiErrorKind::InvalidRequest
    } else {
        classify_status(status)
    }
}

fn http_error_message(status: u16, body: &str) -> String {
    if let Some(message) = provider_error_message(status, body) {
        return message;
    }

    if body.trim().is_empty() {
        format!("provider returned HTTP {status}")
    } else {
        format!(
            "provider returned HTTP {status} with a {} byte response body",
            body.len()
        )
    }
}

fn provider_error_message(status: u16, body: &str) -> Option<String> {
    let body = serde_json::from_str::<Value>(body).ok()?;
    let provider_message = body
        .pointer("/error/message")
        .and_then(Value::as_str)
        .or_else(|| body.pointer("/error/status").and_then(Value::as_str))
        .or_else(|| body.pointer("/error/type").and_then(Value::as_str))?;
    Some(format!(
        "provider returned HTTP {status}: {}",
        provider_message.chars().take(160).collect::<String>()
    ))
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use serde_json::json;

    use crate::retry::{Jitter, RetryPolicy};

    use super::*;

    #[test]
    fn preserves_base_path_when_joining_request_path() {
        let transport =
            ReqwestTransport::new("https://api.example.com/v1", &TimeoutPolicy::default())
                .expect("transport");
        let request = WireRequest::post_json("/chat/completions", json!({}));

        let url = transport.url_for(&request).expect("url");

        assert_eq!(url.as_str(), "https://api.example.com/v1/chat/completions");
    }

    #[tokio::test]
    async fn retries_json_request_then_succeeds() {
        let Some(server) = MockServer::start_or_skip(vec![
            MockResponse::json(500, "{}").with_header("retry-after", "0"),
            MockResponse::json(200, r#"{"ok":true}"#),
        ]) else {
            return;
        };
        let transport = ReqwestTransport::new(server.url(), &TimeoutPolicy::default()).unwrap();
        let retry = retry_policy(2);

        let response = transport
            .send_json_with_policy(
                WireRequest::post_json("/chat/completions", json!({})),
                Some(&TimeoutPolicy::default()),
                Some(&retry),
            )
            .await
            .expect("retried response");

        assert_eq!(response.body["ok"], true);
        assert_eq!(server.request_count(), 2);
    }

    #[tokio::test]
    async fn overall_timeout_bounds_json_request() {
        let Some(server) = MockServer::start_or_skip(vec![
            MockResponse::json(200, r#"{"ok":true}"#)
                .with_response_delay(Duration::from_millis(200)),
        ]) else {
            return;
        };
        let transport = ReqwestTransport::new(server.url(), &TimeoutPolicy::default()).unwrap();
        let timeout = TimeoutPolicy {
            connect: Duration::from_secs(1),
            per_attempt: Duration::from_secs(5),
            overall: Duration::from_millis(50),
            read_idle: None,
        };

        let error = transport
            .send_json_with_policy(
                WireRequest::post_json("/chat/completions", json!({})),
                Some(&timeout),
                Some(&RetryPolicy::single_attempt()),
            )
            .await
            .expect_err("timeout error");

        assert_eq!(error.kind, AiErrorKind::Timeout);
    }

    #[tokio::test]
    async fn sse_read_idle_timeout_expires_between_chunks() {
        let Some(server) = MockServer::start_or_skip(vec![MockResponse::sse(vec![(
            Duration::from_millis(200),
            "data: {\"ok\":true}\n\n",
        )])]) else {
            return;
        };
        let transport = ReqwestTransport::new(server.url(), &TimeoutPolicy::default()).unwrap();
        let timeout = TimeoutPolicy {
            connect: Duration::from_secs(1),
            per_attempt: Duration::from_secs(5),
            overall: Duration::from_secs(5),
            read_idle: Some(Duration::from_millis(50)),
        };

        let mut stream = transport
            .send_sse_with_policy(
                WireRequest::post_json("/stream", json!({})).streaming(true),
                Some(&timeout),
                Some(&RetryPolicy::single_attempt()),
                false,
            )
            .await
            .expect("sse stream");
        let error = stream
            .next()
            .await
            .expect("stream item")
            .expect_err("idle timeout");

        assert_eq!(error.kind, AiErrorKind::Timeout);
    }

    #[tokio::test]
    async fn sse_stream_parses_fragmented_events() {
        let Some(server) = MockServer::start_or_skip(vec![MockResponse::sse(vec![
            (Duration::ZERO, "data: {\"ok\""),
            (Duration::ZERO, ":true}\n\n"),
        ])]) else {
            return;
        };
        let transport = ReqwestTransport::new(server.url(), &TimeoutPolicy::default()).unwrap();
        let timeout = TimeoutPolicy {
            read_idle: Some(Duration::from_secs(1)),
            ..TimeoutPolicy::default()
        };

        let mut stream = transport
            .send_sse(WireRequest::post_json("/stream", json!({})), Some(&timeout))
            .await
            .expect("sse stream");
        let event = stream
            .next()
            .await
            .expect("stream item")
            .expect("parsed event");

        assert_eq!(event.data, r#"{"ok":true}"#);
    }

    #[tokio::test]
    async fn classifies_openai_error_body() {
        let Some(server) = MockServer::start_or_skip(vec![MockResponse::json(
            429,
            r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#,
        )]) else {
            return;
        };
        let transport = ReqwestTransport::new(server.url(), &TimeoutPolicy::default()).unwrap();

        let error = transport
            .send_json_with_policy(
                WireRequest::post_json("/chat/completions", json!({})),
                Some(&TimeoutPolicy::default()),
                Some(&RetryPolicy::single_attempt()),
            )
            .await
            .expect_err("rate limit error");

        assert_eq!(error.kind, AiErrorKind::RateLimited);
    }

    #[tokio::test]
    async fn classifies_anthropic_error_body() {
        let Some(server) = MockServer::start_or_skip(vec![MockResponse::json(
            529,
            r#"{"error":{"type":"overloaded_error","message":"busy"}}"#,
        )]) else {
            return;
        };
        let transport = ReqwestTransport::new(server.url(), &TimeoutPolicy::default()).unwrap();

        let error = transport
            .send_json_with_policy(
                WireRequest::post_json("/v1/messages", json!({})),
                Some(&TimeoutPolicy::default()),
                Some(&RetryPolicy::single_attempt()),
            )
            .await
            .expect_err("overloaded error");

        assert_eq!(error.kind, AiErrorKind::Overloaded);
    }

    #[tokio::test]
    async fn classifies_gemini_error_body() {
        let Some(server) = MockServer::start_or_skip(vec![MockResponse::json(
            403,
            r#"{"error":{"status":"PERMISSION_DENIED","message":"denied"}}"#,
        )]) else {
            return;
        };
        let transport = ReqwestTransport::new(server.url(), &TimeoutPolicy::default()).unwrap();

        let error = transport
            .send_json_with_policy(
                WireRequest::post_json("/models/test:generateContent", json!({})),
                Some(&TimeoutPolicy::default()),
                Some(&RetryPolicy::single_attempt()),
            )
            .await
            .expect_err("permission error");

        assert_eq!(error.kind, AiErrorKind::Permission);
    }

    fn retry_policy(max_attempts: usize) -> RetryPolicy {
        RetryPolicy {
            max_attempts,
            initial_delay: Duration::ZERO,
            max_delay: Duration::ZERO,
            multiplier: 1.0,
            jitter: Jitter::None,
            respect_retry_after: true,
        }
    }

    struct MockServer {
        url: String,
        request_count: Arc<AtomicUsize>,
    }

    impl MockServer {
        fn start_or_skip(responses: Vec<MockResponse>) -> Option<Self> {
            let listener = match TcpListener::bind("127.0.0.1:0") {
                Ok(listener) => listener,
                Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
                    eprintln!("skipping mock HTTP test because local sockets are not permitted");
                    return None;
                }
                Err(error) => panic!("bind mock server: {error}"),
            };
            let addr = listener.local_addr().expect("mock server addr");
            let responses = Arc::new(Mutex::new(responses.into_iter().collect::<Vec<_>>()));
            let request_count = Arc::new(AtomicUsize::new(0));
            let thread_request_count = Arc::clone(&request_count);

            thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else {
                        break;
                    };
                    thread_request_count.fetch_add(1, Ordering::SeqCst);
                    read_http_request(&mut stream);

                    let response = {
                        let mut responses = responses.lock().expect("responses lock");
                        if responses.is_empty() {
                            break;
                        }
                        responses.remove(0)
                    };
                    write_http_response(&mut stream, response);
                }
            });

            Some(Self {
                url: format!("http://{addr}"),
                request_count,
            })
        }

        fn url(&self) -> &str {
            &self.url
        }

        fn request_count(&self) -> usize {
            self.request_count.load(Ordering::SeqCst)
        }
    }

    struct MockResponse {
        status: u16,
        headers: Vec<(String, String)>,
        chunks: Vec<(Duration, String)>,
        response_delay: Duration,
    }

    impl MockResponse {
        fn json(status: u16, body: &str) -> Self {
            Self {
                status,
                headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                chunks: vec![(Duration::ZERO, body.to_owned())],
                response_delay: Duration::ZERO,
            }
        }

        fn sse(chunks: Vec<(Duration, &str)>) -> Self {
            Self {
                status: 200,
                headers: vec![("content-type".to_owned(), "text/event-stream".to_owned())],
                chunks: chunks
                    .into_iter()
                    .map(|(delay, chunk)| (delay, chunk.to_owned()))
                    .collect(),
                response_delay: Duration::ZERO,
            }
        }

        fn with_header(mut self, name: &str, value: &str) -> Self {
            self.headers.push((name.to_owned(), value.to_owned()));
            self
        }

        fn with_response_delay(mut self, delay: Duration) -> Self {
            self.response_delay = delay;
            self
        }
    }

    fn read_http_request(stream: &mut std::net::TcpStream) {
        let mut buffer = [0; 1024];
        let mut data = Vec::new();
        while let Ok(read) = stream.read(&mut buffer) {
            if read == 0 {
                break;
            }
            data.extend_from_slice(&buffer[..read]);
            if data.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
    }

    fn write_http_response(stream: &mut std::net::TcpStream, response: MockResponse) {
        if !response.response_delay.is_zero() {
            thread::sleep(response.response_delay);
        }

        let status_text = if response.status == 200 { "OK" } else { "ERR" };
        let body_len = response
            .chunks
            .iter()
            .map(|(_, chunk)| chunk.len())
            .sum::<usize>();
        let mut head = format!(
            "HTTP/1.1 {} {}\r\ncontent-length: {}\r\nconnection: close\r\n",
            response.status, status_text, body_len
        );
        for (name, value) in response.headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes()).expect("write headers");
        stream.flush().expect("flush headers");

        for (delay, chunk) in response.chunks {
            if !delay.is_zero() {
                thread::sleep(delay);
            }
            stream
                .write_all(chunk.as_bytes())
                .expect("write body chunk");
            stream.flush().expect("flush body chunk");
        }
    }
}
