use std::marker::PhantomData;
use std::sync::Arc;

use serde_json::{Map, Value};
use tycoder_core::{LlmModel, ToolParameter, ToolParameterKind};

use crate::codec::{DecodeContext, ProviderCodec, StreamDecode};
use crate::error::{AiError, AiErrorKind, AiResult};
use crate::provider::{AiEventStream, AuthMaterial, BoxAiStream, BoxFuture, HeaderMap};
use crate::sse::SseEvent;

/// Stream adapter that decodes raw SSE frames into model stream events.
pub(crate) struct DecodedSseStream<M, C>
where
    M: LlmModel,
    C: ProviderCodec<M>,
{
    raw: BoxAiStream<SseEvent>,
    codec: Arc<C>,
    ctx: DecodeContext,
    done: bool,
    _model: PhantomData<M>,
}

impl<M, C> DecodedSseStream<M, C>
where
    M: LlmModel,
    C: ProviderCodec<M>,
{
    pub(crate) fn new(raw: BoxAiStream<SseEvent>, codec: Arc<C>, ctx: DecodeContext) -> Self {
        Self {
            raw,
            codec,
            ctx,
            done: false,
            _model: PhantomData,
        }
    }
}

impl<M, C> AiEventStream<M::StreamEvent> for DecodedSseStream<M, C>
where
    M: LlmModel,
    C: ProviderCodec<M> + 'static,
{
    fn next<'a>(&'a mut self) -> BoxFuture<'a, Option<AiResult<M::StreamEvent>>> {
        Box::pin(async move {
            if self.done {
                return None;
            }

            loop {
                let event = self.raw.next().await?;
                let event = match event {
                    Ok(event) => event,
                    Err(error) => return Some(Err(error)),
                };

                match self.codec.decode_stream_event(event, &self.ctx) {
                    Ok(StreamDecode::Event(event)) => return Some(Ok(event)),
                    Ok(StreamDecode::Ignore) => {}
                    Ok(StreamDecode::Done) => {
                        self.done = true;
                        return None;
                    }
                    Err(error) => return Some(Err(error)),
                }
            }
        })
    }
}

pub(crate) fn apply_bearer_auth(headers: &mut HeaderMap, auth: &AuthMaterial) {
    match auth {
        AuthMaterial::ApiKey(key) | AuthMaterial::Bearer(key) => {
            headers.insert("authorization".to_owned(), format!("Bearer {key}"));
        }
        AuthMaterial::Header { name, value } => {
            headers.insert(name.clone(), value.clone());
        }
        AuthMaterial::None => {}
    }
}

pub(crate) fn merge_default_headers(headers: &mut HeaderMap, defaults: &HeaderMap) {
    for (name, value) in defaults {
        headers.entry(name.clone()).or_insert(value.clone());
    }
}

pub(crate) fn apply_call_headers(headers: &mut HeaderMap, overrides: &HeaderMap) {
    for (name, value) in overrides {
        headers.insert(name.clone(), value.clone());
    }
}

pub(crate) fn selected_auth<'a>(
    request_auth: &'a AuthMaterial,
    config_auth: &'a AuthMaterial,
) -> &'a AuthMaterial {
    if request_auth.is_empty() {
        config_auth
    } else {
        request_auth
    }
}

pub(crate) fn encode_tool_parameters(parameters: &[ToolParameter]) -> Value {
    let mut properties = Map::new();
    let mut required = Vec::new();

    for parameter in parameters {
        properties.insert(parameter.name.clone(), encode_parameter_schema(parameter));
        if parameter.required {
            required.push(Value::String(parameter.name.clone()));
        }
    }

    let mut schema = Map::new();
    schema.insert("type".to_owned(), Value::String("object".to_owned()));
    schema.insert("properties".to_owned(), Value::Object(properties));
    if !required.is_empty() {
        schema.insert("required".to_owned(), Value::Array(required));
    }

    Value::Object(schema)
}

pub(crate) fn encode_parameter_schema(parameter: &ToolParameter) -> Value {
    let mut schema = Map::new();
    schema.insert(
        "type".to_owned(),
        Value::String(parameter_kind_name(&parameter.kind).to_owned()),
    );

    if let Some(description) = &parameter.description {
        schema.insert("description".to_owned(), Value::String(description.clone()));
    }

    if !parameter.enum_values.is_empty() {
        schema.insert(
            "enum".to_owned(),
            Value::Array(
                parameter
                    .enum_values
                    .iter()
                    .map(|value| Value::String(value.clone()))
                    .collect(),
            ),
        );
    }

    if !parameter.properties.is_empty() {
        let mut properties = Map::new();
        let mut required = Vec::new();
        for (name, property) in &parameter.properties {
            properties.insert(name.clone(), encode_parameter_schema(property));
            if property.required {
                required.push(Value::String(name.clone()));
            }
        }
        schema.insert("properties".to_owned(), Value::Object(properties));
        if !required.is_empty() {
            schema.insert("required".to_owned(), Value::Array(required));
        }
    }

    if let Some(items) = &parameter.items {
        schema.insert("items".to_owned(), encode_parameter_schema(items));
    }

    Value::Object(schema)
}

pub(crate) fn parameter_kind_name(kind: &ToolParameterKind) -> &'static str {
    match kind {
        ToolParameterKind::String => "string",
        ToolParameterKind::Number => "number",
        ToolParameterKind::Integer => "integer",
        ToolParameterKind::Boolean => "boolean",
        ToolParameterKind::Array => "array",
        ToolParameterKind::Object => "object",
    }
}

pub(crate) fn insert_optional_f32(
    body: &mut Map<String, Value>,
    key: &str,
    value: Option<f32>,
) -> AiResult<()> {
    if let Some(value) = value {
        let number = serde_json::Number::from_f64(value as f64).ok_or_else(|| {
            AiError::invalid_request(format!("{key} must be a finite JSON number"))
        })?;
        body.insert(key.to_owned(), Value::Number(number));
    }
    Ok(())
}

pub(crate) fn optional_u32(value: &Value, key: &str, provider: &str) -> AiResult<Option<u32>> {
    value
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    AiError::protocol(format!("{provider} usage field is invalid: {key}"))
                })
        })
        .transpose()
}

pub(crate) fn parse_json_event(data: &str, provider: &str) -> AiResult<Value> {
    serde_json::from_str::<Value>(data).map_err(|error| {
        AiError::new(
            AiErrorKind::Serialization,
            format!("failed to decode {provider} stream event"),
        )
        .with_source(error)
    })
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    pub(crate) struct MockServer {
        url: String,
        request_count: Arc<AtomicUsize>,
    }

    impl MockServer {
        pub(crate) fn start_or_skip(responses: Vec<MockResponse>) -> Option<Self> {
            let listener = match TcpListener::bind("127.0.0.1:0") {
                Ok(listener) => listener,
                Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
                    eprintln!("skipping adapter mock test because local sockets are not permitted");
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

        pub(crate) fn url(&self) -> &str {
            &self.url
        }

        pub(crate) fn request_count(&self) -> usize {
            self.request_count.load(Ordering::SeqCst)
        }
    }

    pub(crate) struct MockResponse {
        status: u16,
        headers: Vec<(String, String)>,
        chunks: Vec<(Duration, String)>,
        response_delay: Duration,
    }

    impl MockResponse {
        pub(crate) fn json(status: u16, body: &str) -> Self {
            Self {
                status,
                headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                chunks: vec![(Duration::ZERO, body.to_owned())],
                response_delay: Duration::ZERO,
            }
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
