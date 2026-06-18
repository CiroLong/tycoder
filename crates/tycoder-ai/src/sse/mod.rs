use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{AiError, AiResult};

/// Parsed Server-Sent Event frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SseEvent {
    /// Optional `event:` field.
    pub event: Option<String>,
    /// Joined `data:` lines separated by `\n`.
    pub data: String,
    /// Optional `id:` field.
    pub id: Option<String>,
    /// Optional retry hint from the `retry:` field.
    pub retry: Option<Duration>,
}

impl SseEvent {
    fn new() -> Self {
        Self {
            event: None,
            data: String::new(),
            id: None,
            retry: None,
        }
    }

    /// Returns true when the event contains no standard fields.
    pub fn is_empty(&self) -> bool {
        self.event.is_none() && self.data.is_empty() && self.id.is_none() && self.retry.is_none()
    }
}

/// EOF behavior when the parser has buffered a partial event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EofMode {
    Strict,
    Permissive,
}

/// Incremental parser for standard Server-Sent Events.
///
/// This parser only handles SSE framing. Provider-specific meanings such as
/// OpenAI `[DONE]` or Anthropic event names belong in a provider codec.
#[derive(Clone, Debug)]
pub struct SseParser {
    buffer: String,
    eof_mode: EofMode,
}

impl SseParser {
    /// Creates a strict parser that rejects partial events at EOF.
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
            eof_mode: EofMode::Strict,
        }
    }

    /// Creates a parser that accepts the final buffered event at EOF.
    pub fn permissive() -> Self {
        Self {
            buffer: String::new(),
            eof_mode: EofMode::Permissive,
        }
    }

    /// Pushes a byte chunk and returns all complete events parsed from it.
    pub fn push(&mut self, chunk: &[u8]) -> AiResult<Vec<SseEvent>> {
        let text = std::str::from_utf8(chunk).map_err(|error| {
            AiError::protocol("SSE chunk is not valid UTF-8").with_source(error)
        })?;
        self.buffer.push_str(text);
        self.drain_complete_events()
    }

    /// Finishes parsing and handles any buffered partial event.
    pub fn finish(self) -> AiResult<Vec<SseEvent>> {
        if self.buffer.trim().is_empty() {
            return Ok(Vec::new());
        }

        match self.eof_mode {
            EofMode::Strict => Err(AiError::protocol("SSE stream ended with a partial event")),
            EofMode::Permissive => Ok(vec![parse_event_block(&self.buffer)?]
                .into_iter()
                .filter(|event| !event.is_empty())
                .collect()),
        }
    }

    fn drain_complete_events(&mut self) -> AiResult<Vec<SseEvent>> {
        let normalized = self.buffer.replace("\r\n", "\n").replace('\r', "\n");
        let mut parts = normalized.split("\n\n").collect::<Vec<_>>();

        if parts.len() == 1 {
            self.buffer = normalized;
            return Ok(Vec::new());
        }

        let tail = parts.pop().unwrap_or_default().to_owned();
        let mut events = Vec::new();
        for part in parts {
            let event = parse_event_block(part)?;
            if !event.is_empty() {
                events.push(event);
            }
        }
        self.buffer = tail;
        Ok(events)
    }
}

impl Default for SseParser {
    fn default() -> Self {
        Self::new()
    }
}

/// Parses a complete SSE byte buffer in permissive EOF mode.
pub fn parse_sse(input: &[u8]) -> AiResult<Vec<SseEvent>> {
    let mut parser = SseParser::permissive();
    let mut events = parser.push(input)?;
    events.extend(parser.finish()?);
    Ok(events)
}

fn parse_event_block(block: &str) -> AiResult<SseEvent> {
    let mut event = SseEvent::new();
    let mut data_lines = Vec::new();

    for line in block.lines() {
        if line.is_empty() || line.starts_with(':') {
            continue;
        }

        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };

        match field {
            "event" => event.event = Some(value.to_owned()),
            "data" => data_lines.push(value.to_owned()),
            "id" => event.id = Some(value.to_owned()),
            "retry" => {
                let millis = value.parse::<u64>().map_err(|error| {
                    AiError::protocol("SSE retry field is not a valid integer").with_source(error)
                })?;
                event.retry = Some(Duration::from_millis(millis));
            }
            _ => {}
        }
    }

    event.data = data_lines.join("\n");
    Ok(event)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiline_data_and_retry() {
        let events = parse_sse(b"id: 1\nevent: delta\ndata: hello\ndata: world\nretry: 25\n\n")
            .expect("valid SSE");

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("delta"));
        assert_eq!(events[0].data, "hello\nworld");
        assert_eq!(events[0].id.as_deref(), Some("1"));
        assert_eq!(events[0].retry, Some(Duration::from_millis(25)));
    }

    #[test]
    fn supports_fragmented_events() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: hel").unwrap().is_empty());
        let events = parser.push(b"lo\n\n").unwrap();

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "hello");
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn strict_finish_rejects_partial_event() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: partial").unwrap().is_empty());

        assert!(parser.finish().is_err());
    }
}
