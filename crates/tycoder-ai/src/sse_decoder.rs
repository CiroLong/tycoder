//! SSE 行缓冲器与 UTF-8 流式解码器。
//!
//! 这两个组件是所有 HTTP 流式 LLM provider 的基础设施：
//! - [`SseLineReader`]：跨 TCP chunk 拼接完整的 SSE 行。
//! - [`Utf8StreamDecoder`]：跨 chunk 处理多字节 UTF-8 边界和坏字节。

// ─── SseLineReader ───────────────────────────────────────────────────────

/// SSE 行缓冲器。
///
/// TCP 是字节流协议，一个完整的 SSE 行可能被分成多个 chunk。
/// 本结构在内部拼接不完整的行，每遇到换行符时产出一条完整行。
pub struct SseLineReader {
    buffer: String,
}

impl SseLineReader {
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
        }
    }

    /// 追加一个文本 chunk，返回本次产出的完整行列表。
    pub fn push_chunk(&mut self, text: &str) -> Vec<String> {
        self.buffer.push_str(text);
        let mut lines = Vec::new();

        // 找到最后一个换行符的位置
        if let Some(last_newline) = self.buffer.rfind('\n') {
            // 一次性切割出所有完整的行
            for line in self.buffer[..last_newline].split('\n') {
                lines.push(line.trim_end_matches('\r').to_string());
            }
            // 使用 drain 原地移除已处理的部分，避免分配新 String
            self.buffer.drain(..=last_newline);
        }
        lines
    }

    /// 流结束后刷新缓冲区，返回残留的最后一行（如果有）。
    pub fn flush(&mut self) -> Option<String> {
        let remaining = std::mem::take(&mut self.buffer);
        // 只清理可能残留的回车符，绝对不能清理空格
        let trimmed = remaining.trim_end_matches('\r').to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }
}

impl Default for SseLineReader {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Utf8StreamDecoder ──────────────────────────────────────────────────

/// 流式 UTF-8 解码器，处理分块字节流中的多字节字符边界和坏字节。
///
/// - `push()` 追加新字节块并返回已确认完整的 UTF-8 文本
/// - `finish()` 在流结束时刷新尾部缓冲，对坏字节做容错恢复（替换为 U+FFFD）
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// 追加一个新的字节块，并返回当前已经确认完整的 UTF-8 文本。
    pub fn push(&mut self, chunk: &[u8]) -> Option<String> {
        if chunk.is_empty() {
            return None;
        }
        self.pending.extend_from_slice(chunk);
        self.decode_available()
    }

    /// 在流结束时刷新尾部缓冲。
    ///
    /// 如果尾部是损坏/不完整 UTF-8，替换为 U+FFFD 并继续。
    pub fn finish(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }

        let mut decoded = String::new();

        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => {
                    decoded.push_str(text);
                    self.pending.clear();
                    break;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_prefix = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid_up_to should always point to a valid utf-8 prefix");
                        decoded.push_str(valid_prefix);
                    }

                    if let Some(invalid_len) = error.error_len() {
                        tracing::warn!(
                            "stream decoder recovered invalid utf-8 sequence at stream end: \
                             valid_up_to={}, invalid_len={}, bytes={}",
                            valid_up_to,
                            invalid_len,
                            debug_utf8_bytes(&self.pending, valid_up_to, Some(invalid_len))
                        );
                        decoded.push(char::REPLACEMENT_CHARACTER);
                        self.pending.drain(..valid_up_to + invalid_len);
                        if self.pending.is_empty() {
                            break;
                        }
                    } else {
                        tracing::warn!(
                            "stream decoder recovered incomplete utf-8 tail at stream end: \
                             valid_up_to={}, bytes={}",
                            valid_up_to,
                            debug_utf8_bytes(&self.pending, valid_up_to, None)
                        );
                        decoded.push(char::REPLACEMENT_CHARACTER);
                        self.pending.clear();
                        break;
                    }
                }
            }
        }

        (!decoded.is_empty()).then_some(decoded)
    }

    fn decode_available(&mut self) -> Option<String> {
        let mut decoded = String::new();

        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => {
                    decoded.push_str(text);
                    self.pending.clear();
                    return (!decoded.is_empty()).then_some(decoded);
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_prefix = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid_up_to should always point to a valid utf-8 prefix");
                        decoded.push_str(valid_prefix);
                    }

                    let Some(invalid_len) = error.error_len() else {
                        if decoded.is_empty() {
                            return None;
                        }

                        self.pending.drain(..valid_up_to);
                        return Some(decoded);
                    };

                    tracing::warn!(
                        "stream decoder recovered invalid utf-8 sequence: valid_up_to={}, \
                         invalid_len={}, bytes={}",
                        valid_up_to,
                        invalid_len,
                        debug_utf8_bytes(&self.pending, valid_up_to, Some(invalid_len))
                    );

                    decoded.push(char::REPLACEMENT_CHARACTER);
                    self.pending.drain(..valid_up_to + invalid_len);
                    if self.pending.is_empty() {
                        return Some(decoded);
                    }
                }
            }
        }
    }
}

impl Default for Utf8StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────

/// 格式化 UTF-8 字节片段用于日志输出。
fn debug_utf8_bytes(bytes: &[u8], valid_up_to: usize, invalid_len: Option<usize>) -> String {
    let start = valid_up_to.saturating_sub(8);
    let end = invalid_len
        .map(|len| (valid_up_to + len + 8).min(bytes.len()))
        .unwrap_or(bytes.len().min(valid_up_to + 8));

    bytes[start..end]
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if start + i == valid_up_to {
                format!("[{b:02x}")
            } else if invalid_len.is_some_and(|len| start + i == valid_up_to + len - 1) {
                format!("{b:02x}]")
            } else {
                format!("{b:02x}")
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// 清理 JSON 片段，去除控制字符但保留所有可打印字符（包括 Unicode）。
pub(crate) fn clean_json_fragment(fragment: &str) -> String {
    fragment
        .chars()
        .filter(|&c| !c.is_control() || c.is_whitespace())
        .collect()
}

// ─── SseEvent & SseStreamParser ──────────────────────────────────────────

/// 一条完整的 SSE 事件。
///
/// SSE 协议用一个空行分隔消息。每条消息由一个可选的 `event:` 行
/// 和至少一个 `data:` 行组成。
#[derive(Debug, Clone)]
pub struct SseEvent {
    /// 事件类型（`event:` 行），没有则为空串。
    pub event_type: String,
    /// 数据载荷（`data:` 行拼接，多行用 `\n` 连接）。
    pub data: String,
}

impl SseEvent {
    /// 从一条 SSE 消息的各行构造事件。
    fn from_lines(lines: &[String]) -> Option<Self> {
        let mut event_type = String::new();
        let mut data_parts: Vec<&str> = Vec::new();

        for line in lines {
            if let Some(et) = line.strip_prefix("event:") {
                event_type = et.trim().to_string();
            } else if let Some(d) = line.strip_prefix("data:") {
                data_parts.push(d.trim());
            }
            // 忽略不以 "event:" 或 "data:" 开头的行（注释、id、retry 等）
        }

        if data_parts.is_empty() {
            return None;
        }

        Some(SseEvent {
            event_type,
            data: data_parts.join("\n"),
        })
    }
}

/// SSE 字节流解析器（Layer 1）。
///
/// 包装 [`Utf8StreamDecoder`] 和 [`SseLineReader`]，按 SSE 协议边界
/// （空行）切割完整事件，输出 [`SseEvent`]。
pub struct SseStreamParser {
    utf8: Utf8StreamDecoder,
    line_reader: SseLineReader,
    pending_lines: Vec<String>,
}

impl SseStreamParser {
    pub fn new() -> Self {
        Self {
            utf8: Utf8StreamDecoder::new(),
            line_reader: SseLineReader::new(),
            pending_lines: Vec::new(),
        }
    }

    /// 追加原始字节块，返回本次产出的完整 [`SseEvent`] 列表。
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        let mut events = Vec::new();
        let Some(text) = self.utf8.push(chunk) else {
            return events;
        };
        for line in self.line_reader.push_chunk(&text) {
            if line.is_empty() {
                if let Some(event) = SseEvent::from_lines(&self.pending_lines) {
                    events.push(event);
                }
                self.pending_lines.clear();
            } else {
                self.pending_lines.push(line);
            }
        }
        events
    }

    /// 流结束时刷新尾部缓冲，返回可能残留的最后一个事件。
    pub fn finish(&mut self) -> Option<SseEvent> {
        if let Some(tail) = self.utf8.finish() {
            for line in self.line_reader.push_chunk(&tail) {
                self.pending_lines.push(line);
            }
        }
        if let Some(line) = self.line_reader.flush() {
            self.pending_lines.push(line);
        }
        let event = SseEvent::from_lines(&self.pending_lines);
        self.pending_lines.clear();
        event
    }
}

impl Default for SseStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------Tests------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_line_reader_splits_on_newline() {
        let mut reader = SseLineReader::new();
        let lines = reader.push_chunk("data: hello\ndata: world\n");
        assert_eq!(lines, vec!["data: hello", "data: world"]);
    }

    #[test]
    fn sse_line_reader_buffers_partial_line() {
        let mut reader = SseLineReader::new();
        let lines = reader.push_chunk("data: hel");
        assert!(lines.is_empty());
        let lines = reader.push_chunk("lo\n");
        assert_eq!(lines, vec!["data: hello"]);
    }

    #[test]
    fn sse_line_reader_flush_returns_remaining() {
        let mut reader = SseLineReader::new();
        reader.push_chunk("data: last");
        assert_eq!(reader.flush(), Some("data: last".to_string()));
    }

    #[test]
    fn sse_line_reader_flush_returns_none_when_empty() {
        let mut reader = SseLineReader::new();
        reader.push_chunk("data: done\n");
        assert_eq!(reader.flush(), None);
    }

    #[test]
    fn sse_line_reader_handles_crlf() {
        let mut reader = SseLineReader::new();
        let lines = reader.push_chunk("data: hello\r\ndata: world\r\n");
        assert_eq!(lines, vec!["data: hello", "data: world"]);
    }

    #[test]
    fn utf8_decoder_handles_multibyte_boundary() {
        let mut decoder = Utf8StreamDecoder::new();
        // "你好" = e4 bd a0 e5 a5 bd
        let first = decoder.push(&[0xe4, 0xbd]);
        assert!(first.is_none());
        let second = decoder.push(&[0xa0, 0xe5, 0xa5, 0xbd]);
        assert_eq!(second.as_deref(), Some("你好"));
    }

    #[test]
    fn utf8_decoder_finish_replaces_incomplete_tail() {
        let mut decoder = Utf8StreamDecoder::new();
        decoder.push(&[0xe4, 0xbd]);
        let result = decoder.finish();
        assert!(result.is_some());
        assert!(result.unwrap().contains('\u{FFFD}'));
    }

    #[test]
    fn sse_line_reader_handles_consecutive_newlines() {
        // SSE 协议中，连续的两个换行符 \n\n 代表一个 Event 的结束，
        // 我们必须能够正确解析出中间的空字符串。
        let mut reader = SseLineReader::new();
        let lines = reader.push_chunk("data: first\n\ndata: second\n");
        assert_eq!(lines, vec!["data: first", "", "data: second"]);
    }

    #[test]
    fn sse_line_reader_flush_preserves_trailing_spaces() {
        // 验证 flush 不会误删有效载荷尾部的空格（针对我们之前讨论的 trim 问题）
        let mut reader = SseLineReader::new();
        reader.push_chunk("data: spaces  ");
        assert_eq!(reader.flush(), Some("data: spaces  ".to_string()));
    }

    #[test]
    fn sse_line_reader_flush_removes_trailing_cr() {
        // 验证 flush 时能够正确处理残留的 \r，而不破坏空格
        let mut reader = SseLineReader::new();
        reader.push_chunk("data: carriage\r");
        assert_eq!(reader.flush(), Some("data: carriage".to_string()));
    }

    #[test]
    fn sse_line_reader_handles_massive_chunk_efficiently() {
        // 隐式验证 O(N) 优化：当一个 chunk 包含大量行时能正确处理
        let mut reader = SseLineReader::new();
        let chunk = "data: x\n".repeat(100);
        let lines = reader.push_chunk(&chunk);
        assert_eq!(lines.len(), 100);
        assert_eq!(lines[0], "data: x");
        assert_eq!(lines[99], "data: x");
    }

    #[test]
    fn utf8_decoder_replaces_invalid_bytes_mid_stream() {
        // 测试在流中间遇到无效 UTF-8 字节时，能否立刻恢复并继续解码
        let mut decoder = Utf8StreamDecoder::new();
        // b"hello" + 0xFF (无效字节) + b"world"
        let result = decoder.push(b"hello\xFFworld");
        assert_eq!(result.as_deref(), Some("hello\u{FFFD}world"));
    }

    #[test]
    fn utf8_decoder_ignores_empty_chunks() {
        // 验证空的推入不会引发异常，且保持状态为空
        let mut decoder = Utf8StreamDecoder::new();
        assert_eq!(decoder.push(b""), None);
        assert_eq!(decoder.finish(), None);
    }

    #[test]
    fn utf8_decoder_handles_multiple_small_pushes() {
        // 模拟极其细碎的网络包（一次哪怕只推入 1 个字节）
        let mut decoder = Utf8StreamDecoder::new();
        let mut result = String::new();

        for &byte in b"hello world" {
            if let Some(s) = decoder.push(&[byte]) {
                result.push_str(&s);
            }
        }
        assert_eq!(result, "hello world");
    }

    #[test]
    fn utf8_decoder_recovers_after_bad_tail() {
        // 验证 finish 后如果有坏字节被替换，解码器状态能正确清空
        let mut decoder = Utf8StreamDecoder::new();
        decoder.push(&[0xe4, 0xbd]); // 损坏的“你”
        assert_eq!(decoder.finish().unwrap(), "\u{FFFD}");

        // 应该重置状态，继续接受新数据
        let next = decoder.push(b"ok");
        assert_eq!(next.as_deref(), Some("ok"));
    }
}
