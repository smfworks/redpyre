//! Parse NemoChonk / Mistral v15 generation text into reasoning, content, and tool calls.

use serde_json::{json, Value};

const THINK_START: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const TOOL_CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedChatOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Default)]
pub struct ToolCallDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ChatDelta {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallDelta>,
}

#[derive(Debug, Clone)]
pub struct FinishedChatOutput {
    pub delta: ChatDelta,
    pub parsed: ParsedChatOutput,
}

/// A candidate is held until the next control or end of generation. This
/// lets serde check the *whole* argument field, including trailing garbage.
#[derive(Debug, Clone, Default)]
struct Candidate {
    raw: String,
    args_at: Option<usize>,
    invalid_utf8: bool,
    quoted: bool,
    escaped: bool,
}

impl Candidate {
    fn text(&mut self, text: &str) {
        self.raw.push_str(text);
        // Only needed by the text-only adapter. Marker spellings inside
        // quoted arguments are data, even across a split escape sequence.
        if self.args_at.is_some() {
            for byte in text.bytes() {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' && self.quoted {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.quoted = !self.quoted;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PieceKind {
    Control,
    Text,
    InvalidUtf8,
}

pub(crate) const MARKERS: [&str; 4] = [THINK_START, THINK_END, TOOL_CALLS, ARGS];

pub(crate) fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

fn partial_arguments(args: &str) -> bool {
    let args = args.trim_start();
    args.is_empty()
        || (args.starts_with('{')
            && serde_json::from_str::<Value>(args).is_err_and(|err| err.is_eof()))
}

pub(crate) fn partial_call_text(content: &str) -> bool {
    // A truncated call may follow a preamble. Apply the same marker and
    // malformed-field rules as the text adapter before checking its state.
    let mut parser = ChatOutputParser::new(true);
    parser.push(content);
    let pending = std::mem::take(&mut parser.pending);
    parser.text(&pending);
    parser.partial_call()
}

pub(crate) fn valid_arguments(args: &str) -> bool {
    serde_json::from_str::<Value>(args).is_ok_and(|v| v.is_object())
}

#[derive(Debug, Clone)]
pub struct ChatOutputParser {
    parse_tools: bool,
    offered: Option<Vec<String>>,
    allowed_tool: Option<String>,
    parallel_tool_calls: bool,
    pending: String,
    reasoning_depth: usize,
    saw_reasoning: bool,
    literal_tail: bool,
    candidate: Option<Candidate>,
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
    id_prefix: u64,
    emitted_reasoning: usize,
    emitted_content: usize,
    emitted_calls: usize,
}

impl ChatOutputParser {
    pub fn new(parse_tools: bool) -> Self {
        Self::with_policy(parse_tools, None, true)
    }

    pub fn with_policy(
        parse_tools: bool,
        allowed_tool: Option<String>,
        parallel_tool_calls: bool,
    ) -> Self {
        Self {
            parse_tools,
            offered: None,
            allowed_tool,
            parallel_tool_calls,
            pending: String::new(),
            reasoning_depth: 0,
            saw_reasoning: false,
            literal_tail: false,
            candidate: None,
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            id_prefix: rand::random(),
            emitted_reasoning: 0,
            emitted_content: 0,
            emitted_calls: 0,
        }
    }

    pub(crate) fn with_offered(mut self, names: Vec<String>) -> Self {
        self.offered = Some(names);
        self
    }

    /// Parse a transcript without token IDs. A complete call can follow
    /// assistant text. A literal example ending in the same bytes is
    /// indistinguishable from a call. The server uses token IDs instead.
    pub fn push(&mut self, piece: &str) -> ChatDelta {
        let mut input = std::mem::take(&mut self.pending);
        input.push_str(piece);
        let mut rest = input.as_str();
        while let Some(i) = rest.find('[') {
            self.text(&rest[..i]);
            rest = &rest[i..];
            if let Some(marker) = MARKERS.into_iter().find(|m| rest.starts_with(m)) {
                // Treat a first reasoning tag embedded in prose as the
                // start of a literal example. Native controls skip this guess.
                if marker == THINK_START
                    && !self.saw_reasoning
                    && !self.literal_tail
                    && self.candidate.is_none()
                    && !self.content.trim().is_empty()
                {
                    self.literal_tail = true;
                }
                if self.candidate.as_ref().is_some_and(|c| c.quoted)
                    || (self.literal_tail && !self.saw_reasoning)
                {
                    self.text(marker);
                } else {
                    self.control(marker);
                }
                rest = &rest[marker.len()..];
            } else if MARKERS.iter().any(|m| m.starts_with(rest)) {
                self.pending.push_str(rest);
                return self.take_delta();
            } else {
                self.text("[");
                rest = &rest[1..];
            }
        }
        self.text(rest);
        self.take_delta()
    }

    /// Generation supplies explicit control-token boundaries. Ordinary
    /// tokens can spell any marker, even a closing tag inside reasoning.
    pub(crate) fn push_native(&mut self, piece: &str, kind: PieceKind) -> ChatDelta {
        match kind {
            PieceKind::Control => self.control(piece),
            PieceKind::Text => self.text(piece),
            PieceKind::InvalidUtf8 => {
                if let Some(call) = &mut self.candidate {
                    call.invalid_utf8 = true;
                }
                self.text(piece);
            }
        }
        self.take_delta()
    }

    fn text(&mut self, piece: &str) {
        if self.reasoning_depth > 0 {
            self.reasoning.push_str(piece);
        } else if let Some(call) = &mut self.candidate {
            call.text(piece);
        } else {
            self.content.push_str(piece);
        }
    }

    fn control(&mut self, marker: &str) {
        match marker {
            THINK_START => {
                self.end_call();
                self.saw_reasoning = true;
                self.reasoning_depth += 1;
            }
            THINK_END if self.reasoning_depth > 0 => self.reasoning_depth -= 1,
            _ if self.reasoning_depth > 0 => self.reasoning.push_str(marker),
            TOOL_CALLS if self.candidate.as_ref().is_some_and(|c| c.quoted) => self.text(marker),
            TOOL_CALLS if self.parse_tools => {
                self.end_call();
                if self.literal_tail {
                    self.text(marker);
                } else {
                    self.candidate = Some(Candidate::default());
                }
            }
            ARGS => {
                if let Some(call) = &mut self.candidate {
                    call.args_at.get_or_insert(call.raw.len());
                }
                self.text(ARGS);
            }
            _ => self.text(marker),
        }
    }

    fn end_call(&mut self) {
        let Some(call) = self.candidate.take() else {
            return;
        };
        if let Some(i) = call.args_at {
            let name = &call.raw[..i];
            let args = &call.raw[i + ARGS.len()..];
            let object = valid_arguments(args);
            // A broken JSON field can contain an example or an embedded
            // marker. Do not resume execution inside that field.
            self.literal_tail |= !object && !args.trim().is_empty();
            if !call.invalid_utf8
                && valid_name(name)
                && object
                && self
                    .offered
                    .as_ref()
                    .is_none_or(|names| names.iter().any(|n| n == name))
            {
                if self.allowed_tool.as_deref().is_none_or(|n| n == name)
                    && (self.parallel_tool_calls || self.tool_calls.is_empty())
                {
                    self.tool_calls.push(ParsedToolCall {
                        id: format!("call_{:016x}_{}", self.id_prefix, self.tool_calls.len()),
                        name: name.to_owned(),
                        arguments: args.trim().to_owned(),
                    });
                }
                return;
            }
        }
        // A marker followed by prose is often an explanation containing
        // further examples. Only a plausible field can precede another call.
        let name = &call.raw[..call.args_at.unwrap_or(call.raw.len())];
        self.literal_tail |= !name.is_empty() && !valid_name(name);
        self.content.push_str(TOOL_CALLS);
        self.content.push_str(&call.raw);
    }

    pub(crate) fn partial_call(&self) -> bool {
        self.candidate
            .as_ref()
            .is_some_and(|call| match call.args_at {
                None => call.raw.is_empty() || valid_name(&call.raw),
                Some(i) => {
                    valid_name(&call.raw[..i]) && partial_arguments(&call.raw[i + ARGS.len()..])
                }
            })
    }

    pub fn finish(&mut self, model_finish: &str) -> FinishedChatOutput {
        let pending = std::mem::take(&mut self.pending);
        self.text(&pending);
        self.end_call();
        FinishedChatOutput {
            delta: self.take_delta(),
            parsed: self.parsed(model_finish),
        }
    }

    pub fn parsed(&self, model_finish: &str) -> ParsedChatOutput {
        ParsedChatOutput {
            reasoning_content: (!self.reasoning.is_empty()).then(|| self.reasoning.clone()),
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
            finish_reason: if model_finish != "length" && !self.tool_calls.is_empty() {
                "tool_calls".into()
            } else {
                model_finish.into()
            },
        }
    }

    fn take_delta(&mut self) -> ChatDelta {
        let mut delta = ChatDelta::default();
        if self.reasoning.len() > self.emitted_reasoning {
            delta.reasoning_content = Some(self.reasoning[self.emitted_reasoning..].to_string());
            self.emitted_reasoning = self.reasoning.len();
        }
        if self.content.len() > self.emitted_content {
            delta.content = Some(self.content[self.emitted_content..].to_string());
            self.emitted_content = self.content.len();
        }
        for (index, call) in self.tool_calls.iter().enumerate().skip(self.emitted_calls) {
            delta.tool_calls.push(ToolCallDelta {
                index,
                id: Some(call.id.clone()),
                name: Some(call.name.clone()),
                arguments: Some(call.arguments.clone()),
            });
        }
        self.emitted_calls = self.tool_calls.len();
        delta
    }
}

/// Parse a complete generation. `parse_tools` enables `[TOOL_CALLS]` extraction.
/// Without token IDs, a well-formed call following a preamble is treated as
/// intentional even if the same text could be a literal example. See
/// [`ChatOutputParser::push`].
pub fn parse_chat_output(text: &str, parse_tools: bool) -> ParsedChatOutput {
    parse_chat_output_with_finish(text, parse_tools, "stop")
}

/// Parse a generation and keep `model_finish` when a tool call is truncated.
pub fn parse_chat_output_with_finish(
    text: &str,
    parse_tools: bool,
    model_finish: &str,
) -> ParsedChatOutput {
    let mut parser = ChatOutputParser::new(parse_tools);
    let _ = parser.push(text);
    parser.finish(model_finish).parsed
}

pub fn tool_calls_json(calls: &[ParsedToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::{ChatOutputParser, PieceKind::*};

    #[test]
    fn native_calls_and_literal_markers_after_prose_at_every_split() {
        let literal = concat!(
            "Example: `[TOOL_CALLS]f[ARGS]{}`\n",
            r#"{"example":"[TOOL_CALLS]f[ARGS]{}"}"#,
            "\nLet me check.[TOOL_CALLS]f[ARGS]{}"
        );
        let args = r#"{"key":"é"}"#;
        for (preamble, native) in [("Let me check.", true), (literal, false), (literal, true)] {
            let mut pieces = vec![(preamble, Text)];
            if native {
                pieces.extend([
                    ("[TOOL_CALLS]", Control),
                    ("f", Text),
                    ("[ARGS]", Control),
                    (args, Text),
                ]);
            }
            let parser = ChatOutputParser::new(true).with_offered(vec!["f".into()]);
            let mut whole = parser.clone();
            for &(piece, kind) in &pieces {
                whole.push_native(piece, kind);
            }
            let expected = whole.finish("stop").parsed;
            assert_eq!(expected.content, preamble);
            assert_eq!(expected.reasoning_content, None);
            assert_eq!(expected.tool_calls.len(), usize::from(native));
            assert_eq!(
                expected.finish_reason,
                if native { "tool_calls" } else { "stop" }
            );

            // Control IDs are atomic. Split every ordinary piece at every
            // character boundary, including before and after the piece.
            for (i, &(text, kind)) in pieces.iter().enumerate() {
                if !matches!(kind, Text) {
                    continue;
                }
                for split in (0..=text.len()).filter(|&n| text.is_char_boundary(n)) {
                    let mut stream = parser.clone();
                    let mut deltas = Vec::new();
                    for (j, &(piece, kind)) in pieces.iter().enumerate() {
                        if i == j {
                            deltas.push(stream.push_native(&piece[..split], kind));
                            deltas.push(stream.push_native(&piece[split..], kind));
                        } else {
                            deltas.push(stream.push_native(piece, kind));
                        }
                    }
                    let done = stream.finish("stop");
                    assert_eq!(done.parsed, expected);
                    deltas.push(done.delta);
                    let mut content = String::new();
                    let mut calls = Vec::new();
                    for delta in deltas {
                        assert!(delta.reasoning_content.is_none());
                        content.push_str(delta.content.as_deref().unwrap_or_default());
                        calls.extend(delta.tool_calls);
                    }
                    assert_eq!(content, preamble);
                    assert_eq!(calls.len(), usize::from(native));
                    if native {
                        assert_eq!(calls[0].index, 0);
                        assert_eq!(calls[0].id.as_ref(), Some(&expected.tool_calls[0].id));
                        assert_eq!(calls[0].name.as_deref(), Some("f"));
                        assert_eq!(calls[0].arguments.as_deref(), Some(args));
                    }
                }
            }
        }
    }

    #[test]
    fn native_reasoning_is_isolated_even_after_prose_or_an_interrupted_call() {
        let mut parser = ChatOutputParser::new(true);
        for (text, kind) in [
            ("[TOOL_CALLS]", Control),
            ("f", Text),
            ("[ARGS]", Control),
            ("{\"key\":\"", Text),
            ("[THINK]", Control),
            ("[/THINK]", Text),
            ("[TOOL_CALLS]", Control),
            ("g", Text),
            ("[ARGS]", Control),
            ("{}", Text),
            ("[/THINK]", Control),
            ("answer", Text),
            ("[THINK]", Control),
            ("more", Text),
            ("[/THINK]", Control),
        ] {
            assert!(parser.push_native(text, kind).tool_calls.is_empty());
        }
        let done = parser.finish("stop").parsed;
        assert!(done.tool_calls.is_empty());
        assert_eq!(done.content, "[TOOL_CALLS]f[ARGS]{\"key\":\"answer");
        assert_eq!(
            done.reasoning_content.as_deref(),
            Some("[/THINK][TOOL_CALLS]g[ARGS]{}more")
        );
    }

    #[test]
    fn ordinary_args_marker_and_invalid_bytes_cannot_authorize_calls() {
        for (marker, data) in [(Text, Text), (Control, InvalidUtf8)] {
            let mut parser = ChatOutputParser::new(true);
            parser.push_native("[TOOL_CALLS]", Control);
            parser.push_native("f", Text);
            parser.push_native("[ARGS]", marker);
            parser.push_native("{\"x\":\"�\"}", data);
            let done = parser.finish("stop").parsed;
            assert!(done.tool_calls.is_empty());
            assert_eq!(done.content, "[TOOL_CALLS]f[ARGS]{\"x\":\"�\"}");
        }
    }
}
