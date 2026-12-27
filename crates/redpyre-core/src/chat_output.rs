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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Start,
    Reasoning,
    Content,
    ToolName,
    ToolArgs,
}

#[derive(Debug, Clone)]
pub struct ChatOutputParser {
    parse_tools: bool,
    allowed_tool: Option<String>,
    parallel_tool_calls: bool,
    truncated_tool: bool,
    pending: String,
    state: State,
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
    current_name: String,
    current_args: String,
    name_emitted: bool,
    json_depth: i32,
    json_in_string: bool,
    json_escape: bool,
    json_started: bool,
    emitted_reasoning: usize,
    emitted_content: usize,
    emitted_args: usize,
    emitted_calls: usize,
    next_index: usize,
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
            allowed_tool,
            parallel_tool_calls,
            truncated_tool: false,
            pending: String::new(),
            state: State::Start,
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            current_name: String::new(),
            current_args: String::new(),
            name_emitted: false,
            json_depth: 0,
            json_in_string: false,
            json_escape: false,
            json_started: false,
            emitted_reasoning: 0,
            emitted_content: 0,
            emitted_args: 0,
            emitted_calls: 0,
            next_index: 0,
        }
    }

    pub fn push(&mut self, piece: &str) -> ChatDelta {
        self.pending.push_str(piece);
        self.drive(false);
        self.take_delta()
    }

    pub fn finish(&mut self, model_finish: &str) -> FinishedChatOutput {
        self.drive(true);
        if matches!(self.state, State::ToolName | State::ToolArgs) {
            self.preserve_truncated_tool();
        }
        let delta = self.take_delta();
        FinishedChatOutput {
            delta,
            parsed: self.parsed(model_finish),
        }
    }

    pub fn parsed(&self, model_finish: &str) -> ParsedChatOutput {
        let finish_reason = if self.truncated_tool || model_finish == "length" {
            model_finish.to_string()
        } else if !self.tool_calls.is_empty() {
            "tool_calls".into()
        } else {
            model_finish.to_string()
        };
        ParsedChatOutput {
            reasoning_content: if self.reasoning.is_empty() {
                None
            } else {
                Some(self.reasoning.clone())
            },
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
            finish_reason,
        }
    }

    fn drive(&mut self, finishing: bool) {
        loop {
            match self.state {
                State::Start => {
                    if !finishing && is_marker_prefix(&self.pending, THINK_START) {
                        return;
                    }
                    if self.pending.starts_with(THINK_START) {
                        self.pending.drain(..THINK_START.len());
                        self.state = State::Reasoning;
                        continue;
                    }
                    self.state = State::Content;
                }
                State::Reasoning => {
                    if let Some(idx) = self.pending.find(THINK_END) {
                        self.reasoning.push_str(&self.pending[..idx]);
                        self.pending.drain(..idx + THINK_END.len());
                        self.state = State::Content;
                        continue;
                    }
                    let hold = if finishing {
                        0
                    } else {
                        marker_hold(&self.pending, THINK_END)
                    };
                    let take = self.pending.len().saturating_sub(hold);
                    if take > 0 {
                        self.reasoning.push_str(&self.pending[..take]);
                        self.pending.drain(..take);
                    }
                    return;
                }
                State::Content => {
                    if self.parse_tools {
                        if let Some(idx) = self.pending.find(TOOL_CALLS) {
                            self.content.push_str(&self.pending[..idx]);
                            self.pending.drain(..idx + TOOL_CALLS.len());
                            self.begin_tool();
                            continue;
                        }
                        let hold = if finishing {
                            0
                        } else {
                            marker_hold(&self.pending, TOOL_CALLS)
                        };
                        let take = self.pending.len().saturating_sub(hold);
                        if take > 0 {
                            self.content.push_str(&self.pending[..take]);
                            self.pending.drain(..take);
                        }
                        return;
                    }
                    self.content.push_str(&self.pending);
                    self.pending.clear();
                    return;
                }
                State::ToolName => {
                    if let Some(idx) = self.pending.find(ARGS) {
                        self.current_name.push_str(&self.pending[..idx]);
                        self.pending.drain(..idx + ARGS.len());
                        self.state = State::ToolArgs;
                        continue;
                    }
                    if let Some(idx) = self.pending.find('{') {
                        self.current_name.push_str(&self.pending[..idx]);
                        self.pending.drain(..idx);
                        self.state = State::ToolArgs;
                        continue;
                    }
                    if self.parse_tools {
                        if let Some(idx) = self.pending.find(TOOL_CALLS) {
                            self.current_name.push_str(&self.pending[..idx]);
                            self.pending.drain(..idx + TOOL_CALLS.len());
                            self.flush_open_tool();
                            self.begin_tool();
                            continue;
                        }
                    }
                    let hold = if finishing {
                        0
                    } else {
                        marker_hold(&self.pending, ARGS).max(if self.parse_tools {
                            marker_hold(&self.pending, TOOL_CALLS)
                        } else {
                            0
                        })
                    };
                    let take = self.pending.len().saturating_sub(hold);
                    if take > 0 {
                        self.current_name.push_str(&self.pending[..take]);
                        self.pending.drain(..take);
                    }
                    return;
                }
                State::ToolArgs => {
                    if self.consume_tool_args(finishing) {
                        continue;
                    }
                    return;
                }
            }
        }
    }

    fn consume_tool_args(&mut self, finishing: bool) -> bool {
        let mut i = 0;
        let bytes = self.pending.as_bytes();
        while i < bytes.len() {
            let ch = self.pending[i..].chars().next().unwrap();
            let width = ch.len_utf8();
            if !self.json_started {
                if ch.is_whitespace() {
                    self.current_args.push(ch);
                    i += width;
                    continue;
                }
                self.json_started = true;
            }
            if self.json_in_string {
                self.current_args.push(ch);
                if self.json_escape {
                    self.json_escape = false;
                } else if ch == '\\' {
                    self.json_escape = true;
                } else if ch == '"' {
                    self.json_in_string = false;
                }
                i += width;
                continue;
            }
            match ch {
                '"' => {
                    self.json_in_string = true;
                    self.current_args.push(ch);
                }
                '{' | '[' => {
                    self.json_depth += 1;
                    self.current_args.push(ch);
                }
                '}' | ']' => {
                    self.json_depth -= 1;
                    self.current_args.push(ch);
                    if self.json_depth <= 0 {
                        i += width;
                        self.pending.drain(..i);
                        self.flush_open_tool();
                        self.state = State::Content;
                        return true;
                    }
                }
                _ => self.current_args.push(ch),
            }
            i += width;
        }
        self.pending.clear();
        if finishing {
            return false;
        }
        false
    }

    fn begin_tool(&mut self) {
        self.current_name.clear();
        self.current_args.clear();
        self.name_emitted = false;
        self.json_depth = 0;
        self.json_in_string = false;
        self.json_escape = false;
        self.json_started = false;
        self.emitted_args = 0;
        self.state = State::ToolName;
    }

    fn flush_open_tool(&mut self) {
        if self.state != State::ToolName && self.state != State::ToolArgs {
            return;
        }
        let name = self.current_name.trim().to_string();
        if name.is_empty() && self.current_args.trim().is_empty() {
            self.state = State::Content;
            return;
        }
        let arguments = if self.current_args.trim().is_empty() {
            "{}".into()
        } else {
            self.current_args.trim().to_string()
        };
        let valid_json = serde_json::from_str::<Value>(&arguments).is_ok();
        let filtered = self
            .allowed_tool
            .as_deref()
            .is_some_and(|allowed| allowed != name)
            || (!self.parallel_tool_calls && !self.tool_calls.is_empty());
        if !valid_json {
            self.append_tool_text(&name, &arguments, true);
            self.current_name.clear();
            self.current_args.clear();
            self.state = State::Content;
            return;
        }
        if filtered {
            self.current_name.clear();
            self.current_args.clear();
            self.state = State::Content;
            return;
        }
        self.tool_calls.push(ParsedToolCall {
            id: format!("call_{}", self.next_index),
            name,
            arguments,
        });
        self.next_index += 1;
        self.current_name.clear();
        self.current_args.clear();
        self.state = State::Content;
    }

    fn preserve_truncated_tool(&mut self) {
        let name = self.current_name.trim().to_string();
        let arguments = self.current_args.clone();
        let saw_args = self.state == State::ToolArgs;
        self.append_tool_text(&name, &arguments, saw_args);
        self.current_name.clear();
        self.current_args.clear();
        self.name_emitted = false;
        self.emitted_args = 0;
        self.truncated_tool = true;
        self.state = State::Content;
    }

    fn append_tool_text(&mut self, name: &str, arguments: &str, saw_args: bool) {
        self.content.push_str(TOOL_CALLS);
        self.content.push_str(name);
        if saw_args {
            self.content.push_str(ARGS);
            self.content.push_str(arguments);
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
        while self.emitted_calls < self.tool_calls.len()
            && !matches!(self.state, State::ToolName | State::ToolArgs)
        {
            let id = self.tool_calls[self.emitted_calls].id.clone();
            let name = self.tool_calls[self.emitted_calls].name.clone();
            let arguments = self.tool_calls[self.emitted_calls].arguments.clone();
            if !self.name_emitted {
                delta.tool_calls.push(ToolCallDelta {
                    index: self.emitted_calls,
                    id: Some(id),
                    name: Some(name),
                    arguments: Some(arguments),
                });
            } else if arguments.len() > self.emitted_args {
                delta.tool_calls.push(ToolCallDelta {
                    index: self.emitted_calls,
                    id: None,
                    name: None,
                    arguments: Some(arguments[self.emitted_args..].to_string()),
                });
            }
            self.emitted_calls += 1;
            self.name_emitted = false;
            self.emitted_args = 0;
        }
        delta
    }
}

/// Parse a complete generation. `parse_tools` enables `[TOOL_CALLS]` extraction.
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

fn is_marker_prefix(text: &str, marker: &str) -> bool {
    !text.is_empty() && marker.starts_with(text)
}

fn marker_hold(text: &str, marker: &str) -> usize {
    let max = marker.len().saturating_sub(1).min(text.len());
    for hold in (1..=max).rev() {
        if text.is_char_boundary(text.len() - hold)
            && marker.starts_with(&text[text.len() - hold..])
        {
            return hold;
        }
    }
    0
}
