//! NemoChonk / Mistral v15 chat rendering for OpenAI-style messages.

use std::collections::HashSet;

use serde_json::{json, Value};

use crate::chat_output::{valid_arguments, valid_name};
use crate::error_map::error_map;
use crate::nemochonk::apply_chat_template;
use crate::tokenizer::Tokenizer;

pub use crate::chat_output::{
    parse_chat_output, parse_chat_output_with_finish, tool_calls_json, ChatDelta, ChatOutputParser,
    FinishedChatOutput, ParsedChatOutput, ParsedToolCall, ToolCallDelta,
};

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    /// Original OpenAI content value so structured `thinking` parts keep control IDs.
    pub content_value: Option<Value>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Debug, Clone)]
pub struct ChatTemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub tools: Vec<Value>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
}

impl Default for ChatTemplateKwargs {
    fn default() -> Self {
        Self {
            enable_thinking: None,
            reasoning_effort: None,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
        }
    }
}

/// Flatten OpenAI `content` that is either a string or an array of text parts.
pub fn flatten_content(content: &Value) -> redpyre_hal::Result<String> {
    flatten_parts(content, "")
}

fn flatten_parts(content: &Value, separator: &str) -> redpyre_hal::Result<String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                match ty {
                    "text" => {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            if !t.is_empty() {
                                if !out.is_empty() {
                                    out.push_str(separator);
                                }
                                out.push_str(t);
                            }
                        }
                    }
                    "thinking" => {
                        if let Some(t) = part.get("thinking").and_then(|v| v.as_str()) {
                            out.push_str("[THINK]");
                            out.push_str(t);
                            let closed =
                                part.get("closed").and_then(|v| v.as_bool()).unwrap_or(true);
                            if closed {
                                out.push_str("[/THINK]");
                            }
                        }
                    }
                    other => {
                        return Err(error_map(format!(
                            "unsupported content part type '{other}'"
                        )));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(error_map("message content must be a string or array")),
    }
}

pub fn parse_tool_choice(value: Option<&Value>) -> redpyre_hal::Result<ToolChoice> {
    match value {
        None | Some(Value::Null) => Ok(ToolChoice::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(error_map(format!("unsupported tool_choice '{other}'"))),
        },
        Some(choice @ Value::Object(_)) => {
            let name = tool_name(choice).ok_or_else(|| {
                error_map("tool_choice must select a function with a valid function.name")
            })?;
            Ok(ToolChoice::Named(name.to_owned()))
        }
        Some(_) => Err(error_map("tool_choice must be a string or object")),
    }
}

pub fn parse_tools(value: Option<&Value>) -> redpyre_hal::Result<Vec<Value>> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            validate_tools(items)?;
            Ok(items.clone())
        }
        Some(_) => Err(error_map("tools must be an array")),
    }
}

fn parse_tool_calls(value: Option<&Value>) -> redpyre_hal::Result<Vec<ToolCall>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let arr = value
        .as_array()
        .ok_or_else(|| error_map("tool_calls must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for call in arr {
        if call.get("type").is_some_and(|ty| ty != "function") {
            return Err(error_map("unsupported tool call type"));
        }
        let function = call.get("function").unwrap_or(call);
        let name = function
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|name| valid_name(name))
            .ok_or_else(|| error_map("tool call needs a valid function.name"))?
            .to_string();
        let arguments = match function.get("arguments") {
            Some(Value::String(s)) if s.is_empty() => "{}".into(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => tojson(other),
            None => "{}".into(),
        };
        if !valid_arguments(&arguments) {
            return Err(error_map("tool call arguments must be a JSON object"));
        }
        let id = call
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|id| !id.trim().is_empty())
            .ok_or_else(|| error_map("tool call needs a nonempty id"))?
            .to_owned();
        out.push(ToolCall {
            id,
            name,
            arguments,
        });
    }
    Ok(out)
}

pub fn parse_messages(messages: &Value) -> redpyre_hal::Result<Vec<ChatMessage>> {
    let arr = messages
        .as_array()
        .ok_or_else(|| error_map("messages must be an array"))?;
    if arr.is_empty() {
        return Err(error_map("messages must not be empty"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for m in arr {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| error_map("message is missing role"))?
            .to_string();
        if !matches!(role.as_str(), "system" | "user" | "assistant" | "tool") {
            return Err(error_map(format!("unsupported message role '{role}'")));
        }
        let content = flatten_content(m.get("content").unwrap_or(&Value::Null))?;
        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned);
        out.push(ChatMessage {
            role,
            content,
            reasoning_content,
            content_value: m.get("content").cloned(),
            tool_calls: parse_tool_calls(m.get("tool_calls"))?,
            tool_call_id: m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned),
            name: m
                .get("name")
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned),
        });
    }
    validate_history(&out)?;
    Ok(out)
}

fn validate_history(messages: &[ChatMessage]) -> redpyre_hal::Result<()> {
    let mut pending = HashSet::new();
    let mut previous = "";
    for msg in messages {
        if msg.role == "tool" {
            let id = msg
                .tool_call_id
                .as_deref()
                .ok_or_else(|| error_map("tool result needs tool_call_id"))?;
            if !pending.remove(id) {
                return Err(error_map("unknown or duplicate tool_call_id"));
            }
        } else if !(previous == "assistant" && msg.role == "assistant") && !pending.is_empty() {
            return Err(error_map("missing tool result for previous assistant call"));
        }
        for call in &msg.tool_calls {
            if msg.role != "assistant" || !pending.insert(call.id.as_str()) {
                return Err(error_map("tool calls need unique ids on an assistant turn"));
            }
        }
        previous = &msg.role;
    }
    if previous == "tool" && !pending.is_empty() {
        return Err(error_map("missing tool result for parallel call"));
    }
    Ok(())
}

/// Map OpenAI / Hermes effort labels onto NemoChonk's low / high / max.
pub fn map_reasoning_effort(value: &str) -> redpyre_hal::Result<&'static str> {
    match value.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "low" => Ok("low"),
        "max" | "xhigh" | "ultra" => Ok("max"),
        "medium" | "high" => Ok("high"),
        other => Err(error_map(format!(
            "reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max, ultra (got '{other}')"
        ))),
    }
}

/// Resolve the effort written into `[MODEL_SETTINGS]`.
///
/// `chat_template_kwargs.reasoning_effort` wins over the top-level field.
/// `enable_thinking: false` maps to low because the model has no thinking-off mode.
pub fn resolve_reasoning_effort(
    top_level: Option<&str>,
    kwargs: &ChatTemplateKwargs,
) -> redpyre_hal::Result<String> {
    let nested = kwargs
        .reasoning_effort
        .as_deref()
        .map(map_reasoning_effort)
        .transpose()?;
    let top = top_level.map(map_reasoning_effort).transpose()?;
    Ok(if kwargs.enable_thinking == Some(false) {
        "low"
    } else {
        nested.or(top).unwrap_or("high")
    }
    .into())
}

fn effort_from_kwargs(kwargs: &ChatTemplateKwargs) -> redpyre_hal::Result<String> {
    resolve_reasoning_effort(None, kwargs)
}

/// Hugging Face / llama.cpp `tojson`: insertion order, `, ` / `: `, UTF-8, no HTML escaping.
pub fn tojson(value: &Value) -> String {
    let mut out = String::new();
    write_tojson(value, &mut out);
    out
}

fn write_tojson(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\u{08}' => out.push_str("\\b"),
                    '\u{0c}' => out.push_str("\\f"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => {
                        out.push_str(&format!("\\u{:04x}", c as u32));
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_tojson(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_tojson(&Value::String(k.clone()), out);
                out.push_str(": ");
                write_tojson(v, out);
            }
            out.push('}');
        }
    }
}

pub fn validate_tool_request(kwargs: &ChatTemplateKwargs) -> redpyre_hal::Result<()> {
    validate_tools(&kwargs.tools)?;
    match &kwargs.tool_choice {
        ToolChoice::Required if kwargs.tools.is_empty() => {
            Err(error_map("tool_choice required needs at least one tool"))
        }
        ToolChoice::Named(name) => {
            if kwargs
                .tools
                .iter()
                .any(|tool| tool_name(tool) == Some(name.as_str()))
            {
                Ok(())
            } else {
                Err(error_map(format!(
                    "tool_choice names '{name}' which is not in tools"
                )))
            }
        }
        ToolChoice::Auto | ToolChoice::None | ToolChoice::Required => Ok(()),
    }
}

fn selected_tools(kwargs: &ChatTemplateKwargs) -> &[Value] {
    match &kwargs.tool_choice {
        ToolChoice::None => &[],
        ToolChoice::Named(name) => kwargs
            .tools
            .iter()
            .find(|tool| tool_name(tool) == Some(name.as_str()))
            .map(std::slice::from_ref)
            .unwrap_or_default(),
        ToolChoice::Auto | ToolChoice::Required => &kwargs.tools,
    }
}

fn tool_name(tool: &Value) -> Option<&str> {
    if tool.get("type")? != "function" {
        return None;
    }
    tool.get("function")?
        .get("name")?
        .as_str()
        .filter(|name| valid_name(name))
}

fn validate_tools(tools: &[Value]) -> redpyre_hal::Result<()> {
    let mut names = HashSet::new();
    for tool in tools {
        let name = tool_name(tool).ok_or_else(|| {
            error_map("tools must specify type function and a valid function.name")
        })?;
        if !names.insert(name) {
            return Err(error_map("duplicate tool name"));
        }
        let function = &tool["function"];
        let description = &function["description"];
        let parameters = &function["parameters"];
        if (!description.is_null() && !description.is_string())
            || (!parameters.is_null() && !parameters.is_object())
            || parameters.get("type").is_some_and(|ty| ty != "object")
        {
            return Err(error_map(
                "function description must be a string and parameters an object schema",
            ));
        }
    }
    Ok(())
}

fn normalize_tool(tool: &Value) -> Value {
    let function = &tool["function"];
    json!({
        "type": "function",
        "function": {
            "name": function["name"],
            "description": function["description"].as_str().unwrap_or_default(),
            "parameters": function["parameters"].as_object().cloned().unwrap_or_default(),
        }
    })
}

fn render_available_tools(kwargs: &ChatTemplateKwargs) -> Option<String> {
    let tools = selected_tools(kwargs);
    if tools.is_empty() {
        return None;
    }
    let rendered: Vec<Value> = tools.iter().map(normalize_tool).collect();
    Some(format!(
        "[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]",
        tojson(&Value::Array(rendered))
    ))
}

fn render_tool_arguments(arguments: &str) -> String {
    if arguments.is_empty() {
        "{}".into()
    } else {
        arguments.to_string()
    }
}

fn emit_tool_calls_text(calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for call in calls {
        out.push_str("[TOOL_CALLS]");
        out.push_str(&call.name);
        out.push_str("[ARGS]");
        out.push_str(&render_tool_arguments(&call.arguments));
    }
    out
}

fn ordered_tool_results<'a>(
    results: &'a [ChatMessage],
    calls: &[ToolCall],
) -> Vec<&'a ChatMessage> {
    // History validation guarantees a one-to-one match for a result run.
    calls
        .iter()
        .filter_map(|call| {
            results
                .iter()
                .find(|result| result.tool_call_id.as_deref() == Some(call.id.as_str()))
        })
        .collect()
}

fn emit_tool_results_text(results: &[ChatMessage], calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for result in ordered_tool_results(results, calls) {
        out.push_str("[TOOL_RESULTS]");
        out.push_str(&result.content);
        out.push_str("[/TOOL_RESULTS]");
    }
    out
}

fn take_tool_run(messages: &[ChatMessage], start: usize) -> usize {
    let mut j = start;
    while j < messages.len() && messages[j].role == "tool" {
        j += 1;
    }
    j
}

fn take_assistant_run(messages: &[ChatMessage], start: usize) -> usize {
    let mut j = start;
    while j < messages.len() && messages[j].role == "assistant" {
        j += 1;
    }
    j
}

fn assistant_ends_with_text(msg: &ChatMessage) -> bool {
    if let Some(Value::Array(parts)) = &msg.content_value {
        let mut text = false;
        for part in parts {
            let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("text");
            match ty {
                "text" => {
                    if part
                        .get("text")
                        .and_then(|v| v.as_str())
                        .is_some_and(|t| !t.is_empty())
                    {
                        text = true;
                    }
                }
                "thinking" => text = false,
                _ => {}
            }
        }
        return text;
    }
    !msg.content.is_empty()
}

/// Render a multi-turn NemoChonk prompt. BOS is left to the tokenizer.
pub fn render_nemochonk_chat(
    messages: &[ChatMessage],
    kwargs: &ChatTemplateKwargs,
    eos_token: &str,
) -> redpyre_hal::Result<String> {
    validate_tool_request(kwargs)?;
    validate_history(messages)?;
    if messages.len() == 1
        && messages[0].role == "user"
        && kwargs.reasoning_effort.is_none()
        && kwargs.enable_thinking != Some(false)
        && selected_tools(kwargs).is_empty()
    {
        return Ok(apply_chat_template(&messages[0].content, "high"));
    }
    let effort = effort_from_kwargs(kwargs)?;
    let tools_block = render_available_tools(kwargs);
    let mut out = String::new();
    let mut first_user = true;
    let mut last_calls: Vec<ToolCall> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        match msg.role.as_str() {
            "system" => {
                out.push_str("[SYSTEM_PROMPT]");
                out.push_str(&msg.content);
                out.push_str("[/SYSTEM_PROMPT]");
                i += 1;
            }
            "user" => {
                if first_user {
                    first_user = false;
                    if let Some(tools) = &tools_block {
                        out.push_str(tools);
                    }
                    out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"");
                    out.push_str(&effort);
                    out.push_str("\"}[/MODEL_SETTINGS]");
                }
                out.push_str("[INST]");
                out.push_str(&msg.content);
                let mut j = i + 1;
                while j < messages.len() && messages[j].role == "user" {
                    if !messages[j].content.is_empty() {
                        if !msg.content.is_empty() || j > i + 1 {
                            out.push_str("\n\n");
                        }
                        out.push_str(&messages[j].content);
                    }
                    j += 1;
                }
                out.push_str("[/INST]");
                i = j;
            }
            "assistant" => {
                let end_run = take_assistant_run(messages, i);
                let mut had_text = false;
                let mut run_calls = Vec::new();
                for (offset, assistant) in messages[i..end_run].iter().enumerate() {
                    if let Some(reason) = &assistant.reasoning_content {
                        out.push_str("[THINK]");
                        out.push_str(reason);
                        out.push_str("[/THINK]");
                        had_text = false;
                    }
                    if !assistant.content.is_empty() {
                        if had_text {
                            out.push_str("\n\n");
                        }
                        out.push_str(&assistant.content);
                        had_text = assistant_ends_with_text(assistant);
                    } else if offset > 0 && had_text && assistant_ends_with_text(assistant) {
                        had_text = true;
                    }
                    run_calls.extend(assistant.tool_calls.clone());
                }
                out.push_str(&emit_tool_calls_text(&run_calls));
                out.push_str(eos_token);
                last_calls = run_calls;
                i = end_run;
                let end = take_tool_run(messages, i);
                if end > i {
                    out.push_str(&emit_tool_results_text(&messages[i..end], &last_calls));
                    i = end;
                }
            }
            "tool" => {
                let end = take_tool_run(messages, i);
                out.push_str(&emit_tool_results_text(&messages[i..end], &last_calls));
                i = end;
            }
            other => {
                return Err(error_map(format!("unsupported message role '{other}'")));
            }
        }
    }
    Ok(out)
}

fn push_control(tok: &Tokenizer, ids: &mut Vec<u32>, piece: &str) -> redpyre_hal::Result<()> {
    if let Some(id) = tok.token_id(piece) {
        ids.push(id);
        Ok(())
    } else {
        ids.extend(tok.encode_raw(piece)?);
        Ok(())
    }
}

fn push_text(tok: &Tokenizer, ids: &mut Vec<u32>, text: &str) -> redpyre_hal::Result<()> {
    ids.extend(tok.encode_raw(text)?);
    Ok(())
}

fn push_content(
    tok: &Tokenizer,
    ids: &mut Vec<u32>,
    msg: &ChatMessage,
    allow_thinking: bool,
) -> redpyre_hal::Result<()> {
    if let Some(Value::Array(parts)) = &msg.content_value {
        for part in parts {
            let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("text");
            match ty {
                "text" => {
                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                        if !t.is_empty() {
                            push_text(tok, ids, t)?;
                        }
                    }
                }
                "thinking" => {
                    if let Some(t) = part.get("thinking").and_then(|v| v.as_str()) {
                        if allow_thinking {
                            push_control(tok, ids, "[THINK]")?;
                            push_text(tok, ids, t)?;
                            let closed =
                                part.get("closed").and_then(|v| v.as_bool()).unwrap_or(true);
                            if closed {
                                push_control(tok, ids, "[/THINK]")?;
                            }
                        } else {
                            push_text(tok, ids, t)?;
                        }
                    }
                }
                other => {
                    return Err(error_map(format!(
                        "unsupported content part type '{other}'"
                    )));
                }
            }
        }
        return Ok(());
    }
    push_text(tok, ids, &msg.content)
}

fn push_available_tools(
    tok: &Tokenizer,
    ids: &mut Vec<u32>,
    kwargs: &ChatTemplateKwargs,
) -> redpyre_hal::Result<()> {
    let tools = selected_tools(kwargs);
    if tools.is_empty() {
        return Ok(());
    }
    let rendered: Vec<Value> = tools.iter().map(normalize_tool).collect();
    push_control(tok, ids, "[AVAILABLE_TOOLS]")?;
    push_text(tok, ids, &tojson(&Value::Array(rendered)))?;
    push_control(tok, ids, "[/AVAILABLE_TOOLS]")?;
    Ok(())
}

fn push_tool_calls(
    tok: &Tokenizer,
    ids: &mut Vec<u32>,
    calls: &[ToolCall],
) -> redpyre_hal::Result<()> {
    for call in calls {
        push_control(tok, ids, "[TOOL_CALLS]")?;
        push_text(tok, ids, &call.name)?;
        push_control(tok, ids, "[ARGS]")?;
        push_text(tok, ids, &render_tool_arguments(&call.arguments))?;
    }
    Ok(())
}

fn push_tool_results(
    tok: &Tokenizer,
    ids: &mut Vec<u32>,
    results: &[ChatMessage],
    calls: &[ToolCall],
) -> redpyre_hal::Result<()> {
    for result in ordered_tool_results(results, calls) {
        push_control(tok, ids, "[TOOL_RESULTS]")?;
        push_content(tok, ids, result, false)?;
        push_control(tok, ids, "[/TOOL_RESULTS]")?;
    }
    Ok(())
}

/// Encode a NemoChonk chat turn with explicit control-token IDs. User/assistant
/// text is encoded without special-token injection.
pub fn encode_nemochonk_chat(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    kwargs: &ChatTemplateKwargs,
) -> redpyre_hal::Result<Vec<u32>> {
    let mut ids = Vec::new();
    if tok.add_bos {
        if let Some(bos) = tok.bos {
            ids.push(bos);
        }
    }
    let effort = effort_from_kwargs(kwargs)?;
    validate_tool_request(kwargs)?;
    validate_history(messages)?;
    let mut first_user = true;
    let mut last_calls: Vec<ToolCall> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        match msg.role.as_str() {
            "system" => {
                push_control(tok, &mut ids, "[SYSTEM_PROMPT]")?;
                push_text(tok, &mut ids, &msg.content)?;
                push_control(tok, &mut ids, "[/SYSTEM_PROMPT]")?;
                i += 1;
            }
            "user" => {
                if first_user {
                    first_user = false;
                    push_available_tools(tok, &mut ids, kwargs)?;
                    push_control(tok, &mut ids, "[MODEL_SETTINGS]")?;
                    push_text(
                        tok,
                        &mut ids,
                        &format!("{{\"reasoning_effort\": \"{effort}\"}}"),
                    )?;
                    push_control(tok, &mut ids, "[/MODEL_SETTINGS]")?;
                }
                push_control(tok, &mut ids, "[INST]")?;
                push_content(tok, &mut ids, msg, false)?;
                let mut j = i + 1;
                while j < messages.len() && messages[j].role == "user" {
                    if !messages[j].content.is_empty() {
                        if !msg.content.is_empty() || j > i + 1 {
                            push_text(tok, &mut ids, "\n\n")?;
                        }
                        push_content(tok, &mut ids, &messages[j], false)?;
                    }
                    j += 1;
                }
                push_control(tok, &mut ids, "[/INST]")?;
                i = j;
            }
            "assistant" => {
                let end_run = take_assistant_run(messages, i);
                let mut had_text = false;
                let mut run_calls = Vec::new();
                for assistant in &messages[i..end_run] {
                    if let Some(reason) = &assistant.reasoning_content {
                        push_control(tok, &mut ids, "[THINK]")?;
                        push_text(tok, &mut ids, reason)?;
                        push_control(tok, &mut ids, "[/THINK]")?;
                        had_text = false;
                    }
                    if had_text && !assistant.content.is_empty() {
                        push_text(tok, &mut ids, "\n\n")?;
                    }
                    push_content(tok, &mut ids, assistant, true)?;
                    if !assistant.content.is_empty() {
                        had_text = assistant_ends_with_text(assistant);
                    }
                    run_calls.extend(assistant.tool_calls.clone());
                }
                push_tool_calls(tok, &mut ids, &run_calls)?;
                if let Some(eos) = tok.eos {
                    ids.push(eos);
                } else {
                    push_control(tok, &mut ids, "</s>")?;
                }
                last_calls = run_calls;
                i = end_run;
                let end = take_tool_run(messages, i);
                if end > i {
                    push_tool_results(tok, &mut ids, &messages[i..end], &last_calls)?;
                    i = end;
                }
            }
            "tool" => {
                let end = take_tool_run(messages, i);
                push_tool_results(tok, &mut ids, &messages[i..end], &last_calls)?;
                i = end;
            }
            other => {
                return Err(error_map(format!("unsupported message role '{other}'")));
            }
        }
    }
    Ok(ids)
}

pub fn render_plain_chat(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&m.role);
        out.push_str(": ");
        if let Some(parts @ Value::Array(_)) = &m.content_value {
            let content = flatten_parts(parts, "\n\n");
            out.push_str(content.as_deref().unwrap_or(&m.content));
        } else {
            out.push_str(&m.content);
        }
        if !m.tool_calls.is_empty() {
            out.push_str(&emit_tool_calls_text(&m.tool_calls));
        }
    }
    out
}

/// Whether generated chat text should be parsed for native tool calls.
pub fn should_parse_tool_calls(kwargs: &ChatTemplateKwargs) -> bool {
    !selected_tools(kwargs).is_empty()
}

/// Apply `tool_choice` and `parallel_tool_calls` to a parsed generation.
pub fn constrain_parsed_tools(
    parsed: &mut ParsedChatOutput,
    kwargs: &ChatTemplateKwargs,
) -> redpyre_hal::Result<()> {
    let selected = selected_tools(kwargs);
    parsed.tool_calls.retain(|call| {
        valid_arguments(&call.arguments)
            && selected
                .iter()
                .any(|tool| tool_name(tool) == Some(&call.name))
    });
    if !kwargs.parallel_tool_calls {
        parsed.tool_calls.truncate(1);
    }
    let partial =
        parsed.finish_reason == "length" && crate::chat_output::partial_call_text(&parsed.content);
    enforce_tool_choice(parsed, kwargs, partial)
}

/// The server already filtered calls before emission. Use the actual parser
/// state here so a literal marker spelling cannot bypass required choice.
pub(crate) fn enforce_tool_choice(
    parsed: &mut ParsedChatOutput,
    kwargs: &ChatTemplateKwargs,
    partial: bool,
) -> redpyre_hal::Result<()> {
    if partial && parsed.finish_reason == "length" {
        return Ok(());
    }
    if parsed.tool_calls.is_empty() {
        if parsed.finish_reason == "tool_calls" {
            parsed.finish_reason = "stop".into();
        }
        match &kwargs.tool_choice {
            ToolChoice::Required => {
                return Err(error_map(
                    "tool_choice required but the model did not call a tool",
                ));
            }
            ToolChoice::Named(name) => {
                return Err(error_map(format!(
                    "tool_choice requires a call to '{name}'"
                )));
            }
            ToolChoice::Auto | ToolChoice::None => {}
        }
    } else if parsed.finish_reason != "length" {
        parsed.finish_reason = "tool_calls".into();
    }
    Ok(())
}

pub fn parser_for_kwargs(parse_tools: bool, kwargs: &ChatTemplateKwargs) -> ChatOutputParser {
    let allowed = match &kwargs.tool_choice {
        ToolChoice::Named(name) => Some(name.clone()),
        ToolChoice::Auto | ToolChoice::None | ToolChoice::Required => None,
    };
    ChatOutputParser::with_policy(
        parse_tools && should_parse_tool_calls(kwargs),
        allowed,
        kwargs.parallel_tool_calls,
    )
    .with_offered(
        kwargs
            .tools
            .iter()
            .filter_map(tool_name)
            .map(str::to_owned)
            .collect(),
    )
}
