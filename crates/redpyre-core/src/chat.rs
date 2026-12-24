//! NemoChonk / Mistral v15 chat rendering for OpenAI-style messages.

use serde_json::Value;

use crate::error_map::error_map;
use crate::nemochonk::apply_chat_template;
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    /// Original OpenAI content value so structured `thinking` parts keep control IDs.
    pub content_value: Option<Value>,
}

#[derive(Debug, Clone, Default)]
pub struct ChatTemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
}

/// Flatten OpenAI `content` that is either a string or an array of text parts.
pub fn flatten_content(content: &Value) -> redpyre_hal::Result<String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            let mut text_run = false;
            for part in parts {
                let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                match ty {
                    "text" => {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            if !t.is_empty() {
                                if text_run {
                                    out.push_str("\n\n");
                                }
                                out.push_str(t);
                                text_run = true;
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
                            text_run = false;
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
        if !matches!(role.as_str(), "system" | "user" | "assistant") {
            return Err(error_map(format!("unsupported message role '{role}'")));
        }
        let content = flatten_content(m.get("content").unwrap_or(&Value::Null))?;
        let reasoning_content = m
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned);
        out.push(ChatMessage {
            role,
            content,
            reasoning_content,
            content_value: m.get("content").cloned(),
        });
    }
    Ok(out)
}

fn effort_from_kwargs(kwargs: &ChatTemplateKwargs) -> String {
    if kwargs.enable_thinking == Some(false) {
        return "low".into();
    }
    match kwargs.reasoning_effort.as_deref() {
        Some("low" | "high" | "max") => kwargs.reasoning_effort.clone().unwrap(),
        _ => "high".into(),
    }
}

/// Render a multi-turn NemoChonk prompt. BOS is left to the tokenizer.
pub fn render_nemochonk_chat(
    messages: &[ChatMessage],
    kwargs: &ChatTemplateKwargs,
    eos_token: &str,
) -> redpyre_hal::Result<String> {
    if messages.len() == 1
        && messages[0].role == "user"
        && kwargs.reasoning_effort.is_none()
        && kwargs.enable_thinking != Some(false)
    {
        return Ok(apply_chat_template(&messages[0].content, "high"));
    }
    let effort = effort_from_kwargs(kwargs);
    let mut out = String::new();
    let mut first_user = true;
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
                if let Some(reason) = &msg.reasoning_content {
                    out.push_str("[THINK]");
                    out.push_str(reason);
                    out.push_str("[/THINK]");
                }
                out.push_str(&msg.content);
                out.push_str(eos_token);
                i += 1;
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
        let mut text_run = false;
        for part in parts {
            let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("text");
            match ty {
                "text" => {
                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                        if !t.is_empty() {
                            if text_run {
                                push_text(tok, ids, "\n\n")?;
                            }
                            push_text(tok, ids, t)?;
                            text_run = true;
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
                        text_run = false;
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
    let effort = effort_from_kwargs(kwargs);
    let mut first_user = true;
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
                if let Some(reason) = &msg.reasoning_content {
                    push_control(tok, &mut ids, "[THINK]")?;
                    push_text(tok, &mut ids, reason)?;
                    push_control(tok, &mut ids, "[/THINK]")?;
                }
                push_content(tok, &mut ids, msg, true)?;
                if let Some(eos) = tok.eos {
                    ids.push(eos);
                } else {
                    push_control(tok, &mut ids, "</s>")?;
                }
                i += 1;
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
        out.push_str(&m.content);
    }
    out
}
