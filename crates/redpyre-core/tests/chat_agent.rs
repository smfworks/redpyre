use redpyre_core::chat::{
    constrain_parsed_tools, encode_nemochonk_chat, map_reasoning_effort, parse_chat_output,
    parse_chat_output_with_finish, parse_messages, parser_for_kwargs, render_nemochonk_chat,
    resolve_reasoning_effort, tojson, validate_tool_request, ChatOutputParser, ChatTemplateKwargs,
    ParsedChatOutput, ToolChoice,
};
use redpyre_core::fixture::write_tiny_nemochonk_http_gguf;
use redpyre_core::sample::SampleParams;
use redpyre_core::server::{bind_ephemeral, ServeConfig};
use serde_json::{json, Value};

fn weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    })
}

fn terminal_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run a shell command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"]
            }
        }
    })
}

fn kwargs_with_tools(tools: Vec<Value>) -> ChatTemplateKwargs {
    ChatTemplateKwargs {
        tools,
        tool_choice: ToolChoice::Auto,
        ..ChatTemplateKwargs::default()
    }
}

#[test]
fn maps_common_openai_reasoning_effort_values() {
    assert_eq!(map_reasoning_effort("low").unwrap(), "low");
    assert_eq!(map_reasoning_effort("minimal").unwrap(), "low");
    assert_eq!(map_reasoning_effort("none").unwrap(), "low");
    assert_eq!(map_reasoning_effort("medium").unwrap(), "high");
    assert_eq!(map_reasoning_effort("high").unwrap(), "high");
    assert_eq!(map_reasoning_effort("xhigh").unwrap(), "max");
    assert_eq!(map_reasoning_effort("max").unwrap(), "max");
    assert_eq!(map_reasoning_effort("ultra").unwrap(), "max");
    assert!(map_reasoning_effort("unknown").is_err());
}

#[test]
fn top_level_reasoning_effort_is_used_when_kwargs_omit_it() {
    let kwargs = ChatTemplateKwargs::default();
    assert_eq!(
        resolve_reasoning_effort(Some("medium"), &kwargs).unwrap(),
        "high"
    );
    assert_eq!(
        resolve_reasoning_effort(Some("max"), &kwargs).unwrap(),
        "max"
    );
    assert_eq!(resolve_reasoning_effort(None, &kwargs).unwrap(), "high");
    assert!(resolve_reasoning_effort(Some("unknown"), &kwargs).is_err());

    let kwargs = ChatTemplateKwargs {
        reasoning_effort: Some("low".into()),
        ..ChatTemplateKwargs::default()
    };
    assert_eq!(
        resolve_reasoning_effort(Some("max"), &kwargs).unwrap(),
        "low",
        "chat_template_kwargs.reasoning_effort stays more specific than the top-level field"
    );
}

#[test]
fn render_includes_available_tools_before_model_settings() {
    let messages = parse_messages(&json!([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"}
    ]))
    .unwrap();
    let rendered =
        render_nemochonk_chat(&messages, &kwargs_with_tools(vec![weather_tool()]), "</s>").unwrap();
    let tools_at = rendered.find("[AVAILABLE_TOOLS]").expect("tools block");
    let settings_at = rendered.find("[MODEL_SETTINGS]").expect("settings block");
    assert!(
        tools_at < settings_at,
        "AVAILABLE_TOOLS must precede MODEL_SETTINGS: {rendered}"
    );
    assert!(rendered.contains(
        "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the current weather for a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS]"
    ));
    assert!(rendered.contains("[/AVAILABLE_TOOLS]"));
    assert!(rendered.contains("[INST]Weather in Paris?[/INST]"));
}

#[test]
fn tool_choice_none_omits_available_tools() {
    let messages = parse_messages(&json!([{"role": "user", "content": "Hi"}])).unwrap();
    let rendered = render_nemochonk_chat(
        &messages,
        &ChatTemplateKwargs {
            tools: vec![weather_tool()],
            tool_choice: ToolChoice::None,
            ..ChatTemplateKwargs::default()
        },
        "</s>",
    )
    .unwrap();
    assert!(
        !rendered.contains("[AVAILABLE_TOOLS]"),
        "tool_choice none must not advertise tools: {rendered}"
    );
}

#[test]
fn named_tool_choice_keeps_only_that_function() {
    let messages = parse_messages(&json!([{"role": "user", "content": "Hi"}])).unwrap();
    let rendered = render_nemochonk_chat(
        &messages,
        &ChatTemplateKwargs {
            tools: vec![weather_tool(), terminal_tool()],
            tool_choice: ToolChoice::Named("terminal".into()),
            ..ChatTemplateKwargs::default()
        },
        "</s>",
    )
    .unwrap();
    assert!(rendered.contains("terminal"));
    assert!(
        !rendered.contains("get_weather"),
        "named tool_choice must drop other tools: {rendered}"
    );
}

#[test]
fn multi_turn_tool_calls_and_results_use_native_markers() {
    let messages = parse_messages(&json!([
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": null,
            "reasoning_content": "Need the weather tool.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"city\":\"Paris\"}"
                }
            }]
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "get_weather",
            "content": "Sunny, 22C"
        }
    ]))
    .unwrap();
    let rendered =
        render_nemochonk_chat(&messages, &kwargs_with_tools(vec![weather_tool()]), "</s>").unwrap();
    assert!(rendered.contains("[THINK]Need the weather tool.[/THINK]"));
    assert!(rendered.contains("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}"));
    assert!(rendered.contains("[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]"));
    assert!(
        rendered.contains("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>[TOOL_RESULTS]"),
        "tool results follow the assistant turn: {rendered}"
    );
}

#[test]
fn parallel_tool_results_follow_call_id_order() {
    let messages = parse_messages(&json!([
        {"role": "user", "content": "Compare"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
                {"id": "call_b", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\":\"date\"}"}}
            ]
        },
        {"role": "tool", "tool_call_id": "call_b", "content": "Mon"},
        {"role": "tool", "tool_call_id": "call_a", "content": "Sunny"}
    ]))
    .unwrap();
    let rendered =
        render_nemochonk_chat(&messages, &ChatTemplateKwargs::default(), "</s>").unwrap();
    let paris = rendered.find("[TOOL_RESULTS]Sunny[/TOOL_RESULTS]").unwrap();
    let date = rendered.find("[TOOL_RESULTS]Mon[/TOOL_RESULTS]").unwrap();
    assert!(
        paris < date,
        "results must follow assistant tool_call id order: {rendered}"
    );
    assert!(rendered.contains("[TOOL_CALLS]get_weather[ARGS]"));
    assert!(rendered.contains("[TOOL_CALLS]terminal[ARGS]"));
}

#[test]
fn encode_emits_tool_control_token_ids() {
    let path = temp_model("encode-tools");
    let model = redpyre_core::LoadedModel::load(&path).unwrap();
    let tok = &model.tokenizer;
    let ids = encode_nemochonk_chat(
        tok,
        &parse_messages(&json!([
            {"role": "user", "content": "a"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": "{\"command\":\"ls\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Cargo.toml"}
        ]))
        .unwrap(),
        &kwargs_with_tools(vec![terminal_tool()]),
    )
    .unwrap();
    let decoded = tok.decode_with_specials(&ids, true);
    assert!(
        decoded.contains("[AVAILABLE_TOOLS]"),
        "encoded prompt missing AVAILABLE_TOOLS: {decoded}"
    );
    assert!(
        decoded.contains("[TOOL_CALLS]terminal[ARGS]"),
        "encoded prompt missing native tool call: {decoded}"
    );
    assert!(
        decoded.contains("[TOOL_RESULTS]Cargo.toml[/TOOL_RESULTS]"),
        "encoded prompt missing tool result: {decoded}"
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn parse_separates_reasoning_from_answer() {
    let parsed = parse_chat_output("[THINK]plan the answer[/THINK]Paris", true);
    assert_eq!(parsed.reasoning_content.as_deref(), Some("plan the answer"));
    assert_eq!(parsed.content, "Paris");
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.finish_reason, "stop");
}

#[test]
fn parse_tool_calls_after_reasoning() {
    let parsed = parse_chat_output(
        "[THINK]call the tool[/THINK][TOOL_CALLS]terminal[ARGS]{\"command\":\"ls\"}",
        true,
    );
    assert_eq!(parsed.reasoning_content.as_deref(), Some("call the tool"));
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "terminal");
    assert_eq!(parsed.tool_calls[0].arguments, "{\"command\":\"ls\"}");
    assert_eq!(parsed.finish_reason, "tool_calls");
}

#[test]
fn parse_multiple_tool_calls() {
    let parsed = parse_chat_output(
        "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}[TOOL_CALLS]terminal[ARGS]{\"command\":\"date\"}",
        true,
    );
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    assert_eq!(parsed.tool_calls[1].name, "terminal");
    assert_eq!(parsed.finish_reason, "tool_calls");
}

#[test]
fn reasoning_markers_are_not_parsed_as_tool_calls() {
    let parsed = parse_chat_output(
        "[THINK]I could emit [TOOL_CALLS]terminal[ARGS]{\"command\":\"rm\"} but I will not.[/THINK]No tools needed.",
        true,
    );
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content, "No tools needed.");
    assert!(parsed
        .reasoning_content
        .as_deref()
        .unwrap()
        .contains("[TOOL_CALLS]terminal"));
    assert_eq!(parsed.finish_reason, "stop");
}

#[test]
fn streaming_parser_holds_split_think_and_tool_markers() {
    let mut parser = ChatOutputParser::new(true);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut names = Vec::new();
    let mut args = String::new();

    for chunk in [
        "[",
        "TH",
        "INK]rea",
        "son[/TH",
        "INK][TOOL",
        "_CALLS]term",
        "inal[AR",
        "GS]{\"command\":",
        "\"ls\"}",
    ] {
        let delta = parser.push(chunk);
        if let Some(piece) = delta.reasoning_content {
            reasoning.push_str(&piece);
        }
        if let Some(piece) = delta.content {
            content.push_str(&piece);
            assert!(
                !piece.contains("[THINK]") && !piece.contains("[TOOL_CALLS]"),
                "markers leaked into streamed content: {piece}"
            );
        }
        for call in delta.tool_calls {
            if let Some(name) = call.name {
                names.push(name);
            }
            if let Some(piece) = call.arguments {
                args.push_str(&piece);
            }
        }
    }
    let done = parser.finish("stop");
    if let Some(piece) = done.delta.reasoning_content {
        reasoning.push_str(&piece);
    }
    if let Some(piece) = done.delta.content {
        content.push_str(&piece);
    }
    for call in done.delta.tool_calls {
        if let Some(name) = call.name {
            names.push(name);
        }
        if let Some(piece) = call.arguments {
            args.push_str(&piece);
        }
    }

    assert_eq!(reasoning, "reason");
    assert_eq!(content, "");
    assert_eq!(names, vec!["terminal".to_string()]);
    assert_eq!(args, "{\"command\":\"ls\"}");
    assert_eq!(done.parsed.finish_reason, "tool_calls");
    assert_eq!(done.parsed.tool_calls[0].name, "terminal");
}

#[test]
fn streaming_plain_text_without_markers_stays_in_content() {
    let mut parser = ChatOutputParser::new(true);
    let mut content = String::new();
    for chunk in ["Hel", "lo"] {
        if let Some(piece) = parser.push(chunk).content {
            content.push_str(&piece);
        }
    }
    let done = parser.finish("stop");
    if let Some(piece) = done.delta.content {
        content.push_str(&piece);
    }
    assert_eq!(content, "Hello");
    assert!(done.parsed.reasoning_content.is_none());
    assert!(done.parsed.tool_calls.is_empty());
}

#[test]
fn available_tools_tojson_matches_hf_and_llama_cpp() {
    let tool = json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Café lookup",
            "parameters": {
                "z_first": true,
                "a_second": {"type": "string"}
            }
        }
    });
    let rendered = render_nemochonk_chat(
        &parse_messages(&json!([{"role": "user", "content": "Hi"}])).unwrap(),
        &kwargs_with_tools(vec![tool]),
        "</s>",
    )
    .unwrap();
    assert!(rendered.contains(
        "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"lookup\", \"description\": \"Café lookup\", \"parameters\": {\"z_first\": true, \"a_second\": {\"type\": \"string\"}}}}][/AVAILABLE_TOOLS]"
    ));
    assert_eq!(
        tojson(&json!({"b": 1, "a": "é"})),
        "{\"b\": 1, \"a\": \"é\"}"
    );
}

#[test]
fn consecutive_assistants_share_one_eos_and_join_with_blank_line() {
    let rendered = render_nemochonk_chat(
        &parse_messages(&json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "assistant", "content": "Again"}
        ]))
        .unwrap(),
        &ChatTemplateKwargs::default(),
        "</s>",
    )
    .unwrap();
    assert!(
        rendered.contains("[INST]Hi[/INST]Hello\n\nAgain</s>"),
        "{rendered}"
    );
    assert_eq!(rendered.matches("</s>").count(), 1);
}

#[test]
fn adjacent_text_parts_concatenate_directly() {
    let rendered = render_nemochonk_chat(
        &parse_messages(&json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "world"}
            ]
        }]))
        .unwrap(),
        &ChatTemplateKwargs::default(),
        "</s>",
    )
    .unwrap();
    assert!(rendered.contains("[INST]Helloworld[/INST]"), "{rendered}");
}

#[test]
fn historical_tool_arguments_use_tojson_and_empty_becomes_object() {
    let rendered = render_nemochonk_chat(
        &parse_messages(&json!([
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": {"city": "Paris", "units": "C"}}},
                    {"id": "call_2", "type": "function", "function": {"name": "noop", "arguments": ""}}
                ]
            }
        ]))
        .unwrap(),
        &ChatTemplateKwargs::default(),
        "</s>",
    )
    .unwrap();
    assert!(
        rendered.contains("[TOOL_CALLS]lookup[ARGS]{\"city\": \"Paris\", \"units\": \"C\"}"),
        "{rendered}"
    );
    assert!(rendered.contains("[TOOL_CALLS]noop[ARGS]{}"), "{rendered}");
}

#[test]
fn named_tool_choice_missing_from_tools_is_rejected() {
    let err = validate_tool_request(&ChatTemplateKwargs {
        tools: vec![weather_tool()],
        tool_choice: ToolChoice::Named("terminal".into()),
        ..ChatTemplateKwargs::default()
    })
    .unwrap_err();
    assert!(err.to_string().contains("terminal"));
}

#[test]
fn required_tool_choice_without_tools_is_rejected() {
    let err = validate_tool_request(&ChatTemplateKwargs {
        tool_choice: ToolChoice::Required,
        ..ChatTemplateKwargs::default()
    })
    .unwrap_err();
    assert!(err.to_string().contains("required"));
}

#[test]
fn required_and_named_choices_are_enforced_on_output() {
    let mut parsed = ParsedChatOutput {
        reasoning_content: None,
        content: "no tool".into(),
        tool_calls: Vec::new(),
        finish_reason: "stop".into(),
    };
    let required = ChatTemplateKwargs {
        tools: vec![weather_tool()],
        tool_choice: ToolChoice::Required,
        ..ChatTemplateKwargs::default()
    };
    assert!(constrain_parsed_tools(&mut parsed, &required).is_err());

    let mut parsed = parse_chat_output(
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]terminal[ARGS]{\"command\": \"ls\"}",
        true,
    );
    let named = ChatTemplateKwargs {
        tools: vec![weather_tool(), terminal_tool()],
        tool_choice: ToolChoice::Named("terminal".into()),
        parallel_tool_calls: false,
        ..ChatTemplateKwargs::default()
    };
    constrain_parsed_tools(&mut parsed, &named).unwrap();
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "terminal");
}

#[test]
fn truncated_tool_call_is_not_emitted_and_keeps_length() {
    let parsed = parse_chat_output_with_finish(
        "[THINK]need a tool[/THINK][TOOL_CALLS]terminal[ARGS]{\"command\":",
        true,
        "length",
    );
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.finish_reason, "length");
    assert_eq!(parsed.reasoning_content.as_deref(), Some("need a tool"));
    assert!(parsed
        .content
        .contains("[TOOL_CALLS]terminal[ARGS]{\"command\":"));
}

#[test]
fn earlier_complete_call_still_keeps_length_when_later_call_is_truncated() {
    let parsed = parse_chat_output_with_finish(
        "[TOOL_CALLS]terminal[ARGS]{\"command\": \"ls\"}[TOOL_CALLS]get_weather[ARGS]{\"city\":",
        true,
        "length",
    );
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "terminal");
    assert_eq!(parsed.tool_calls[0].id, "call_0");
    assert_eq!(parsed.finish_reason, "length");
    assert!(parsed
        .content
        .contains("[TOOL_CALLS]get_weather[ARGS]{\"city\":"));
}

#[test]
fn streaming_named_and_parallel_filters_match_final_parse() {
    let kwargs = ChatTemplateKwargs {
        tools: vec![weather_tool(), terminal_tool()],
        tool_choice: ToolChoice::Named("terminal".into()),
        parallel_tool_calls: false,
        ..ChatTemplateKwargs::default()
    };
    let mut parser = parser_for_kwargs(true, &kwargs);
    let mut streamed = Vec::new();
    for chunk in [
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
        "[TOOL_CALLS]terminal[ARGS]{\"command\": \"ls\"}",
        "[TOOL_CALLS]terminal[ARGS]{\"command\": \"pwd\"}",
    ] {
        streamed.extend(parser.push(chunk).tool_calls);
    }
    let done = parser.finish("stop");
    streamed.extend(done.delta.tool_calls);
    let names: Vec<_> = streamed
        .iter()
        .filter_map(|call| call.name.clone())
        .collect();
    assert_eq!(names, vec!["terminal".to_string()]);
    assert_eq!(streamed[0].index, 0);
    assert_eq!(done.parsed.tool_calls.len(), 1);
    assert_eq!(done.parsed.tool_calls[0].name, "terminal");
    assert_eq!(done.parsed.tool_calls[0].id, "call_0");
    assert!(
        !done.parsed.content.contains("[TOOL_CALLS]"),
        "filtered valid calls must be dropped, not copied into content: {}",
        done.parsed.content
    );
}

#[test]
fn filtered_valid_calls_are_dropped_while_invalid_calls_stay_in_content() {
    let kwargs = ChatTemplateKwargs {
        tools: vec![weather_tool(), terminal_tool()],
        tool_choice: ToolChoice::Named("terminal".into()),
        parallel_tool_calls: false,
        ..ChatTemplateKwargs::default()
    };
    let mut parser = parser_for_kwargs(true, &kwargs);
    let _ = parser.push(concat!(
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
        "[TOOL_CALLS]terminal[ARGS]{\"command\": \"ls\"}",
        "[TOOL_CALLS]terminal[ARGS]{\"command\": \"pwd\"}",
        "[TOOL_CALLS]terminal[ARGS]{not-json}"
    ));
    let parsed = parser.finish("stop").parsed;
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "terminal");
    assert_eq!(parsed.tool_calls[0].arguments, "{\"command\": \"ls\"}");
    assert!(!parsed.content.contains("get_weather"));
    assert!(!parsed.content.contains("pwd"));
    assert!(parsed
        .content
        .contains("[TOOL_CALLS]terminal[ARGS]{not-json}"));
}

#[test]
fn invalid_tool_arguments_are_not_executable_calls() {
    let parsed = parse_chat_output("[TOOL_CALLS]terminal[ARGS]{not-json}", true);
    assert!(parsed.tool_calls.is_empty());
    assert!(parsed
        .content
        .contains("[TOOL_CALLS]terminal[ARGS]{not-json}"));
    assert_eq!(parsed.finish_reason, "stop");
}

fn temp_model(tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "redpyre-chat-agent-{}-{tag}.gguf",
        std::process::id()
    ));
    write_tiny_nemochonk_http_gguf(&path).unwrap();
    path
}

fn cfg(model: std::path::PathBuf) -> ServeConfig {
    ServeConfig {
        served_model_name: "tiny-nc".into(),
        model,
        mtp_model: None,
        mtp_draft_tokens: 2,
        host: "127.0.0.1".into(),
        port: 0,
        context: 1024,
        max_request_bytes: 1024 * 1024,
        backend: "cpu".into(),
        sample: SampleParams::greedy(),
    }
}

async fn start(tag: &str) -> (std::path::PathBuf, String, tokio::task::JoinHandle<()>) {
    let model = temp_model(tag);
    let (addr, handle) = bind_ephemeral(cfg(model.clone())).await.unwrap();
    (model, format!("http://{addr}"), handle)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_accepts_tools_tool_results_and_top_level_effort() {
    let (model, base, handle) = start("tools").await;
    let body = json!({
        "messages": [{"role": "user", "content": "run ls"}],
        "tools": [terminal_tool()],
        "tool_choice": "auto",
        "reasoning_effort": "medium",
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp = post_json(&format!("{base}/v1/chat/completions"), &body).await;
    assert_eq!(resp["object"], "chat.completion");
    assert_eq!(resp["choices"][0]["message"]["role"], "assistant");
    assert!(
        resp["choices"][0]["message"]["content"].is_string()
            || resp["choices"][0]["message"]["content"].is_null()
    );

    let follow = json!({
        "messages": [
            {"role": "user", "content": "run ls"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": "{\"command\":\"ls\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Cargo.toml"}
        ],
        "tools": [terminal_tool()],
        "reasoning_effort": "low",
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp = post_json(&format!("{base}/v1/chat/completions"), &follow).await;
    assert_eq!(resp["object"], "chat.completion");

    let (status, err) = post_status(
        &format!("{base}/v1/chat/completions"),
        &json!({
            "messages": [{"role": "user", "content": "ab"}],
            "reasoning_effort": "unknown",
            "max_tokens": 1
        }),
    )
    .await;
    assert_eq!(status, 400);
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("reasoning_effort"));

    let (status, err) = post_status(
        &format!("{base}/v1/chat/completions"),
        &json!({
            "messages": [{"role": "user", "content": "ab"}],
            "tools": [terminal_tool()],
            "tool_choice": {"type": "function", "function": {"name": "missing"}},
            "max_tokens": 1
        }),
    )
    .await;
    assert_eq!(status, 400);
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("missing"));

    let (status, err) = post_status(
        &format!("{base}/v1/chat/completions"),
        &json!({
            "messages": [{"role": "user", "content": "ab"}],
            "tools": [terminal_tool()],
            "tool_choice": "required",
            "max_tokens": 2,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, 500);
    assert_eq!(err["error"]["type"], "server_error");

    let stream = post_text(
        &format!("{base}/v1/chat/completions"),
        &json!({
            "messages": [{"role": "user", "content": "ab"}],
            "tools": [terminal_tool()],
            "tool_choice": "required",
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await;
    assert!(stream.contains("server_error"), "{stream}");
    assert!(stream.contains("data: [DONE]"), "{stream}");

    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_streaming_still_completes_with_tools_and_effort() {
    let (model, base, handle) = start("stream-tools").await;
    let body = json!({
        "messages": [{"role": "user", "content": "ab"}],
        "tools": [terminal_tool()],
        "reasoning_effort": "high",
        "max_tokens": 3,
        "stream": true
    });
    let text = post_text(&format!("{base}/v1/chat/completions"), &body).await;
    assert!(text.contains("data: "));
    assert!(text.contains("data: [DONE]"));
    assert!(text.contains("chat.completion.chunk"));
    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn raw_completions_are_unchanged_by_chat_tool_support() {
    let (model, base, handle) = start("raw").await;
    let ok = post_json(
        &format!("{base}/v1/completions"),
        &json!({"prompt": "ab", "max_tokens": 3, "temperature": 0.0}),
    )
    .await;
    assert_eq!(ok["object"], "text_completion");
    assert!(ok["choices"][0]["text"].is_string());
    handle.abort();
    let _ = std::fs::remove_file(model);
}

async fn post_status(url: &str, body: &Value) -> (u16, Value) {
    let (status, text) = post_raw(url, &body.to_string()).await;
    let v = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v)
}

async fn post_json(url: &str, body: &Value) -> Value {
    let (status, text) = post_raw(url, &body.to_string()).await;
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap()
}

async fn post_text(url: &str, body: &Value) -> String {
    let (status, text) = post_raw(url, &body.to_string()).await;
    assert_eq!(status, 200, "{text}");
    text
}

async fn post_raw(url: &str, body: &str) -> (u16, String) {
    let url = url.strip_prefix("http://").unwrap();
    let (host, path) = url.split_once('/').unwrap();
    let path = format!("/{path}");
    let host = host.to_string();
    let body = body.to_string();
    tokio::task::spawn_blocking(move || {
        use std::io::{Read, Write};
        use std::net::TcpStream;
        let mut stream = TcpStream::connect(&host).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(30)))
            .unwrap();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).unwrap();
        let text = String::from_utf8_lossy(&buf);
        let status = text
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let body = text.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
        (status, body)
    })
    .await
    .unwrap()
}
