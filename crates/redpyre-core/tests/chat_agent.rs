use redpyre_core::chat::{
    constrain_parsed_tools, encode_nemochonk_chat, map_reasoning_effort, parse_chat_output,
    parse_chat_output_with_finish, parse_messages, parser_for_kwargs, render_nemochonk_chat,
    resolve_reasoning_effort, tojson, validate_tool_request, ChatOutputParser, ChatTemplateKwargs,
    ParsedChatOutput, ToolChoice,
};
use redpyre_core::fixture::write_tiny_nemochonk_http_gguf;
use redpyre_core::sample::SampleParams;
use redpyre_core::server::ServeConfig;
mod support;
use serde_json::{json, Value};
use support::Client;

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
fn null_tool_fields_render_like_omitted_fields() {
    let messages = parse_messages(&json!([{"role": "user", "content": "Hi"}])).unwrap();
    let render =
        |tool| render_nemochonk_chat(&messages, &kwargs_with_tools(vec![tool]), "</s>").unwrap();
    let omitted = render(simple_tool("f"));
    assert!(omitted.contains(r#""description": "", "parameters": {}"#));
    let mut tool = simple_tool("f");
    tool["function"]["description"] = Value::Null;
    tool["function"]["parameters"] = Value::Null;
    assert_eq!(render(tool), omitted);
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
fn tool_calls_after_preambles_at_every_split() {
    for (prefix, content, reasoning, args) in [
        (
            "Let me check.",
            "Let me check.",
            None,
            r#"{"command": "ls"}"#,
        ),
        (
            "[THINK]plan[/THINK]Let me check.",
            "Let me check.",
            Some("plan"),
            r#"{"command": "ls"}"#,
        ),
        ("Sure.\n", "Sure.\n", None, "{}"),
    ] {
        let input = format!("{prefix}[TOOL_CALLS]terminal[ARGS]{args}");
        for parsed in [
            parse_chat_output(&input, true),
            every_split(ChatOutputParser::new(true), &input, "stop"),
        ] {
            assert_eq!(parsed.content, content);
            assert_eq!(parsed.reasoning_content.as_deref(), reasoning);
            assert_eq!(parsed.finish_reason, "tool_calls");
            assert_eq!(parsed.tool_calls.len(), 1);
            assert_eq!(parsed.tool_calls[0].name, "terminal");
            assert_eq!(parsed.tool_calls[0].arguments, args);
        }
    }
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
    assert!(parsed.tool_calls[0].id.starts_with("call_"));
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
    assert_eq!(streamed[0].id.as_ref(), Some(&done.parsed.tool_calls[0].id));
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

fn start(tag: &str) -> (std::path::PathBuf, Client) {
    let model = temp_model(tag);
    let client = Client::new(cfg(model.clone()));
    (model, client)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_accepts_tools_tool_results_and_top_level_effort() {
    let (model, client) = start("tools");
    let body = json!({
        "messages": [{"role": "user", "content": "run ls"}],
        "tools": [terminal_tool()],
        "tool_choice": "auto",
        "reasoning_effort": "medium",
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp = client.post_json("/v1/chat/completions", &body).await;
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
    let resp = client.post_json("/v1/chat/completions", &follow).await;
    assert_eq!(resp["object"], "chat.completion");

    let (status, err) = client
        .post_status(
            "/v1/chat/completions",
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

    let (status, err) = client
        .post_status(
            "/v1/chat/completions",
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

    let (status, err) = client
        .post_status(
            "/v1/chat/completions",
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

    let stream = client
        .post_text(
            "/v1/chat/completions",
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

    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_streaming_still_completes_with_tools_and_effort() {
    let (model, client) = start("stream-tools");
    let body = json!({
        "messages": [{"role": "user", "content": "ab"}],
        "tools": [terminal_tool()],
        "reasoning_effort": "high",
        "max_tokens": 3,
        "stream": true
    });
    let text = client.post_text("/v1/chat/completions", &body).await;
    assert!(text.contains("data: "));
    assert!(text.contains("data: [DONE]"));
    assert!(text.contains("chat.completion.chunk"));
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn raw_completions_are_unchanged_by_chat_tool_support() {
    let (model, client) = start("raw");
    let ok = client
        .post_json(
            "/v1/completions",
            &json!({"prompt": "ab", "max_tokens": 3, "temperature": 0.0}),
        )
        .await;
    assert_eq!(ok["object"], "text_completion");
    assert!(ok["choices"][0]["text"].is_string());
    let _ = std::fs::remove_file(model);
}

// Keep inference and HTTP serialization real. Give the CPU fixture a
// deterministic greedy path from the final ']' of [/INST] to EOS. Each
// transition uses one distinct residual dimension in the embedding/head.
fn scripted_model(path: &std::path::Path, controls: bool, preamble: bool) {
    use redpyre_formats::{writer::GgufWriter, GgufFile, GgufValue};
    let src = GgufFile::from_bytes(&std::fs::read(path).unwrap()).unwrap();
    let mut w = GgufWriter::new();
    let pieces = [
        ("[THINK]", true),
        ("plan[/THINK][TOOL_CALLS]f[ARGS]{}", false),
        ("[/THINK]", true),
        ("[TOOL_CALLS]", true),
        ("[ARGS]", true),
        ("{\"x\":\"", false),
        ("\"}", false),
        ("Let me check.", false),
    ];
    for (key, val) in &src.metadata {
        let mut val = val.clone();
        if let GgufValue::Array(items) = &mut val {
            for (i, &(piece, special)) in pieces.iter().enumerate() {
                // Replace unused non-ASCII byte slots in this ASCII prompt fixture.
                match key.as_str() {
                    "tokenizer.ggml.tokens" => items[240 + i] = GgufValue::String(piece.into()),
                    "tokenizer.ggml.token_type" if controls && special => {
                        items[240 + i] = GgufValue::I32(3)
                    }
                    _ => {}
                }
            }
        }
        w.add_meta(key, val);
    }
    let byte = |b: u8| 3 + usize::from(b);
    let mut path_ids = vec![
        byte(b']'),
        240,
        241,
        242,
        243,
        byte(b'f'),
        244,
        245,
        byte(0xc3),
        byte(0xa9),
        246,
        2,
    ];
    if preamble {
        path_ids.insert(4, 247);
    }
    for t in &src.tensors {
        let data = if matches!(t.name.as_str(), "token_embd.weight" | "output.weight") {
            let width = t.dims[0] as usize;
            let mut vals = vec![0.; width * t.dims[1] as usize];
            for (i, pair) in path_ids.windows(2).enumerate() {
                let row = pair[usize::from(t.name == "output.weight")];
                vals[row * width + i] = 100.;
            }
            redpyre_formats::quant::quantize_q8_0(&vals).unwrap()
        } else {
            src.tensor_data(t).unwrap().to_vec()
        };
        w.add_tensor(&t.name, t.dims.clone(), t.dtype, data);
    }
    std::fs::write(path, w.to_bytes().unwrap()).unwrap();
}

fn simple_tool(name: &str) -> Value {
    json!({"type":"function","function":{"name":name}})
}

const CHAT: &str = "/v1/chat/completions";

async fn compare_http(client: &Client, mut body: Value) -> Value {
    let response = client.post_json(CHAT, &body).await;
    let choice = &response["choices"][0];
    let mut message = choice["message"].clone();
    body["stream"] = json!(true);
    let stream = client.post_text(CHAT, &body).await;
    let mut reconstructed = json!({"content": null});
    let mut finish = Value::Null;
    let mut calls = vec![];
    assert!(stream.ends_with("data: [DONE]\n\n"));
    for event in stream.split("\n\n").take_while(|e| *e != "data: [DONE]") {
        let chunk: Value = serde_json::from_str(event.strip_prefix("data: ").unwrap()).unwrap();
        assert!(chunk.get("error").is_none(), "{stream}");
        let part = &chunk["choices"][0];
        let delta = &part["delta"];
        if !part["finish_reason"].is_null() {
            finish = part["finish_reason"].clone();
        }
        for key in ["role", "content", "reasoning_content"] {
            if let Some(piece) = delta[key].as_str() {
                reconstructed[key] =
                    json!(reconstructed[key].as_str().unwrap_or_default().to_owned() + piece);
            }
        }
        if let Some(entries) = delta["tool_calls"].as_array() {
            for entry in entries {
                let mut call = entry.clone();
                assert_eq!(
                    call.as_object_mut().unwrap().remove("index"),
                    Some(json!(calls.len()))
                );
                let id = call["id"].as_str().unwrap();
                assert!(id.starts_with("call_"));
                let expected_id = &mut message["tool_calls"][calls.len()]["id"];
                assert!(expected_id.as_str().unwrap().starts_with("call_"));
                assert_ne!(id, expected_id.as_str().unwrap());
                *expected_id = json!(id);
                calls.push(call);
            }
        }
    }
    if !calls.is_empty() {
        reconstructed["tool_calls"] = json!(calls);
    }
    assert_eq!(finish, choice["finish_reason"], "{stream}");
    assert_eq!(reconstructed, message, "{stream}");
    choice.clone()
}

#[tokio::test]
async fn native_call_http_matches_sse_with_split_utf8_and_literal_reasoning_markers() {
    let model = temp_model("native");
    scripted_model(&model, true, false);
    let client = Client::new(cfg(model.clone()));
    let mut body = json!({
        "messages":[{"role":"user","content":"hi"}],
        "tools":[simple_tool("f")], "tool_choice":"required",
        "max_tokens":12, "stop":["unused-stop"]
    });
    let choice = compare_http(&client, body.clone()).await;
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(
        message["reasoning_content"],
        "plan[/THINK][TOOL_CALLS]f[ARGS]{}"
    );
    assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(
        message["tool_calls"][0]["function"],
        json!({"name":"f","arguments":"{\"x\":\"é\"}"})
    );
    assert!(message["content"].is_null());

    body["max_tokens"] = json!(7);
    for choice in [json!("required"), simple_tool("f")] {
        body["tool_choice"] = choice;
        let partial = compare_http(&client, body.clone()).await;
        assert_eq!(partial["finish_reason"], "length");
        assert_eq!(
            partial["message"]["content"],
            "[TOOL_CALLS]f[ARGS]{\"x\":\""
        );
        assert!(partial["message"].get("tool_calls").is_none());
    }
    body["max_tokens"] = json!(12);
    body["tools"] = json!([simple_tool("g")]);
    body["tool_choice"] = json!("auto");
    let rejected = compare_http(&client, body.clone()).await;
    assert!(rejected["message"].get("tool_calls").is_none());
    assert_eq!(
        rejected["message"]["content"],
        "[TOOL_CALLS]f[ARGS]{\"x\":\"é\"}"
    );
    body["tool_choice"] = json!("required");
    assert_eq!(client.post_status(CHAT, &body).await.0, 500);
    body["stream"] = json!(true);
    let stream = client.post_text(CHAT, &body).await;
    assert!(stream.contains("server_error"));
    assert!(!stream.contains("\"tool_calls\""));
    let _ = std::fs::remove_file(model);
}

#[tokio::test]
async fn native_call_after_preamble_matches_sse_and_json() {
    let model = temp_model("preamble");
    scripted_model(&model, true, true);
    let client = Client::new(cfg(model.clone()));
    let body = json!({
        "messages":[{"role":"user","content":"hi"}],
        "tools":[simple_tool("f")], "max_tokens":12, "stop":["unused-stop"]
    });
    let choice = compare_http(&client, body).await;
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["content"], "Let me check.");
    assert_eq!(
        message["reasoning_content"],
        "plan[/THINK][TOOL_CALLS]f[ARGS]{}"
    );
    assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(
        message["tool_calls"][0]["function"],
        json!({"name":"f","arguments":"{\"x\":\"é\"}"})
    );
    let _ = std::fs::remove_file(model);
}

#[tokio::test]
async fn ordinary_tokens_spelling_native_markers_stay_literal() {
    let model = temp_model("literal");
    scripted_model(&model, false, true);
    let client = Client::new(cfg(model.clone()));
    let body = json!({
        "messages":[{"role":"user","content":"hi"}],
        "tools":[simple_tool("f")],"max_tokens":12
    });
    let choice = compare_http(&client, body).await;
    assert_eq!(
        choice["message"],
        json!({"role":"assistant",
        "content":"[THINK]plan[/THINK][TOOL_CALLS]f[ARGS]{}[/THINK]Let me check.[TOOL_CALLS]f[ARGS]{\"x\":\"é\"}"})
    );
    let _ = std::fs::remove_file(model);
}

fn every_split(parser: ChatOutputParser, input: &str, finish: &str) -> ParsedChatOutput {
    // Cloning before the first push holds the per-response ID prefix fixed.
    let mut whole = parser.clone();
    whole.push(input);
    let expected = whole.finish(finish).parsed;
    for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
        let mut streamed = parser.clone();
        let a = streamed.push(&input[..split]);
        let b = streamed.push(&input[split..]);
        let end = streamed.finish(finish);
        assert_eq!(end.parsed, expected, "{split} in {input}");
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = vec![];
        for delta in [a, b, end.delta] {
            content.push_str(delta.content.as_deref().unwrap_or(""));
            reasoning.push_str(delta.reasoning_content.as_deref().unwrap_or(""));
            for d in delta.tool_calls {
                assert_eq!(d.index, calls.len());
                calls.push(redpyre_core::chat::ParsedToolCall {
                    id: d.id.unwrap(),
                    name: d.name.unwrap(),
                    arguments: d.arguments.unwrap(),
                });
            }
        }
        assert_eq!(calls, expected.tool_calls, "{split} in {input}");
        assert_eq!(content, expected.content, "{split} in {input}");
        assert_eq!(
            reasoning,
            expected.reasoning_content.as_deref().unwrap_or_default()
        );
    }
    expected
}

#[test]
fn malformed_fields_never_create_calls_at_any_split() {
    for bad in [
        "[TOOL_CALLS]f",
        "[TOOL_CALLS]f{}",
        "[TOOL_CALLS][ARGS]{}",
        "[TOOL_CALLS]  [ARGS]{}",
        "[TOOL_CALLS]f[ARGS]",
        "[TOOL_CALLS]f[ARGS]  ",
        "[TOOL_CALLS]f[ARGS]null",
        "[TOOL_CALLS]f[ARGS][]",
        "[TOOL_CALLS]f[ARGS]{invalid}",
        "[TOOL_CALLS]f[ARGS]{}{}",
        "[TOOL_CALLS]f[ARGS]{} trailing prose",
        "[TOOL_CALLS]f[ARGS]{\"x\":\"unfinished [TOOL_CALLS]g[ARGS]{}",
        "[TOOL_CALLS]f[ARGS][ARGS]{}",
    ] {
        let parsed = every_split(ChatOutputParser::new(true), bad, "stop");
        assert_eq!(parsed.content, bad);
        assert!(parsed.tool_calls.is_empty());
    }
    let mixed = every_split(
        ChatOutputParser::new(true),
        "[TOOL_CALLS]f[TOOL_CALLS]g[ARGS]{}",
        "stop",
    );
    assert_eq!(mixed.content, "[TOOL_CALLS]f");
    assert_eq!(mixed.tool_calls.len(), 1);
    assert_eq!(mixed.tool_calls[0].name, "g");
    let partial = every_split(
        ChatOutputParser::new(true),
        "[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{\"x\":",
        "length",
    );
    assert_eq!(partial.tool_calls.len(), 1);
    assert_eq!(partial.finish_reason, "length");
    assert_eq!(partial.content, "[TOOL_CALLS]g[ARGS]{\"x\":");
}

#[test]
fn reasoning_parallel_calls_and_literal_examples_at_every_split() {
    let call = "[TOOL_CALLS]f[ARGS]{}";
    for (input, reasoning, content) in [
        (
            format!("[THINK]a[/THINK]answer[THINK]{call}[/THINK]"),
            format!("a{call}"),
            "answer",
        ),
        (format!("\n[THINK]{call}[/THINK]"), call.to_owned(), "\n"),
        (
            format!("[THINK]a[/THINK] [THINK]{call}[/THINK]ok"),
            format!("a{call}"),
            " ok",
        ),
        (
            format!("[THINK]a[THINK]b[/THINK]{call}"),
            format!("ab{call}"),
            "",
        ),
    ] {
        let parsed = every_split(ChatOutputParser::new(true), &input, "stop");
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(parsed.reasoning_content, Some(reasoning));
        assert_eq!(parsed.content, content);
    }
    for example in [
        format!("Use {call} for a call"),
        format!("{call} is an example, as is {call}"),
        format!("[TOOL_CALLS]f[ARGS]{{\"example\": {call}"),
        format!("[TOOL_CALLS] starts a call, for example {call}"),
        format!("```text\n{call}\n```"),
        format!("Example: [THINK]x[/THINK] {call}"),
        format!("{{\"example\":\"{call}\"}}"),
    ] {
        let parsed = every_split(ChatOutputParser::new(true), &example, "stop");
        assert_eq!(parsed.content, example);
        assert!(parsed.tool_calls.is_empty());
    }
    assert_eq!(
        every_split(ChatOutputParser::new(false), call, "stop").content,
        call
    );
    let args = r#"{"a":["é\"[TOOL_CALLS]f[ARGS]{}",{"b":"[THINK]"}]}"#;
    let input = format!("[THINK]x[/THINK][TOOL_CALLS]g[ARGS]{args}{call}");
    let parsed = every_split(ChatOutputParser::new(true), &input, "stop");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].arguments, args);
    assert_ne!(parsed.tool_calls[0].id, parsed.tool_calls[1].id);
}

#[test]
fn only_offered_objects_satisfy_policy_at_every_split() {
    let mut kwargs = kwargs_with_tools(vec![simple_tool("f")]);
    for choice in [
        ToolChoice::Auto,
        ToolChoice::Required,
        ToolChoice::Named("f".into()),
    ] {
        kwargs.tool_choice = choice;
        for bad in [
            "[TOOL_CALLS]g[ARGS][]",
            "[TOOL_CALLS]g[ARGS]{}",
            "[TOOL_CALLS]f[ARGS][]",
            "[TOOL_CALLS][ARGS]{}",
        ] {
            let mut parsed = every_split(parser_for_kwargs(true, &kwargs), bad, "stop");
            assert!(parsed.tool_calls.is_empty());
            assert_eq!(parsed.content, bad);
            assert_eq!(
                constrain_parsed_tools(&mut parsed, &kwargs).is_ok(),
                kwargs.tool_choice == ToolChoice::Auto
            );
        }
        for input in ["[TOOL_CALLS]f[ARGS]{", "Sure.\n[TOOL_CALLS]f[ARGS]{"] {
            let mut partial = every_split(parser_for_kwargs(true, &kwargs), input, "length");
            constrain_parsed_tools(&mut partial, &kwargs).unwrap();
            assert_eq!(partial.finish_reason, "length");
            assert_eq!(partial.content, input);
            assert!(partial.tool_calls.is_empty());
        }
        let mut forged = parse_chat_output("[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{}", true);
        forged.tool_calls[0].arguments = "[]".into();
        assert_eq!(
            constrain_parsed_tools(&mut forged, &kwargs).is_ok(),
            kwargs.tool_choice == ToolChoice::Auto
        );
        assert!(forged.tool_calls.is_empty());
    }
}

#[tokio::test]
async fn invalid_tools_choices_budgets_and_effort_fail_before_streaming() {
    let (model, client) = start("validation");
    for extra in [
        json!({"tools":[null],"tool_choice":"required"}),
        json!({"tools":[{"type":"function","function":{}}]}),
        json!({"tools":[simple_tool(" ")]}),
        json!({"tools":[simple_tool("f"),simple_tool("f")]}),
        json!({"tools":[{"type":"function","function":{"name":"f","description":42}}]}),
        json!({"tools":[{"type":"function","function":{"name":"f","parameters":[]}}]}),
        json!({"tools":[{"type":"function","function":{"name":"f","parameters":"bad"}}]}),
        json!({"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"array"}}}]}),
        json!({"tools":[{"type":"custom","function":{"name":"f"}}]}),
        json!({"tool_choice":{"type":"custom","function":{"name":"f"}}}),
        json!({"tool_choice":"required","max_tokens":0}),
        json!({"tool_choice":simple_tool("f"),"max_completion_tokens":0}),
        json!({"chat_template_kwargs":{"reasoning_effort":42}}),
        json!({"reasoning_effort":false}),
        json!({"chat_template_kwargs":{"reasoning_effort":"unknown","enable_thinking":false}}),
    ] {
        let mut body = json!({"messages":[{"role":"user","content":"hi"}],
            "tools":[simple_tool("f")],"max_tokens":1,"stream":true});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, err) = client.post_status(CHAT, &body).await;
        assert_eq!(status, 400, "{body}");
        assert_eq!(err["error"]["type"], "invalid_request_error");
        if extra.get("chat_template_kwargs").is_some() || extra.get("reasoning_effort").is_some() {
            assert!(err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("reasoning_effort"));
        }
    }
    let error = map_reasoning_effort("unknown").unwrap_err().to_string();
    for value in [
        "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
    ] {
        assert!(error.contains(value));
    }
    let _ = std::fs::remove_file(model);
}

#[test]
fn hermes_history_with_multiple_tool_rounds_and_parallel_results() {
    let messages = parse_messages(&json!([
        {"role":"system","content":"Be brief."},
        {"role":"user","content":"Check the files."},
        {"role":"assistant","content":"Let me check.","reasoning_content":"plan","tool_calls":[
            {"id":"call_a","type":"function","function":{"name":"terminal","arguments":"{\"command\":\"ls\"}"}},
            {"id":"call_b","type":"function","function":{"name":"terminal","arguments":"{\"command\":\"pwd\"}"}}
        ]},
        {"role":"tool","tool_call_id":"call_b","name":"terminal","content":"/tmp"},
        {"role":"tool","tool_call_id":"call_a","name":"terminal","content":"notes"},
        {"role":"assistant","content":null,"tool_calls":[
            {"id":"call_c","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"notes\"}"}}
        ]},
        {"role":"tool","tool_call_id":"call_c","name":"read_file","content":"done"},
        {"role":"assistant","content":"All done."},
        {"role":"user","content":"What next?"}
    ])).unwrap();
    let kwargs = kwargs_with_tools(vec![terminal_tool(), simple_tool("read_file")]);
    let path = temp_model("hermes-history");
    let model = redpyre_core::LoadedModel::load(&path).unwrap();
    let tok = &model.tokenizer;
    let ids = encode_nemochonk_chat(tok, &messages, &kwargs).unwrap();
    for prompt in [
        render_nemochonk_chat(&messages, &kwargs, "</s>").unwrap(),
        tok.decode_with_specials(&ids, true),
    ] {
        assert!(prompt.contains("[THINK]plan[/THINK]Let me check.[TOOL_CALLS]terminal"));
        assert!(
            prompt.contains("[TOOL_RESULTS]notes[/TOOL_RESULTS][TOOL_RESULTS]/tmp[/TOOL_RESULTS]")
        );
        assert!(prompt.contains("[TOOL_RESULTS]done[/TOOL_RESULTS]All done."));
        assert_eq!(prompt.matches("[TOOL_RESULTS]").count(), 3);
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn tool_results_must_match_the_preceding_assistant_calls_once() {
    let call = json!({"id":"a","type":"function","function":{"name":"f","arguments":"{}"}});
    let assistant = json!({"role":"assistant","tool_calls":[call]});
    let result = json!({"role":"tool","tool_call_id":"a","content":"ok"});
    for messages in [
        json!([result]),
        json!([assistant,{"role":"tool","content":"missing id"}]),
        json!([assistant,{"role":"tool","tool_call_id":"b"}]),
        json!([assistant, result, result]),
        json!([assistant,result,{"role":"user","content":"next"},result]),
        json!([{"role":"assistant","tool_calls":[call,call]},result]),
        json!([{"role":"assistant","tool_calls":[{"function":{"name":"f"}}]},result]),
        json!([{"role":"assistant","tool_calls":[call,{"id":"b","function":{"name":"g"}}]},result]),
    ] {
        assert!(parse_messages(&messages).is_err(), "{messages}");
    }
}

#[tokio::test]
async fn plain_chat_restores_part_spacing_and_ignores_effort_but_rejects_forced_calls() {
    use redpyre_core::fixture::{write_tiny_gguf, TinySpec};
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("plain.gguf");
    write_tiny_gguf(&model, &TinySpec::dense()).unwrap();
    let client = Client::new(cfg(model));
    let messages =
        json!([{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]);
    assert_eq!(
        redpyre_core::chat::render_plain_chat(&parse_messages(&messages).unwrap()),
        "user: a\n\nb"
    );
    let mut body = json!({"messages":[{"role":"user","content":"hello"}],
        "reasoning_effort":"unknown","chat_template_kwargs":{"reasoning_effort":42},"max_tokens":1});
    assert_eq!(
        client.post_json(CHAT, &body).await["object"],
        "chat.completion"
    );
    body["tools"] = json!([simple_tool("f")]);
    for choice in [json!("required"), simple_tool("f")] {
        body["tool_choice"] = choice;
        assert_eq!(client.post_status(CHAT, &body).await.0, 400);
    }
}
