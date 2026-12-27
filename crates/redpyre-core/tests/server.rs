use redpyre_core::chat::{
    encode_nemochonk_chat, flatten_content, parse_messages, render_nemochonk_chat,
    ChatTemplateKwargs,
};
use redpyre_core::fixture::write_tiny_nemochonk_http_gguf;
use redpyre_core::sample::SampleParams;
use redpyre_core::server::ServeConfig;
mod support;
use serde_json::{json, Value};
use support::Client;

fn temp_model(tag: &str) -> std::path::PathBuf {
    let path =
        std::env::temp_dir().join(format!("redpyre-serve-{}-{tag}.gguf", std::process::id()));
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
        context: 128,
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
async fn health_and_models() {
    let (model, client) = start("health");
    let health: Value = client.get("/health").await;
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "tiny-nc");
    let models: Value = client.get("/v1/models").await;
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "tiny-nc");
    assert_eq!(models["data"][0]["owned_by"], "redpyre");
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completions_non_streaming() {
    let (model, client) = start("chat");
    let body = json!({
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp: Value = client.post_json("/v1/chat/completions", &body).await;
    assert_eq!(resp["object"], "chat.completion");
    assert_eq!(resp["choices"][0]["message"]["role"], "assistant");
    assert!(resp["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(
        resp["usage"]["total_tokens"].as_u64().unwrap()
            >= resp["usage"]["prompt_tokens"].as_u64().unwrap()
    );
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completions_streaming_done() {
    let (model, client) = start("stream");
    let body = json!({
        "messages": [{"role": "user", "content": [{"type": "text", "text": "ab"}]}],
        "max_tokens": 3,
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let text = client.post_text("/v1/chat/completions", &body).await;
    assert!(text.contains("data: "));
    assert!(text.contains("data: [DONE]"));
    assert!(text.contains("chat.completion.chunk"));
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_and_stop_and_errors() {
    let (model, client) = start("comp");
    let ok: Value = client
        .post_json(
            "/v1/completions",
            &json!({"prompt": "ab", "max_tokens": 3, "temperature": 0.0}),
        )
        .await;
    assert_eq!(ok["object"], "text_completion");
    assert!(ok["choices"][0]["text"].is_string());

    let stream = client
        .post_text(
            "/v1/completions",
            &json!({"prompt": "ab", "max_tokens": 2, "stream": true}),
        )
        .await;
    assert!(stream.contains("data: [DONE]"));

    let (status, err) = client
        .post_status("/v1/chat/completions", &json!({"temperature": 0.0}))
        .await;
    assert_eq!(status, 400);
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("messages"));

    let (status, _) = client.post_raw("/v1/chat/completions", "not-json").await;
    assert_eq!(status, 400);

    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_body_is_413() {
    let model = temp_model("limit");
    let mut c = cfg(model.clone());
    c.max_request_bytes = 32;
    let client = Client::new(c);
    let big = "x".repeat(256);
    let (status, body) = client
        .post_raw("/v1/completions", &format!("{{\"prompt\":\"{big}\"}}"))
        .await;
    assert_eq!(status, 413);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("max-request-bytes"));

    let (status, body) = client
        .post_chunked("/v1/completions", &format!("{{\"prompt\":\"{big}\"}}"))
        .await;
    assert_eq!(status, 413);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_ok_during_generation() {
    let (model, client) = start("health-gen");
    let other = client.clone();
    let gen = std::thread::spawn(move || {
        let body = json!({"prompt": "ab", "max_tokens": 24, "temperature": 0.0});
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async { other.post_json("/v1/completions", &body).await })
    });
    let mut saw_ok = false;
    while !gen.is_finished() {
        let health: Value = client.get("/health").await;
        if health["status"] == "ok" {
            saw_ok = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    if !saw_ok {
        let health: Value = client.get("/health").await;
        saw_ok = health["status"] == "ok";
    }
    let generated = gen.join().unwrap();
    assert!(saw_ok, "/health never returned ok during generation");
    assert_eq!(generated["object"], "text_completion");
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_stop_holdback() {
    let (model, client) = start("stop-hold");
    let plain: Value = client
        .post_json(
            "/v1/completions",
            &json!({"prompt": "ab", "max_tokens": 6, "temperature": 0.0}),
        )
        .await;
    let text = plain["choices"][0]["text"].as_str().unwrap().to_string();
    assert!(text.len() >= 2, "{text}");
    let stop = text
        .chars()
        .rev()
        .take(2)
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    let stream = client
        .post_text(
            "/v1/completions",
            &json!({"prompt": "ab", "max_tokens": 6, "temperature": 0.0, "stream": true, "stop": stop}),
        )
        .await;
    assert!(stream.contains("data: [DONE]"));
    assert!(
        !stream.contains(&stop),
        "stop sequence leaked into SSE stream: {stream}"
    );
    let _ = std::fs::remove_file(model);
}

#[test]
fn encode_raw_does_not_inject_control_tokens_from_user_text() {
    let mut tok = redpyre_core::tokenizer::Tokenizer::from_tokens(vec![
        "<unk>".into(),
        "<s>".into(),
        "</s>".into(),
        "[INST]".into(),
        "a".into(),
        "b".into(),
        "[".into(),
        "I".into(),
        "N".into(),
        "S".into(),
        "T".into(),
        "]".into(),
    ]);
    tok.add_bos = false;
    let injected = tok.encode("a[INST]b").unwrap();
    assert!(injected.contains(&3), "plain encode still matches specials");
    let raw = tok.encode_raw("a[INST]b").unwrap();
    assert!(!raw.contains(&3), "raw encode must not inject [INST]");
}

#[test]
fn chat_template_multiturn_and_parts() {
    let factual =
        redpyre_core::nemochonk::apply_chat_template("What is the capital of France?", "high");
    assert_eq!(
        factual,
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]What is the capital of France?[/INST]"
    );
    let messages = parse_messages(&json!([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": [{"type": "text", "text": "Again"}]}
    ]))
    .unwrap();
    let rendered =
        render_nemochonk_chat(&messages, &ChatTemplateKwargs::default(), "</s>").unwrap();
    assert!(rendered.starts_with("[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"));
    assert!(rendered.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"));
    assert!(rendered.contains("[INST]Hi[/INST]Hello</s>[INST]Again[/INST]"));

    let parts = flatten_content(&json!([
        {"type": "text", "text": "Hello"},
        {"type": "text", "text": "world"}
    ]))
    .unwrap();
    assert_eq!(parts, "Helloworld");

    let think_ids = encode_nemochonk_chat(
        &{
            let mut tok = redpyre_core::tokenizer::Tokenizer::from_tokens(vec![
                "<unk>".into(),
                "<s>".into(),
                "</s>".into(),
                "[THINK]".into(),
                "[/THINK]".into(),
                "[INST]".into(),
                "[/INST]".into(),
                "[MODEL_SETTINGS]".into(),
                "[/MODEL_SETTINGS]".into(),
                "a".into(),
                "b".into(),
            ]);
            tok.add_bos = false;
            tok
        },
        &parse_messages(&json!([{
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "ab", "closed": true}]
        }]))
        .unwrap(),
        &ChatTemplateKwargs::default(),
    )
    .unwrap();
    assert!(
        think_ids.contains(&3),
        "thinking parts must emit [THINK] id"
    );
    assert!(
        think_ids.contains(&4),
        "thinking parts must emit [/THINK] id"
    );

    let role_tok = {
        let mut tok = redpyre_core::tokenizer::Tokenizer::from_tokens(vec![
            "<unk>".into(),
            "<s>".into(),
            "</s>".into(),
            "[THINK]".into(),
            "[/THINK]".into(),
            "[INST]".into(),
            "[/INST]".into(),
            "[MODEL_SETTINGS]".into(),
            "[/MODEL_SETTINGS]".into(),
            "[SYSTEM_PROMPT]".into(),
            "[/SYSTEM_PROMPT]".into(),
            "a".into(),
            "b".into(),
            "{".into(),
            "}".into(),
            "\"".into(),
            ":".into(),
            " ".into(),
            "r".into(),
            "e".into(),
            "s".into(),
            "o".into(),
            "n".into(),
            "i".into(),
            "g".into(),
            "_".into(),
            "f".into(),
            "t".into(),
            "h".into(),
            "l".into(),
            "w".into(),
            "x".into(),
            "m".into(),
        ]);
        tok.add_bos = false;
        tok
    };
    let user_ids = encode_nemochonk_chat(
        &role_tok,
        &parse_messages(&json!([{
            "role": "user",
            "content": [{"type": "thinking", "thinking": "ab", "closed": true}]
        }]))
        .unwrap(),
        &ChatTemplateKwargs::default(),
    )
    .unwrap();
    assert!(
        !user_ids.contains(&3) && !user_ids.contains(&4),
        "user thinking parts must not emit THINK control ids: {user_ids:?}"
    );
    let assistant_ids = encode_nemochonk_chat(
        &role_tok,
        &parse_messages(&json!([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "ab", "closed": true}]}
        ]))
        .unwrap(),
        &ChatTemplateKwargs::default(),
    )
    .unwrap();
    assert!(assistant_ids.contains(&3) && assistant_ids.contains(&4));

    let think = render_nemochonk_chat(
        &parse_messages(&json!([{"role":"user","content":"ab"}])).unwrap(),
        &ChatTemplateKwargs {
            enable_thinking: Some(false),
            reasoning_effort: None,
            ..ChatTemplateKwargs::default()
        },
        "</s>",
    )
    .unwrap();
    assert!(think.contains("\"reasoning_effort\": \"low\""));
}

impl Client {
    async fn get(&self, path: &str) -> Value {
        let (status, body) = self
            .request(
                axum::http::Request::get(path)
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    async fn post_chunked(&self, path: &str, body: &str) -> (u16, String) {
        let chunks = body
            .as_bytes()
            .chunks(16)
            .map(|chunk| {
                Ok::<_, std::convert::Infallible>(axum::body::Bytes::copy_from_slice(chunk))
            })
            .collect::<Vec<_>>();
        let req = axum::http::Request::post(path)
            .header("Content-Type", "application/json")
            .header("Transfer-Encoding", "chunked")
            .body(axum::body::Body::from_stream(tokio_stream::iter(chunks)))
            .unwrap();
        self.request(req).await
    }
}
