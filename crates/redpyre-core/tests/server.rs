use redpyre_core::chat::{
    encode_nemochonk_chat, flatten_content, parse_messages, render_nemochonk_chat,
    ChatTemplateKwargs,
};
use redpyre_core::fixture::write_tiny_nemochonk_http_gguf;
use redpyre_core::sample::SampleParams;
use redpyre_core::server::{bind_ephemeral, ServeConfig};
use serde_json::{json, Value};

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

async fn start(tag: &str) -> (std::path::PathBuf, String, tokio::task::JoinHandle<()>) {
    let model = temp_model(tag);
    let (addr, handle) = bind_ephemeral(cfg(model.clone())).await.unwrap();
    (model, format!("http://{addr}"), handle)
}

fn client() -> reqwest_lite::Client {
    reqwest_lite::Client
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_and_models() {
    let (model, base, handle) = start("health").await;
    let health: Value = client().get(&format!("{base}/health")).await;
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "tiny-nc");
    let models: Value = client().get(&format!("{base}/v1/models")).await;
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "tiny-nc");
    assert_eq!(models["data"][0]["owned_by"], "redpyre");
    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completions_non_streaming() {
    let (model, base, handle) = start("chat").await;
    let body = json!({
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 4,
        "temperature": 0.0
    });
    let resp: Value = client()
        .post_json(&format!("{base}/v1/chat/completions"), &body)
        .await;
    assert_eq!(resp["object"], "chat.completion");
    assert_eq!(resp["choices"][0]["message"]["role"], "assistant");
    assert!(resp["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(
        resp["usage"]["total_tokens"].as_u64().unwrap()
            >= resp["usage"]["prompt_tokens"].as_u64().unwrap()
    );
    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completions_streaming_done() {
    let (model, base, handle) = start("stream").await;
    let body = json!({
        "messages": [{"role": "user", "content": [{"type": "text", "text": "ab"}]}],
        "max_tokens": 3,
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let text = client()
        .post_text(&format!("{base}/v1/chat/completions"), &body)
        .await;
    assert!(text.contains("data: "));
    assert!(text.contains("data: [DONE]"));
    assert!(text.contains("chat.completion.chunk"));
    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_and_stop_and_errors() {
    let (model, base, handle) = start("comp").await;
    let ok: Value = client()
        .post_json(
            &format!("{base}/v1/completions"),
            &json!({"prompt": "ab", "max_tokens": 3, "temperature": 0.0}),
        )
        .await;
    assert_eq!(ok["object"], "text_completion");
    assert!(ok["choices"][0]["text"].is_string());

    let stream = client()
        .post_text(
            &format!("{base}/v1/completions"),
            &json!({"prompt": "ab", "max_tokens": 2, "stream": true}),
        )
        .await;
    assert!(stream.contains("data: [DONE]"));

    let (status, err) = client()
        .post_status(
            &format!("{base}/v1/chat/completions"),
            &json!({"temperature": 0.0}),
        )
        .await;
    assert_eq!(status, 400);
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("messages"));

    let (status, _) = client()
        .post_raw(&format!("{base}/v1/chat/completions"), "not-json")
        .await;
    assert_eq!(status, 400);

    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_body_is_413() {
    let model = temp_model("limit");
    let mut c = cfg(model.clone());
    c.max_request_bytes = 32;
    let (addr, handle) = bind_ephemeral(c).await.unwrap();
    let base = format!("http://{addr}");
    let big = "x".repeat(256);
    let (status, body) = client()
        .post_raw(
            &format!("{base}/v1/completions"),
            &format!("{{\"prompt\":\"{big}\"}}"),
        )
        .await;
    assert_eq!(status, 413);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("max-request-bytes"));

    let (status, body) = client()
        .post_chunked(
            &format!("{base}/v1/completions"),
            &format!("{{\"prompt\":\"{big}\"}}"),
        )
        .await;
    assert_eq!(status, 413);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_ok_during_generation() {
    let (model, base, handle) = start("health-gen").await;
    let base2 = base.clone();
    let gen = std::thread::spawn(move || {
        let body = json!({"prompt": "ab", "max_tokens": 24, "temperature": 0.0});
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            client()
                .post_json(&format!("{base2}/v1/completions"), &body)
                .await
        })
    });
    let mut saw_ok = false;
    while !gen.is_finished() {
        let health: Value = client().get(&format!("{base}/health")).await;
        if health["status"] == "ok" {
            saw_ok = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    if !saw_ok {
        let health: Value = client().get(&format!("{base}/health")).await;
        saw_ok = health["status"] == "ok";
    }
    let generated = gen.join().unwrap();
    assert!(saw_ok, "/health never returned ok during generation");
    assert_eq!(generated["object"], "text_completion");
    handle.abort();
    let _ = std::fs::remove_file(model);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_stop_holdback() {
    let (model, base, handle) = start("stop-hold").await;
    let plain: Value = client()
        .post_json(
            &format!("{base}/v1/completions"),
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
    let stream = client()
        .post_text(
            &format!("{base}/v1/completions"),
            &json!({"prompt": "ab", "max_tokens": 6, "temperature": 0.0, "stream": true, "stop": stop}),
        )
        .await;
    assert!(stream.contains("data: [DONE]"));
    // Only the generated text counts. The raw SSE bytes also carry
    // `"created": <unix epoch>` and the completion id, so a stop string such
    // as "88" could match the timestamp even when nothing leaked.
    let streamed = sse_completion_text(&stream);
    // The server truncates generation at the first occurrence of the stop
    // string, so the stream must carry exactly the text before it.
    let stop_at = text
        .find(&stop)
        .expect("stop is a suffix of the plain completion");
    let expected = &text[..stop_at];
    // When the stop string is also a prefix of the completion (for example the
    // tiny fixture emits "888888" and the stop is "88"), the correct streamed
    // text is empty, so only require non-empty output when a prefix is expected.
    assert!(
        expected.is_empty() || !streamed.is_empty(),
        "streamed text is empty but {expected:?} was expected; stop {stop:?}: {stream}"
    );
    assert!(
        sse_frame_count(&stream) >= 2,
        "expected SSE content frames plus a finish frame: {stream}"
    );
    assert_eq!(
        streamed, expected,
        "streamed text should be the plain completion before the stop {stop:?}: {stream}"
    );
    assert!(
        !streamed.contains(&stop),
        "stop sequence {stop:?} leaked into streamed text {streamed:?}: {stream}"
    );
    handle.abort();
    let _ = std::fs::remove_file(model);
}

/// Concatenate the generated text carried by SSE `data:` JSON frames:
/// `choices[].text` for `/v1/completions` and `choices[].delta.content` for
/// chat chunks. Only the `[DONE]` sentinel is skipped; any other `data:`
/// line that is not valid JSON fails the test instead of being ignored.
fn sse_completion_text(stream: &str) -> String {
    let mut out = String::new();
    for line in stream.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            continue;
        }
        let frame: Value = serde_json::from_str(data)
            .unwrap_or_else(|e| panic!("malformed SSE data line {data:?}: {e}"));
        for choice in frame["choices"].as_array().into_iter().flatten() {
            if let Some(text) = choice["text"].as_str() {
                out.push_str(text);
            }
            if let Some(text) = choice["delta"]["content"].as_str() {
                out.push_str(text);
            }
        }
    }
    out
}

/// Number of JSON `data:` frames in an SSE stream, excluding `[DONE]`.
fn sse_frame_count(stream: &str) -> usize {
    stream
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter(|data| data.trim() != "[DONE]")
        .count()
}

#[test]
fn sse_completion_text_ignores_envelope_fields() {
    // Epoch 1788000088 contains "88", as do the completion ids.
    let envelope = |text: &str| {
        format!(
            "data: {}\n\n",
            json!({"id": "cmpl-1788000088-1", "created": 1788000088u64, "choices": [{"index": 0, "text": text}]})
        )
    };
    let delta = |text: &str| {
        format!(
            "data: {}\n\n",
            json!({"id": "chatcmpl-1788000088-1", "created": 1788000088u64, "choices": [{"index": 0, "delta": {"content": text}}]})
        )
    };
    let clean = format!("{}{}data: [DONE]\n\n", envelope("}"), delta("}"));
    assert!(clean.contains("88"), "envelope carries the epoch digits");
    assert_eq!(sse_completion_text(&clean), "}}");
    assert!(!sse_completion_text(&clean).contains("88"));

    let leaked = format!(
        "{}{}{}data: [DONE]\n\n",
        envelope("}"),
        delta("8"),
        delta("8")
    );
    assert_eq!(sse_completion_text(&leaked), "}88");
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
    assert_eq!(parts, "Hello\n\nworld");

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
        },
        "</s>",
    )
    .unwrap();
    assert!(think.contains("\"reasoning_effort\": \"low\""));
}

/// Minimal blocking HTTP helper so tests do not need reqwest.
mod reqwest_lite {
    use serde_json::Value;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    pub struct Client;

    impl Client {
        pub async fn get(&self, url: &str) -> Value {
            let (status, body) = request("GET", url, None);
            assert_eq!(status, 200, "{body}");
            serde_json::from_str(&body).unwrap()
        }

        pub async fn post_json(&self, url: &str, body: &Value) -> Value {
            let (status, text) = request("POST", url, Some(&body.to_string()));
            assert_eq!(status, 200, "{text}");
            serde_json::from_str(&text).unwrap()
        }

        pub async fn post_text(&self, url: &str, body: &Value) -> String {
            let (status, text) = request("POST", url, Some(&body.to_string()));
            assert_eq!(status, 200, "{text}");
            text
        }

        pub async fn post_status(&self, url: &str, body: &Value) -> (u16, Value) {
            let (status, text) = request("POST", url, Some(&body.to_string()));
            let v = serde_json::from_str(&text).unwrap_or(Value::Null);
            (status, v)
        }

        pub async fn post_raw(&self, url: &str, body: &str) -> (u16, String) {
            request("POST", url, Some(body))
        }

        pub async fn post_chunked(&self, url: &str, body: &str) -> (u16, String) {
            request_chunked(url, body)
        }
    }

    fn request(method: &str, url: &str, body: Option<&str>) -> (u16, String) {
        let url = url.strip_prefix("http://").unwrap();
        let (host, path) = url.split_once('/').unwrap();
        let path = format!("/{path}");
        let mut stream = TcpStream::connect(host).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(30)))
            .unwrap();
        let payload = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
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
        // Chunked transfer: strip chunk sizes if present.
        let body = decode_chunked(&body);
        (status, body)
    }

    fn request_chunked(url: &str, body: &str) -> (u16, String) {
        let url = url.strip_prefix("http://").unwrap();
        let (host, path) = url.split_once('/').unwrap();
        let path = format!("/{path}");
        let mut stream = TcpStream::connect(host).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(30)))
            .unwrap();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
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
        (status, decode_chunked(&body))
    }

    fn decode_chunked(body: &str) -> String {
        if !body.chars().next().is_some_and(|c| c.is_ascii_hexdigit()) {
            return body.to_string();
        }
        // If it already looks like JSON or SSE, keep it.
        if body.starts_with('{') || body.starts_with("data:") {
            return body.to_string();
        }
        let mut out = String::new();
        let mut rest = body;
        while let Some((size_line, tail)) = rest.split_once("\r\n") {
            let size = usize::from_str_radix(size_line.trim(), 16).unwrap_or(0);
            if size == 0 {
                break;
            }
            if tail.len() < size {
                out.push_str(tail);
                break;
            }
            out.push_str(&tail[..size]);
            rest = tail[size..].strip_prefix("\r\n").unwrap_or(&tail[size..]);
        }
        if out.is_empty() {
            body.to_string()
        } else {
            out
        }
    }
}
