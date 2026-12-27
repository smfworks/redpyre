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
    let (headers, text) = client
        .post_with_headers("/v1/chat/completions", &body)
        .await;
    assert_eq!(headers["content-type"], "application/json");
    let resp: Value = serde_json::from_str(&text).unwrap();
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
    let (headers, text) = client
        .post_with_headers("/v1/chat/completions", &body)
        .await;
    assert_eq!(headers["content-type"], "text/event-stream");
    assert_eq!(headers["cache-control"], "no-cache");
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

    let (headers, stream) = client
        .post_with_headers(
            "/v1/completions",
            &json!({"prompt": "ab", "max_tokens": 2, "stream": true}),
        )
        .await;
    assert_eq!(headers["content-type"], "text/event-stream");
    assert_eq!(headers["cache-control"], "no-cache");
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

mod loopback {
    use super::{cfg, sse_completion_text, temp_model};
    use redpyre_core::server::bind_ephemeral;
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    fn request(addr: SocketAddr, body: Option<Value>) -> BufReader<TcpStream> {
        let timeout = Duration::from_secs(30);
        let mut socket = TcpStream::connect_timeout(&addr, timeout).unwrap();
        socket.set_read_timeout(Some(timeout)).unwrap();
        socket.set_write_timeout(Some(timeout)).unwrap();
        let (method_path, payload) = match body {
            Some(body) => ("POST /v1/completions", body.to_string()),
            None => ("GET /health", String::new()),
        };
        write!(socket,
            "{method_path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        ).unwrap();

        BufReader::new(socket)
    }

    // Limit decoded bytes so the disconnect case drops the socket during the first event.
    fn read_response(mut reader: impl BufRead, expected_type: &str, limit: usize) -> String {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim_end(), "HTTP/1.1 200 OK");
        let mut content_type = None;
        let mut chunked = false;
        loop {
            line.clear();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            let (name, value) = line.split_once(':').expect("HTTP response header");
            if name.eq_ignore_ascii_case("content-type") {
                content_type = Some(value.trim().to_owned());
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                chunked = value.trim().eq_ignore_ascii_case("chunked");
            }
        }
        assert_eq!(content_type.as_deref(), Some(expected_type));

        let mut bytes = Vec::new();
        if chunked {
            while bytes.len() < limit {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let size =
                    usize::from_str_radix(line.trim().split(';').next().unwrap(), 16).unwrap();
                if size == 0 {
                    break;
                }
                let start = bytes.len();
                bytes.resize(start + size.min(limit - start), 0);
                reader.read_exact(&mut bytes[start..]).unwrap();
                if bytes.len() == limit {
                    break;
                }
                let mut crlf = [0; 2];
                reader.read_exact(&mut crlf).unwrap();
                assert_eq!(&crlf, b"\r\n");
            }
        } else {
            reader.take(limit as u64).read_to_end(&mut bytes).unwrap();
        }
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn reads_sse_across_http_chunks() {
        let response = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Transfer-Encoding: chunked\r\n\r\n\
                         3\r\ndat\r\nb\r\na: [DONE]\n\n\r\n0\r\n\r\n";
        let read = |limit| read_response(&response[..], "text/event-stream", limit);
        assert_eq!(read(5), "data:");
        assert_eq!(read(usize::MAX), "data: [DONE]\n\n");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streaming_and_client_disconnect() {
        let model = temp_model("loopback");
        let (addr, handle) = match bind_ephemeral(cfg(model.clone())).await {
            Ok(server) => server,
            Err(err) if err.kind() == ErrorKind::PermissionDenied => {
                eprintln!("Skipping TCP smoke test because loopback bind was denied: {err}");
                let _ = std::fs::remove_file(model);
                return;
            }
            Err(err) => panic!("failed to start loopback server: {err}"),
        };
        tokio::task::spawn_blocking(move || {
            let json_request = |body| {
                let text = read_response(request(addr, body), "application/json", usize::MAX);
                serde_json::from_str::<Value>(&text).unwrap()
            };
            let stream = |tokens, limit| {
                let body = json!({"prompt": "ab", "max_tokens": tokens, "stream": true});
                read_response(request(addr, Some(body)), "text/event-stream", limit)
            };
            assert_eq!(json_request(None)["status"], "ok");
            let body = stream(6, usize::MAX);
            assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
            assert!(!sse_completion_text(&body).is_empty(), "{body}");

            assert_eq!(stream(64, 5), "data:");
            assert_eq!(json_request(None)["status"], "ok");
            let completion = json_request(Some(json!({"prompt": "ab", "max_tokens": 6})));
            assert_eq!(completion["object"], "text_completion");
            assert!(!completion["choices"][0]["text"]
                .as_str()
                .unwrap()
                .is_empty());
        })
        .await
        .unwrap();
        handle.abort();
        let _ = std::fs::remove_file(model);
    }
}
