//! OpenAI-compatible HTTP server (`redpyre serve`).

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{to_bytes, Body};
use axum::extract::DefaultBodyLimit;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{Mutex, Semaphore};
use tokio_stream::StreamExt;

use crate::chat::{
    encode_nemochonk_chat, enforce_tool_choice, parse_messages, parse_tool_choice, parse_tools,
    parser_for_kwargs, render_plain_chat, resolve_reasoning_effort, tool_calls_json,
    validate_tool_request, ChatTemplateKwargs, ParsedChatOutput, ToolChoice,
};
use crate::chat_output::{PieceKind, MARKERS};
use crate::config::ArchKind;
use crate::model::{LoadedModel, Runtime};
use crate::mtp::{MtpRuntime, MtpWeights};
use crate::sample::SampleParams;
use crate::speculative::SpeculativeEngine;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub model: PathBuf,
    pub mtp_model: Option<PathBuf>,
    pub mtp_draft_tokens: usize,
    pub host: String,
    pub port: u16,
    pub served_model_name: String,
    pub context: usize,
    pub max_request_bytes: usize,
    pub backend: String,
    pub sample: SampleParams,
}

impl ServeConfig {
    pub fn served_name_from_path(path: &Path) -> String {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("redpyre")
            .to_string()
    }
}

pub(crate) struct Engine {
    spec: SpeculativeEngine,
    served_model_name: String,
    context: usize,
    defaults: SampleParams,
}

#[derive(Clone)]
struct AppState {
    nemochonk: bool,
    engine: Arc<Mutex<Engine>>,
    infer: Arc<Semaphore>,
    served_model_name: String,
    defaults: SampleParams,
    max_request_bytes: usize,
    next_id: Arc<AtomicU64>,
}

pub(crate) fn router(state_engine: Engine, max_request_bytes: usize) -> Router {
    let state = AppState {
        nemochonk: state_engine.spec.runtime.model.config.kind == ArchKind::NemoChonk,
        served_model_name: state_engine.served_model_name.clone(),
        defaults: state_engine.defaults.clone(),
        engine: Arc::new(Mutex::new(state_engine)),
        infer: Arc::new(Semaphore::new(1)),
        max_request_bytes,
        next_id: Arc::new(AtomicU64::new(1)),
    };
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .layer(DefaultBodyLimit::disable())
        .with_state(state)
}

pub(crate) fn load_engine(cfg: &ServeConfig) -> redpyre_hal::Result<Engine> {
    let backend = crate::backend_from_name(&cfg.backend)?;
    let model = LoadedModel::load(&cfg.model)?;
    let ctx = cfg
        .context
        .min(model.config.n_ctx)
        .clamp(1, redpyre_hal::MAX_ATTN_CTX);
    let runtime = Runtime::new(backend.clone(), model, ctx)?;
    let mtp = if let Some(path) = &cfg.mtp_model {
        let weights = MtpWeights::load(path)?;
        Some(MtpRuntime::bind(
            &backend,
            weights,
            &runtime.model,
            ctx,
            runtime.embed_handle(),
            runtime.lm_head_handle(),
        )?)
    } else {
        None
    };
    Ok(Engine {
        spec: SpeculativeEngine::new(runtime, mtp, cfg.mtp_draft_tokens.max(1)),
        served_model_name: cfg.served_model_name.clone(),
        context: ctx,
        defaults: cfg.sample.clone(),
    })
}

/// Build the HTTP application without binding a listener.
pub fn app(cfg: &ServeConfig) -> anyhow_lite::Result<Router> {
    let engine = load_engine(cfg).map_err(|e| anyhow_lite::Error(e.to_string()))?;
    Ok(router(engine, cfg.max_request_bytes))
}

pub async fn serve(cfg: ServeConfig) -> anyhow_lite::Result<()> {
    let app = app(&cfg)?;
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .map_err(|e| anyhow_lite::Error(format!("bind address: {e}")))?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| anyhow_lite::Error(e.to_string()))?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| anyhow_lite::Error(e.to_string()))?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        let mut s = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("SIGTERM handler");
        s.recv().await;
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = term => {},
    }
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "model": state.served_model_name,
    }))
}

async fn models(State(state): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.served_model_name,
            "object": "model",
            "owned_by": "redpyre",
            "created": now_ts(),
        }]
    }))
}

async fn read_json_body(state: &AppState, body: Body) -> Result<axum::body::Bytes, Response> {
    match to_bytes(body, state.max_request_bytes).await {
        Ok(bytes) => Ok(bytes),
        Err(_) => Err(openai_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body exceeds max-request-bytes",
            "invalid_request_error",
        )),
    }
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    messages: Option<Value>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    stop: Option<Value>,
    seed: Option<u64>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    chat_template_kwargs: Option<Value>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    reasoning_effort: Option<Value>,
    parallel_tool_calls: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct CompletionsRequest {
    prompt: Option<Value>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    max_tokens: Option<usize>,
    stop: Option<Value>,
    seed: Option<u64>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

async fn chat_completions(State(state): State<AppState>, body: Body) -> Response {
    let body = match read_json_body(&state, body).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let req: ChatRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &err.to_string(),
                "invalid_request_error",
            )
        }
    };
    let defaults = state.defaults.clone();
    let Some(messages) = req.messages.as_ref() else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "messages is required",
            "invalid_request_error",
        );
    };
    let parsed = match parse_messages(messages) {
        Ok(m) => m,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &e.to_string(),
                "invalid_request_error",
            )
        }
    };
    let kwargs = match parse_kwargs(&req, state.nemochonk) {
        Ok(kwargs) => kwargs,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &e.to_string(),
                "invalid_request_error",
            )
        }
    };
    let tool_kwargs = kwargs.clone();
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|s| s.include_usage)
        .unwrap_or(false);
    run_completion(
        state,
        move |engine| {
            if engine.spec.runtime.model.config.kind == ArchKind::NemoChonk {
                encode_nemochonk_chat(&engine.spec.runtime.model.tokenizer, &parsed, &kwargs)
            } else {
                engine
                    .spec
                    .runtime
                    .model
                    .tokenizer
                    .encode(&render_plain_chat(&parsed))
            }
        },
        sample_from_chat(&req, &defaults),
        req.max_completion_tokens.or(req.max_tokens),
        parse_stop(req.stop.as_ref()),
        stream,
        include_usage,
        true,
        Some(tool_kwargs),
    )
    .await
}

async fn completions(State(state): State<AppState>, body: Body) -> Response {
    let body = match read_json_body(&state, body).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let req: CompletionsRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &err.to_string(),
                "invalid_request_error",
            )
        }
    };
    let defaults = state.defaults.clone();
    let prompt = match req.prompt.as_ref() {
        Some(Value::String(s)) => s.clone(),
        Some(_) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "prompt must be a string",
                "invalid_request_error",
            )
        }
        None => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "prompt is required",
                "invalid_request_error",
            )
        }
    };
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|s| s.include_usage)
        .unwrap_or(false);
    run_completion(
        state,
        move |engine| engine.spec.runtime.model.tokenizer.encode(&prompt),
        sample_from_comp(&req, &defaults),
        req.max_tokens,
        parse_stop(req.stop.as_ref()),
        stream,
        include_usage,
        false,
        None,
    )
    .await
}

fn sample_from_chat(req: &ChatRequest, defaults: &SampleParams) -> SampleParams {
    SampleParams {
        temperature: req.temperature.unwrap_or(defaults.temperature),
        top_k: req.top_k.unwrap_or(defaults.top_k),
        top_p: req.top_p.unwrap_or(defaults.top_p),
        min_p: req.min_p.unwrap_or(defaults.min_p),
        seed: req.seed.unwrap_or(defaults.seed),
    }
}

fn sample_from_comp(req: &CompletionsRequest, defaults: &SampleParams) -> SampleParams {
    SampleParams {
        temperature: req.temperature.unwrap_or(defaults.temperature),
        top_k: req.top_k.unwrap_or(defaults.top_k),
        top_p: req.top_p.unwrap_or(defaults.top_p),
        min_p: req.min_p.unwrap_or(defaults.min_p),
        seed: req.seed.unwrap_or(defaults.seed),
    }
}

fn parse_kwargs(req: &ChatRequest, nemochonk: bool) -> redpyre_hal::Result<ChatTemplateKwargs> {
    use crate::error_map::error_map;

    let mut kwargs = ChatTemplateKwargs {
        tools: parse_tools(req.tools.as_ref())?,
        tool_choice: parse_tool_choice(req.tool_choice.as_ref())?,
        parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
        ..ChatTemplateKwargs::default()
    };
    validate_tool_request(&kwargs)?;
    if matches!(
        kwargs.tool_choice,
        ToolChoice::Required | ToolChoice::Named(_)
    ) {
        if !nemochonk {
            return Err(error_map(
                "this model does not support required or named tool_choice",
            ));
        }
        if req.max_completion_tokens.or(req.max_tokens) == Some(0) {
            return Err(error_map(
                "required or named tool_choice needs a positive token budget",
            ));
        }
    }
    if nemochonk {
        let nested = req.chat_template_kwargs.as_ref();
        kwargs.enable_thinking = nested
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool);
        let effort = |v: &Value| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| error_map("reasoning_effort must be a string"))
        };
        kwargs.reasoning_effort = nested
            .and_then(|v| v.get("reasoning_effort"))
            .map(effort)
            .transpose()?;
        let top = req.reasoning_effort.as_ref().map(effort).transpose()?;
        kwargs.reasoning_effort = Some(resolve_reasoning_effort(top.as_deref(), &kwargs)?);
    }
    Ok(kwargs)
}

fn parse_stop(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str().map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_completion<F>(
    state: AppState,
    prompt_fn: F,
    sample: SampleParams,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
    chat: bool,
    tool_kwargs: Option<ChatTemplateKwargs>,
) -> Response
where
    F: FnOnce(&Engine) -> redpyre_hal::Result<Vec<u32>> + Send + 'static,
{
    let engine = state.engine.clone();
    let permit = state.infer.clone().acquire_owned().await.map_err(|e| {
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &e.to_string(),
            "internal_error",
        )
    });
    let permit = match permit {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let req_id = state.next_id.fetch_add(1, Ordering::Relaxed);
    if stream {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        tokio::task::spawn_blocking(move || {
            let result = {
                let _permit = permit;
                let mut guard = engine.blocking_lock();
                complete_locked(
                    &mut guard,
                    prompt_fn,
                    sample,
                    max_tokens,
                    &stop,
                    chat,
                    tool_kwargs.as_ref(),
                    Some(&tx),
                    req_id,
                )
            };
            match result {
                Ok(usage) => {
                    if include_usage {
                        let chunk = json!({
                            "id": usage.id,
                            "object": if chat { "chat.completion.chunk" } else { "text_completion" },
                            "created": usage.created,
                            "model": usage.model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": usage.prompt_tokens,
                                "completion_tokens": usage.completion_tokens,
                                "total_tokens": usage.prompt_tokens + usage.completion_tokens,
                            }
                        });
                        let _ = tx.send(format!("data: {chunk}\n\n"));
                    }
                    let _ = tx.send("data: [DONE]\n\n".into());
                }
                Err(err) => {
                    let chunk = json!({
                        "error": {"message": err.message, "type": err.kind, "code": err.status.as_u16()}
                    });
                    let _ = tx.send(format!("data: {chunk}\n\n"));
                    let _ = tx.send("data: [DONE]\n\n".into());
                }
            }
        });
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from_stream(
                stream.map(Ok::<_, std::convert::Infallible>),
            ))
            .unwrap();
    }

    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut guard = engine.blocking_lock();
        complete_locked(
            &mut guard,
            prompt_fn,
            sample,
            max_tokens,
            &stop,
            chat,
            tool_kwargs.as_ref(),
            None,
            req_id,
        )
    })
    .await;
    match result {
        Ok(Ok(usage)) => Json(completion_json(&usage, chat)).into_response(),
        Ok(Err(err)) => openai_error(err.status, &err.message, err.kind),
        Err(err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &err.to_string(),
            "internal_error",
        ),
    }
}

struct Usage {
    id: String,
    created: u64,
    model: String,
    text: String,
    parsed: Option<ParsedChatOutput>,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: String,
    mtp: Option<crate::speculative::MtpStats>,
}

struct ApiError {
    status: StatusCode,
    message: String,
    kind: &'static str,
}

#[allow(clippy::too_many_arguments)]
fn complete_locked<F>(
    engine: &mut Engine,
    prompt_fn: F,
    sample: SampleParams,
    max_tokens: Option<usize>,
    stop: &[String],
    chat: bool,
    tool_kwargs: Option<&ChatTemplateKwargs>,
    tx: Option<&tokio::sync::mpsc::UnboundedSender<String>>,
    req_id: u64,
) -> Result<Usage, ApiError>
where
    F: FnOnce(&Engine) -> redpyre_hal::Result<Vec<u32>>,
{
    let mut tokens = prompt_fn(engine).map_err(|e| ApiError {
        status: StatusCode::BAD_REQUEST,
        message: e.to_string(),
        kind: "invalid_request_error",
    })?;
    engine.spec.reset().map_err(internal)?;
    if tokens.is_empty() {
        tokens.push(engine.spec.runtime.model.tokenizer.bos.unwrap_or(0));
    }
    if tokens.len() >= engine.context {
        return Err(ApiError {
            status: StatusCode::BAD_REQUEST,
            message: format!(
                "prompt is {} tokens which exceeds context {}",
                tokens.len(),
                engine.context
            ),
            kind: "invalid_request_error",
        });
    }
    let room = engine.context.saturating_sub(tokens.len());
    let max_tokens = max_tokens.unwrap_or(room).min(room);
    let created = now_ts();
    let prefix = if chat { "chatcmpl" } else { "cmpl" };
    let id = format!("{prefix}-{created}-{req_id}");
    if max_tokens == 0 {
        return Ok(Usage {
            id,
            created,
            model: engine.served_model_name.clone(),
            text: String::new(),
            parsed: None,
            prompt_tokens: tokens.len(),
            completion_tokens: 0,
            finish_reason: "length".into(),
            mtp: None,
        });
    }
    let logits = engine.spec.prefill(&tokens).map_err(internal)?;
    let model = engine.served_model_name.clone();
    if let Some(tx) = tx {
        let role_chunk = if chat {
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
            })
        } else {
            json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": "", "finish_reason": null}]
            })
        };
        let _ = tx.send(format!("data: {role_chunk}\n\n"));
    }
    let mut text = String::new();
    let mut finish = "length".to_string();
    let mut completion_tokens = 0usize;
    let prompt_tokens = tokens.len();
    let stop_ids = engine.spec.runtime.model.tokenizer.stop_ids().to_vec();
    let mut parser = tool_kwargs
        .filter(|_| engine.spec.runtime.model.config.kind == ArchKind::NemoChonk)
        .map(|kwargs| parser_for_kwargs(true, kwargs));
    let hold = stop
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    // Stop strings may cross token boundaries. Keep token metadata until
    // the corresponding bytes are safe to publish, even for non-SSE JSON.
    let mut queue = VecDeque::new();
    let mut emitted = 0;
    let mut flush = |text: &str, queue: &mut VecDeque<(usize, PieceKind)>, last: bool| {
        let safe = if last {
            text.len()
        } else {
            text.len().saturating_sub(hold)
        };
        while let Some(&(end, kind)) = queue.front() {
            if !last && end > safe {
                break;
            }
            queue.pop_front();
            if emitted == text.len() {
                break;
            }
            let slice = &text[emitted..end.min(text.len())];
            if let Some(parser) = &mut parser {
                // A stop string can cut through the middle of a control token.
                let kind = if end > text.len() && matches!(kind, PieceKind::Control) {
                    PieceKind::Text
                } else {
                    kind
                };
                let delta = parser.push_native(slice, kind);
                if let Some(tx) = tx {
                    emit_chat_delta(tx, &id, created, &model, &delta);
                }
            } else if let Some(tx) = tx {
                emit_delta(tx, &id, created, &model, slice, chat);
            }
            emitted = end.min(text.len());
        }
    };
    engine
        .spec
        .decode_with_controls(logits, max_tokens, sample, |tok, piece, control, valid| {
            if tx.is_some_and(|t| t.is_closed()) {
                finish = "stop".into();
                return Ok(false);
            }
            completion_tokens += 1;
            text.push_str(piece);
            if !piece.is_empty() {
                let kind = if valid {
                    PieceKind::Text
                } else {
                    PieceKind::InvalidUtf8
                };
                let marker = control.filter(|m| MARKERS.contains(m) && piece.ends_with(m));
                if let Some(m) = marker {
                    // An incomplete UTF-8 sequence before a control is text.
                    if piece.len() > m.len() {
                        queue.push_back((text.len() - m.len(), kind));
                    }
                    queue.push_back((text.len(), PieceKind::Control));
                } else {
                    queue.push_back((text.len(), kind));
                }
            }
            if let Some(hit) = stop_hit(&text, stop) {
                text.truncate(hit);
                finish = "stop".into();
                return Ok(false);
            }
            if stop_ids.contains(&tok) {
                finish = "stop".into();
                return Ok(false);
            }
            flush(&text, &mut queue, false);
            Ok(true)
        })
        .map_err(internal)?;
    flush(&text, &mut queue, true);
    let parsed = if let (Some(mut parser), Some(kwargs)) = (parser, tool_kwargs) {
        let partial = finish == "length" && parser.partial_call();
        let mut finished = parser.finish(&finish);
        enforce_tool_choice(&mut finished.parsed, kwargs, partial).map_err(|e| ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: e.to_string(),
            kind: "server_error",
        })?;
        if let Some(tx) = tx {
            emit_chat_delta(tx, &id, created, &model, &finished.delta);
        }
        finish = finished.parsed.finish_reason.clone();
        Some(finished.parsed)
    } else {
        None
    };
    if let Some(tx) = tx {
        let last = if chat {
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
            })
        } else {
            json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": "", "finish_reason": finish}]
            })
        };
        let _ = tx.send(format!("data: {last}\n\n"));
    }
    Ok(Usage {
        id,
        created,
        model,
        text,
        parsed,
        prompt_tokens,
        completion_tokens,
        finish_reason: finish,
        mtp: engine.spec.mtp.as_ref().map(|_| engine.spec.stats.clone()),
    })
}

fn emit_chat_delta(
    tx: &tokio::sync::mpsc::UnboundedSender<String>,
    id: &str,
    created: u64,
    model: &str,
    delta: &crate::chat::ChatDelta,
) {
    if delta.reasoning_content.is_none() && delta.content.is_none() && delta.tool_calls.is_empty() {
        return;
    }
    let mut payload = serde_json::Map::new();
    if let Some(reasoning) = &delta.reasoning_content {
        payload.insert("reasoning_content".into(), json!(reasoning));
    }
    if let Some(content) = &delta.content {
        payload.insert("content".into(), json!(content));
    }
    if !delta.tool_calls.is_empty() {
        let calls: Vec<Value> = delta
            .tool_calls
            .iter()
            .map(|call| {
                let mut function = serde_json::Map::new();
                if let Some(name) = &call.name {
                    function.insert("name".into(), json!(name));
                }
                if let Some(arguments) = &call.arguments {
                    function.insert("arguments".into(), json!(arguments));
                }
                let mut obj = serde_json::Map::new();
                obj.insert("index".into(), json!(call.index));
                if let Some(id) = &call.id {
                    obj.insert("id".into(), json!(id));
                    obj.insert("type".into(), json!("function"));
                }
                obj.insert("function".into(), Value::Object(function));
                Value::Object(obj)
            })
            .collect();
        payload.insert("tool_calls".into(), Value::Array(calls));
    }
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": Value::Object(payload), "finish_reason": null}]
    });
    let _ = tx.send(format!("data: {chunk}\n\n"));
}

fn emit_delta(
    tx: &tokio::sync::mpsc::UnboundedSender<String>,
    id: &str,
    created: u64,
    model: &str,
    piece: &str,
    chat: bool,
) {
    let chunk = if chat {
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
        })
    } else {
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": piece, "finish_reason": null}]
        })
    };
    let _ = tx.send(format!("data: {chunk}\n\n"));
}

fn stop_hit(text: &str, stop: &[String]) -> Option<usize> {
    stop.iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s))
        .min()
}

fn completion_json(usage: &Usage, chat: bool) -> Value {
    let mut v = if chat {
        let mut message = json!({"role": "assistant", "content": usage.text});
        if let Some(parsed) = &usage.parsed {
            message["content"] = if parsed.tool_calls.is_empty() || !parsed.content.is_empty() {
                json!(parsed.content)
            } else {
                Value::Null
            };
            if let Some(reasoning) = &parsed.reasoning_content {
                message["reasoning_content"] = json!(reasoning);
            }
            if !parsed.tool_calls.is_empty() {
                message["tool_calls"] = tool_calls_json(&parsed.tool_calls);
            }
        }
        json!({
            "id": usage.id,
            "object": "chat.completion",
            "created": usage.created,
            "model": usage.model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": usage.finish_reason,
            }],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            }
        })
    } else {
        json!({
            "id": usage.id,
            "object": "text_completion",
            "created": usage.created,
            "model": usage.model,
            "choices": [{
                "index": 0,
                "text": usage.text,
                "finish_reason": usage.finish_reason,
            }],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            }
        })
    };
    if let Some(stats) = &usage.mtp {
        v["timings"] = json!({
            "drafted": stats.drafted,
            "accepted": stats.accepted,
            "acceptance_rate": stats.acceptance_rate(),
            "avg_tokens_per_step": stats.avg_tokens_per_step(),
        });
    }
    v
}

fn openai_error(status: StatusCode, message: &str, kind: &str) -> Response {
    let body = json!({
        "error": {
            "message": message,
            "type": kind,
            "code": status.as_u16(),
        }
    });
    (status, Json(body)).into_response()
}

fn internal(err: redpyre_hal::HalError) -> ApiError {
    ApiError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        message: err.to_string(),
        kind: "internal_error",
    }
}

fn now_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Tiny error helper so the core crate does not need anyhow.
pub mod anyhow_lite {
    #[derive(Debug)]
    pub struct Error(pub String);
    impl std::fmt::Display for Error {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for Error {}
    pub type Result<T> = std::result::Result<T, Error>;
}

/// Bind an ephemeral port and return the chosen address. Used by tests.
pub async fn bind_ephemeral(
    cfg: ServeConfig,
) -> anyhow_lite::Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let app = app(&cfg)?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| anyhow_lite::Error(e.to_string()))?;
    let addr = listener
        .local_addr()
        .map_err(|e| anyhow_lite::Error(e.to_string()))?;
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok((addr, handle))
}
