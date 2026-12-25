use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use redpyre_core::backend_from_name;
use redpyre_core::generate::GenerateRequest;
use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_core::paths::cache_dir;
use redpyre_core::sample::SampleParams;
use redpyre_core::verify::{verify_gate, verify_model, VerifyThresholds};
use redpyre_vk::probe_report;

const STRIX_HALO_GBS: f64 = 210.0;

#[derive(Parser)]
#[command(
    name = "redpyre",
    version,
    about = "RedPyre — AMD Strix Halo LLM inference engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print GPU/Vulkan/RADV capabilities and Strix Halo memory summary.
    Probe,
    /// Run greedy or sampled generation.
    Run {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value = "cpu")]
        backend: String,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        /// Wrap the prompt in the NemoChonk / Mistral chat template.
        #[arg(long, default_value_t = false)]
        chat: bool,
        /// NemoChonk reasoning effort: low, high, or max.
        #[arg(long, default_value = "high")]
        reasoning_effort: String,
        /// Print input and greedy/sampled output token ids for reference comparison.
        #[arg(long, default_value_t = false)]
        dump_tokens: bool,
        /// Optional NemoChonk MTP / NextN draft GGUF.
        #[arg(long)]
        mtp_model: Option<PathBuf>,
        /// Draft tokens per speculative step when `--mtp-model` is set.
        #[arg(long, default_value_t = 2)]
        mtp_draft_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
    },
    /// Tokenize a prompt and print token ids.
    Tokenize {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = false)]
        chat: bool,
        #[arg(long, default_value = "high")]
        reasoning_effort: String,
    },
    /// Prefill / decode roofline microbenchmark.
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        pp: usize,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Optional NemoChonk MTP / NextN draft GGUF.
        #[arg(long)]
        mtp_model: Option<PathBuf>,
        /// Draft tokens per speculative step when `--mtp-model` is set.
        #[arg(long, default_value_t = 2)]
        mtp_draft_tokens: usize,
    },
    /// OpenAI-compatible HTTP server.
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        mtp_model: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        mtp_draft_tokens: usize,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, alias = "alias")]
        served_model_name: Option<String>,
        #[arg(long, alias = "ctx-size", default_value_t = 32768)]
        context: usize,
        #[arg(long, default_value_t = 64 * 1024 * 1024)]
        max_request_bytes: usize,
        #[arg(long, default_value = "cpu")]
        backend: String,
        #[arg(long = "temp", alias = "temperature", default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Compare backend logits against the CPU reference and check greedy output
    /// for 12-gram repetition loops.
    Verify {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "hello")]
        prompt: String,
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Greedy tokens generated for the 12-gram loop gate (0 disables it).
        #[arg(long, default_value_t = redpyre_core::verify::LOOP_GATE_MAX_TOKENS)]
        loop_max_tokens: usize,
        /// Optional reference output token ids (JSON array or comma/space list,
        /// as printed by `run --dump-tokens`). A loop already present in the
        /// reference is reported but does not fail verification.
        #[arg(long)]
        loop_reference_tokens: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Probe => cmd_probe(),
        Command::Run {
            model,
            prompt,
            max_tokens,
            backend,
            temperature,
            top_k,
            top_p,
            chat,
            reasoning_effort,
            dump_tokens,
            mtp_model,
            mtp_draft_tokens,
            min_p,
        } => cmd_run(
            model,
            prompt,
            max_tokens,
            backend,
            temperature,
            top_k,
            top_p,
            min_p,
            chat,
            reasoning_effort,
            dump_tokens,
            mtp_model,
            mtp_draft_tokens,
        ),
        Command::Tokenize {
            model,
            prompt,
            chat,
            reasoning_effort,
        } => cmd_tokenize(model, prompt, chat, reasoning_effort),
        Command::Bench {
            model,
            pp,
            tg,
            backend,
            mtp_model,
            mtp_draft_tokens,
        } => cmd_bench(model, pp, tg, backend, mtp_model, mtp_draft_tokens),
        Command::Serve {
            model,
            mtp_model,
            mtp_draft_tokens,
            host,
            port,
            served_model_name,
            context,
            max_request_bytes,
            backend,
            temperature,
            top_p,
            top_k,
            min_p,
            seed,
        } => cmd_serve(
            model,
            mtp_model,
            mtp_draft_tokens,
            host,
            port,
            served_model_name,
            context,
            max_request_bytes,
            backend,
            temperature,
            top_p,
            top_k,
            min_p,
            seed,
        ),
        Command::Verify {
            model,
            prompt,
            backend,
            loop_max_tokens,
            loop_reference_tokens,
        } => cmd_verify(
            model,
            prompt,
            backend,
            loop_max_tokens,
            loop_reference_tokens,
        ),
    }
}

fn wave_note(d: &redpyre_vk::probe::DeviceProbe) -> String {
    let default = d.subgroup_size;
    match (d.min_subgroup_size, d.max_subgroup_size) {
        (Some(min), Some(max)) if min <= 32 && max >= 32 && default == 32 => {
            format!("Wave32 (default subgroup {default}; supported range {min}..{max})")
        }
        (Some(min), Some(max)) if min <= 32 && max >= 32 => {
            format!("default subgroup {default}; Wave32 supported via size control ({min}..{max})")
        }
        (Some(min), Some(max)) => {
            format!("default subgroup {default}; supported range {min}..{max}")
        }
        _ if default == 32 => format!("Wave32 (default subgroup {default})"),
        _ => format!("default subgroup {default}"),
    }
}

fn cmd_probe() -> Result<()> {
    let report = probe_report();
    println!("RedPyre probe");
    println!("=============");
    if let Some(err) = &report.loader_error {
        println!("Vulkan: unavailable ({err})");
    } else {
        println!("Vulkan: loader ok, {} device(s)", report.devices.len());
    }
    for (i, d) in report.devices.iter().enumerate() {
        println!();
        println!("Device {i}: {}", d.name);
        println!("  type            {}", d.device_type);
        println!(
            "  vendor/device   0x{:04x}/0x{:04x}",
            d.vendor_id, d.device_id
        );
        println!("  API             {}", d.api_version);
        println!("  subgroup size   {} (default)", d.subgroup_size);
        match (d.min_subgroup_size, d.max_subgroup_size) {
            (Some(min), Some(max)) => {
                println!("  subgroup range  {min}..{max} (size control)");
                if let Some(n) = d.max_compute_workgroup_subgroups {
                    println!("  max subgroups   {n} per compute workgroup");
                }
                if let Some(stages) = &d.required_subgroup_size_stages {
                    println!("  required stages {stages}");
                }
            }
            _ => {
                println!("  subgroup range  (size control properties unavailable)");
            }
        }
        println!("  wave            {}", wave_note(d));
        println!("  subgroup ops    {}", d.subgroup_ops);
        println!("  float16/int8    {}/{}", d.shader_float16, d.shader_int8);
        println!("  coop matrix     {}", d.cooperative_matrix);
        println!("  ext mem host    {}", d.external_memory_host);
        println!("  DL+HV heap      {}", d.device_local_host_visible);
        for h in &d.heaps {
            println!(
                "  heap {}         {:.2} GiB device_local={}",
                h.index,
                h.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                h.device_local
            );
        }
        for m in &d.memory_types {
            println!(
                "  memtype {:>2}     heap={} DL={} HV={} HC={}",
                m.index, m.heap, m.device_local, m.host_visible, m.host_coherent
            );
        }
        if d.coop_shapes.is_empty() {
            if d.cooperative_matrix {
                println!("  coop shapes     (extension present; query returned none)");
            }
        } else {
            println!("  coop shapes:");
            for s in &d.coop_shapes {
                println!(
                    "    {}x{}x{}  A={} B={} C={} R={} scope={}",
                    s.m, s.n, s.k, s.a_type, s.b_type, s.c_type, s.result_type, s.scope
                );
            }
        }
    }
    println!();
    println!("Host / UMA");
    for n in &report.uma_notes {
        println!("  {n}");
    }
    println!("  CPU backend     always available");
    println!("  cache dir       {}", cache_dir().display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    model: PathBuf,
    prompt: String,
    max_tokens: usize,
    backend: String,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    chat: bool,
    reasoning_effort: String,
    dump_tokens: bool,
    mtp_model: Option<PathBuf>,
    mtp_draft_tokens: usize,
) -> Result<()> {
    let be = backend_from_name(&backend).with_context(|| format!("backend {backend}"))?;
    let loaded = LoadedModel::load(&model)?;
    let active = loaded.active_bytes_per_token();
    let prompt = if chat {
        redpyre_core::nemochonk::apply_chat_template(&prompt, &reasoning_effort)
    } else {
        prompt
    };
    let result = redpyre_core::generate::generate_mtp(
        be,
        loaded,
        &GenerateRequest {
            prompt,
            max_tokens,
            sample: SampleParams {
                temperature,
                top_k,
                top_p,
                min_p,
                seed: 1,
            },
        },
        mtp_model.as_deref(),
        if mtp_model.is_some() {
            mtp_draft_tokens
        } else {
            0
        },
    )?;
    // `generate` decodes only the new tokens and keeps control pieces such as [THINK].
    println!("{}", result.text);
    if dump_tokens {
        println!();
        println!("input_token_ids  {:?}", result.input_ids());
        println!("output_token_ids {:?}", result.output_ids());
    }
    println!();
    println!(
        "prefill  {:>8.2} tok/s   ({:.3}s, {} tokens)",
        result.prefill_tok_s, result.prefill_s, result.prompt_tokens
    );
    println!(
        "decode   {:>8.2} tok/s   ({:.3}s)",
        result.decode_tok_s, result.decode_s
    );
    let gbs = result.decode_tok_s * active as f64 / 1e9;
    println!(
        "decode bandwidth  {:.2} GB/s   ({:.1}% of {STRIX_HALO_GBS:.0} GB/s Strix Halo ceiling)",
        gbs,
        100.0 * gbs / STRIX_HALO_GBS
    );
    if let Some(stats) = result.mtp {
        println!(
            "mtp  drafted={} accepted={} acceptance_rate={:.3} avg_tokens_per_step={:.3}",
            stats.drafted,
            stats.accepted,
            stats.acceptance_rate(),
            stats.avg_tokens_per_step()
        );
    }
    Ok(())
}

fn cmd_bench(
    model: PathBuf,
    pp: usize,
    tg: usize,
    backend: String,
    mtp_model: Option<PathBuf>,
    mtp_draft_tokens: usize,
) -> Result<()> {
    let be = backend_from_name(&backend)?;
    let loaded = LoadedModel::load(&model)?;
    let active = loaded.active_bytes_per_token();
    let vocab = loaded.config.n_vocab.max(1);
    let max_seq = pp + tg + 8;
    let prompt: Vec<u32> = (0..pp).map(|i| (i % vocab) as u32).collect();
    if mtp_model.is_none() {
        let mut rt = Runtime::new(be, loaded, max_seq)?;
        let t0 = Instant::now();
        let mut logits = rt.prefill(&prompt)?;
        let pp_s = t0.elapsed().as_secs_f64().max(1e-9);
        let t1 = Instant::now();
        for i in 0..tg {
            let tok = if logits.is_empty() {
                0
            } else {
                redpyre_core::sample::argmax(&logits)
            };
            logits = rt.forward_token(tok.max((i % vocab) as u32) % vocab as u32)?;
        }
        let tg_s = t1.elapsed().as_secs_f64().max(1e-9);
        let pp_toks = pp as f64 / pp_s;
        let tg_toks = tg as f64 / tg_s;
        let gbs = tg_toks * active as f64 / 1e9;
        println!("RedPyre bench");
        println!("  pp {pp} tokens   {pp_toks:.2} tok/s");
        println!("  tg {tg} tokens   {tg_toks:.2} tok/s");
        println!("  active bytes/tok  {active}");
        println!(
            "  effective decode  {gbs:.2} GB/s   ({:.1}% of {STRIX_HALO_GBS:.0} GB/s)",
            100.0 * gbs / STRIX_HALO_GBS
        );
        return Ok(());
    }
    let rt = Runtime::new(be.clone(), loaded, max_seq)?;
    let path = mtp_model.as_ref().unwrap();
    let weights = redpyre_core::mtp::MtpWeights::load(path)?;
    let mtp = redpyre_core::mtp::MtpRuntime::bind(
        &be,
        weights,
        &rt.model,
        max_seq,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )?;
    let mut engine =
        redpyre_core::speculative::SpeculativeEngine::new(rt, Some(mtp), mtp_draft_tokens.max(1));
    let t0 = Instant::now();
    let logits = engine.prefill(&prompt)?;
    let pp_s = t0.elapsed().as_secs_f64().max(1e-9);
    let t1 = Instant::now();
    let generated = engine.decode(logits, tg, SampleParams::greedy(), |_, _| Ok(true))?;
    let tg_s = t1.elapsed().as_secs_f64().max(1e-9);
    let pp_toks = pp as f64 / pp_s;
    let tg_toks = generated.len() as f64 / tg_s;
    let gbs = tg_toks * active as f64 / 1e9;
    println!("RedPyre bench");
    println!("  pp {pp} tokens   {pp_toks:.2} tok/s");
    println!("  tg {} tokens   {tg_toks:.2} tok/s", generated.len());
    println!("  active bytes/tok  {active}");
    println!(
        "  effective decode  {gbs:.2} GB/s   ({:.1}% of {STRIX_HALO_GBS:.0} GB/s)",
        100.0 * gbs / STRIX_HALO_GBS
    );
    let stats = &engine.stats;
    println!(
        "  mtp drafted={} accepted={} acceptance_rate={:.3} avg_tokens_per_step={:.3}",
        stats.drafted,
        stats.accepted,
        stats.acceptance_rate(),
        stats.avg_tokens_per_step()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_serve(
    model: PathBuf,
    mtp_model: Option<PathBuf>,
    mtp_draft_tokens: usize,
    host: String,
    port: u16,
    served_model_name: Option<String>,
    context: usize,
    max_request_bytes: usize,
    backend: String,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    seed: u64,
) -> Result<()> {
    let name = served_model_name
        .unwrap_or_else(|| redpyre_core::server::ServeConfig::served_name_from_path(&model));
    let cfg = redpyre_core::server::ServeConfig {
        model,
        mtp_model,
        mtp_draft_tokens,
        host,
        port,
        served_model_name: name,
        context,
        max_request_bytes,
        backend,
        sample: SampleParams {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
        },
    };
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(redpyre_core::server::serve(cfg))
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    Ok(())
}

fn cmd_tokenize(
    model: PathBuf,
    prompt: String,
    chat: bool,
    reasoning_effort: String,
) -> Result<()> {
    let loaded = LoadedModel::load(&model)?;
    let prompt = if chat {
        redpyre_core::nemochonk::apply_chat_template(&prompt, &reasoning_effort)
    } else {
        prompt
    };
    let ids = loaded.tokenizer.encode(&prompt)?;
    println!("prompt  {prompt}");
    println!("n       {}", ids.len());
    println!("ids     {ids:?}");
    Ok(())
}

fn cmd_verify(
    model: PathBuf,
    prompt: String,
    backend: String,
    loop_max_tokens: usize,
    loop_reference_tokens: Option<PathBuf>,
) -> Result<()> {
    let other = backend_from_name(&backend)?;
    let report = verify_model(model.to_str().unwrap_or(""), other, &prompt)?;
    println!("RedPyre verify");
    println!("  logits          {}", report.n_logits);
    println!("  max abs diff    {:.6e}", report.max_abs_diff);
    println!("  cosine          {:.8}", report.cosine);
    println!("  KL divergence   {:.6e}", report.kl_div);
    println!(
        "  greedy match    {}  (cpu={}, other={})",
        report.greedy_match, report.cpu_token, report.other_token
    );
    if backend != "cpu" {
        verify_gate(&report, VerifyThresholds::cross_backend())
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    } else {
        verify_gate(&report, VerifyThresholds::cpu_self()).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    check_loop_gate(
        &model,
        &prompt,
        &backend,
        loop_max_tokens,
        loop_reference_tokens.as_deref(),
    )
}

/// Parse reference output token ids separated by commas, whitespace, or
/// brackets. A JSON array, or the `output_token_ids [...]` line printed by
/// `run --dump-tokens`, is accepted as-is.
fn parse_token_ids(text: &str) -> Result<Vec<u32>> {
    let text = text.trim();
    let body = text
        .strip_prefix("output_token_ids")
        .map(str::trim)
        .unwrap_or(text);
    body.trim_matches(|c| c == '[' || c == ']')
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .with_context(|| format!("invalid reference token id {s:?}"))
        })
        .collect()
}

/// Number of (possibly overlapping) occurrences of `gram` in `tokens`.
fn ngram_repeats(tokens: &[u32], gram: &[u32]) -> usize {
    if gram.is_empty() || tokens.len() < gram.len() {
        return 0;
    }
    tokens.windows(gram.len()).filter(|w| *w == gram).count()
}

fn check_loop_gate(
    model: &std::path::Path,
    prompt: &str,
    backend: &str,
    loop_max_tokens: usize,
    reference: Option<&std::path::Path>,
) -> Result<()> {
    use redpyre_core::verify::{
        find_token_loop, greedy_generated_ids, LOOP_MIN_REPEATS, LOOP_NGRAM,
    };
    if loop_max_tokens == 0 {
        println!("  {LOOP_NGRAM}-gram loop    skipped (--loop-max-tokens 0)");
        return Ok(());
    }
    let be = backend_from_name(backend)?;
    let ids = greedy_generated_ids(model.to_str().unwrap_or(""), be, prompt, loop_max_tokens)?;
    let Some(hit) = find_token_loop(&ids) else {
        println!(
            "  {LOOP_NGRAM}-gram loop    none  ({} greedy tokens, {backend})",
            ids.len()
        );
        return Ok(());
    };
    let gram = &ids[hit.first()..hit.first() + LOOP_NGRAM];
    let detail = format!(
        "{LOOP_NGRAM}-gram {gram:?} occurs {} times at output offsets {:?} ({LOOP_MIN_REPEATS} repeats = loop; {} greedy tokens, {backend})",
        hit.count(),
        hit.positions,
        ids.len()
    );
    if let Some(path) = reference {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read loop reference {}", path.display()))?;
        let reference_ids = parse_token_ids(&text)?;
        if ngram_repeats(&reference_ids, gram) >= LOOP_MIN_REPEATS {
            println!("  {LOOP_NGRAM}-gram loop    present in reference, not new: {detail}");
            return Ok(());
        }
        println!("  {LOOP_NGRAM}-gram loop    NEW vs reference: {detail}");
        anyhow::bail!("verification gate: new {LOOP_NGRAM}-gram repetition loop");
    }
    println!("  {LOOP_NGRAM}-gram loop    DETECTED: {detail}");
    anyhow::bail!("verification gate: {LOOP_NGRAM}-gram repetition loop");
}
