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
        /// Optional reference output token ids. Accepts a JSON array
        /// (`[1, 2, 3]`), comma- or space-separated ids (`1, 2, 3`), the
        /// `output_token_ids [...]` line from `run --dump-tokens`, or the full
        /// `run --dump-tokens` stdout. A candidate loop whose 12-gram already
        /// occurs at least 3 times in the reference is reported as not new and
        /// does not fail; every distinct candidate loop is checked. The file is
        /// validated before verification starts.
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
    // Validate the reference file before any model work so errors are deterministic.
    let reference_ids = load_loop_reference(loop_reference_tokens.as_deref())?;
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
        reference_ids.as_deref(),
    )
}

/// Parse reference output token ids separated by commas, whitespace, or
/// brackets. Accepted formats: a JSON array (`[1, 2, 3]`), a comma- or
/// space-separated list (`1, 2, 3` or `1 2 3`), the `output_token_ids [...]`
/// line printed by `run --dump-tokens`, or the full `run --dump-tokens` stdout,
/// from which the `output_token_ids` line is extracted.
fn parse_token_ids(text: &str) -> Result<Vec<u32>> {
    let text = text.trim();
    let body = if let Some(line) = text
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("output_token_ids"))
    {
        line.trim_start_matches("output_token_ids").trim()
    } else {
        text
    };
    let inner = body
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(body);
    if inner.contains('[') || inner.contains(']') {
        anyhow::bail!("invalid reference token list {body:?}: unmatched brackets");
    }
    inner
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .with_context(|| format!("invalid reference token id {s:?}"))
        })
        .collect()
}

/// Load and parse `--loop-reference-tokens` eagerly so a bad path or malformed
/// file fails the same way whether or not the candidate loops.
fn load_loop_reference(path: Option<&std::path::Path>) -> Result<Option<Vec<u32>>> {
    let Some(path) = path else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read loop reference {}", path.display()))?;
    let ids = parse_token_ids(&text)
        .with_context(|| format!("parse loop reference {}", path.display()))?;
    Ok(Some(ids))
}

fn loop_detail(
    hit: &redpyre_core::verify::NgramLoopDetail,
    generated: usize,
    backend: &str,
) -> String {
    use redpyre_core::verify::{LOOP_MIN_REPEATS, LOOP_NGRAM};
    format!(
        "{LOOP_NGRAM}-gram {:?} occurs {} times at output offsets {:?} ({LOOP_MIN_REPEATS} repeats = loop; {generated} greedy tokens, {backend})",
        hit.gram,
        hit.count(),
        hit.positions,
    )
}

fn check_loop_gate(
    model: &std::path::Path,
    prompt: &str,
    backend: &str,
    loop_max_tokens: usize,
    reference: Option<&[u32]>,
) -> Result<()> {
    use redpyre_core::verify::{
        find_all_token_loops, greedy_generated_ids, new_token_loops, LOOP_NGRAM,
    };
    if loop_max_tokens == 0 {
        println!("  {LOOP_NGRAM}-gram loop    skipped (--loop-max-tokens 0)");
        return Ok(());
    }
    let be = backend_from_name(backend)?;
    let decoded = greedy_generated_ids(model.to_str().unwrap_or(""), be, prompt, loop_max_tokens)?;
    if decoded.effective < decoded.requested {
        if decoded.effective == 0 {
            println!("  {LOOP_NGRAM}-gram loop    skipped (no context room left after the prompt)");
            return Ok(());
        }
        println!(
            "  {LOOP_NGRAM}-gram loop    note: clamped to {} tokens ({} requested) to fit the model context",
            decoded.effective, decoded.requested
        );
    }
    let ids = decoded.ids;
    let loops = find_all_token_loops(&ids);
    let Some(first) = loops.first() else {
        println!(
            "  {LOOP_NGRAM}-gram loop    none  ({} greedy tokens, {backend})",
            ids.len()
        );
        return Ok(());
    };
    if let Some(reference_ids) = reference {
        let new = new_token_loops(&loops, reference_ids);
        if new.is_empty() {
            for hit in &loops {
                println!(
                    "  {LOOP_NGRAM}-gram loop    present in reference, not new: {}",
                    loop_detail(hit, ids.len(), backend)
                );
            }
            return Ok(());
        }
        for hit in &new {
            println!(
                "  {LOOP_NGRAM}-gram loop    NEW vs reference: {}",
                loop_detail(hit, ids.len(), backend)
            );
        }
        anyhow::bail!(
            "verification gate: {} new {LOOP_NGRAM}-gram repetition loop(s)",
            new.len()
        );
    }
    println!(
        "  {LOOP_NGRAM}-gram loop    DETECTED: {}",
        loop_detail(first, ids.len(), backend)
    );
    anyhow::bail!("verification gate: {LOOP_NGRAM}-gram repetition loop");
}

#[cfg(test)]
mod verify_loop_cli_tests {
    use super::*;
    use redpyre_core::verify::{find_all_token_loops, new_token_loops};

    #[test]
    fn parse_token_ids_accepts_documented_formats() {
        let want = vec![125u32, 7, 9];
        assert_eq!(parse_token_ids("[125, 7, 9]").unwrap(), want);
        assert_eq!(parse_token_ids("[125,7,9]").unwrap(), want);
        assert_eq!(parse_token_ids("125, 7, 9").unwrap(), want);
        assert_eq!(parse_token_ids("125 7 9\n").unwrap(), want);
        assert_eq!(
            parse_token_ids("output_token_ids [125, 7, 9]").unwrap(),
            want
        );
        assert_eq!(parse_token_ids("[]").unwrap(), Vec::<u32>::new());
        let stdout = "}}}}\n\ninput_token_ids  [1, 97, 98]\noutput_token_ids [125, 7, 9]\n\nprefill   1.0 tok/s\n";
        assert_eq!(parse_token_ids(stdout).unwrap(), want);
    }

    #[test]
    fn parse_token_ids_rejects_malformed_input() {
        assert!(parse_token_ids("x1").is_err());
        assert!(parse_token_ids("[1, 2, -3]").is_err());
        assert!(parse_token_ids("[1, 2").is_err());
        assert!(parse_token_ids("1, 2]").is_err());
        assert!(parse_token_ids("4294967296").is_err());
        assert!(parse_token_ids("output_token_ids [1, two]").is_err());
    }

    #[test]
    fn load_loop_reference_fails_eagerly_on_bad_path_or_content() {
        assert_eq!(load_loop_reference(None).unwrap(), None);
        let missing = std::env::temp_dir().join("redpyre-loop-ref-does-not-exist.txt");
        assert!(load_loop_reference(Some(&missing)).is_err());
        let bad =
            std::env::temp_dir().join(format!("redpyre-loop-ref-bad-{}.txt", std::process::id()));
        std::fs::write(&bad, "1, nope").unwrap();
        assert!(load_loop_reference(Some(&bad)).is_err());
        std::fs::write(&bad, "output_token_ids [1, 2, 3]").unwrap();
        assert_eq!(
            load_loop_reference(Some(&bad)).unwrap(),
            Some(vec![1, 2, 3])
        );
        let _ = std::fs::remove_file(bad);
    }

    fn two_loop_candidate() -> Vec<u32> {
        let mut cand = vec![7; 14];
        cand.extend([500, 501]);
        cand.extend([9; 14]);
        cand
    }

    #[test]
    fn first_loop_in_reference_but_second_new_fails() {
        let loops = find_all_token_loops(&two_loop_candidate());
        assert_eq!(loops.len(), 2);
        let reference = vec![7; 20];
        let new = new_token_loops(&loops, &reference);
        assert_eq!(new.len(), 1);
        assert_eq!(new[0].gram, vec![9; 12]);
    }

    #[test]
    fn all_loops_present_in_reference_passes() {
        let cand = two_loop_candidate();
        let loops = find_all_token_loops(&cand);
        assert!(new_token_loops(&loops, &cand).is_empty());
    }

    #[test]
    fn full_counts_are_reported() {
        let loops = find_all_token_loops(&[7; 20]);
        assert_eq!(loops[0].count(), 9);
        let detail = loop_detail(&loops[0], 20, "cpu");
        assert!(detail.contains("occurs 9 times"), "{detail}");
    }
}
