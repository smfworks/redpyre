use redpyre_core::fixture::{write_tiny_nemochonk_gguf, write_tiny_nemochonk_mtp_gguf};
use redpyre_core::generate::{generate, generate_mtp, GenerateRequest};
use redpyre_core::model::{LoadedModel, Runtime};
use redpyre_core::mtp::{MtpRuntime, MtpWeights};
use redpyre_core::sample::{residual_distribution, sampling_distribution, SampleParams};
use redpyre_core::speculative::SpeculativeEngine;
use redpyre_hal::cpu_backend;

fn temps(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let pid = std::process::id();
    let base = std::env::temp_dir().join(format!("redpyre-mtp-base-{pid}-{tag}.gguf"));
    let mtp = std::env::temp_dir().join(format!("redpyre-mtp-draft-{pid}-{tag}.gguf"));
    write_tiny_nemochonk_gguf(&base).unwrap();
    write_tiny_nemochonk_mtp_gguf(&mtp).unwrap();
    (base, mtp)
}

fn vulkan_or_skip() -> Option<std::sync::Arc<dyn redpyre_hal::ComputeBackend>> {
    match redpyre_core::backend_from_name("vk") {
        Ok(vk) => Some(vk),
        Err(err) => {
            if std::env::var("REDPYRE_REQUIRE_VULKAN").ok().as_deref() == Some("1") {
                panic!("REDPYRE_REQUIRE_VULKAN=1 but Vulkan is unavailable: {err}");
            }
            None
        }
    }
}

#[test]
fn mtp_gguf_loads_nextn_layer_and_shares_embed_shapes() {
    let (base, mtp) = temps("load");
    let model = LoadedModel::load(&base).unwrap();
    let weights = MtpWeights::load(&mtp).unwrap();
    assert_eq!(weights.n_embd, model.config.n_embd);
    assert_eq!(weights.embed.rows, model.embed.rows);
    assert_eq!(weights.lm_head.cols, model.lm_head.cols);
    assert_eq!(weights.eh_proj.cols, weights.n_embd * 2);
    assert_eq!(weights.eh_proj.rows, weights.n_embd);
    let be = cpu_backend();
    let rt = Runtime::new(be.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let bound = MtpRuntime::bind(
        &be,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    assert!(bound.shared_embed());
    assert!(bound.shared_head());
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

#[test]
fn mtp_forward_returns_finite_logits_and_hidden() {
    let (base, mtp) = temps("fwd");
    let be = cpu_backend();
    let mut rt = Runtime::new(be.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let tokens = rt.model.tokenizer.encode("ab").unwrap();
    let logits = rt.prefill(&tokens).unwrap();
    assert_eq!(logits.len(), 128);
    assert!(!rt.last_hidden().is_empty());
    let mut draft = MtpRuntime::bind(
        &be,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    let next = redpyre_core::sample::argmax(&logits);
    let mtp_logits = draft
        .forward(
            be.as_ref(),
            &rt.model,
            rt.embed_handle(),
            rt.lm_head_handle(),
            rt.last_hidden(),
            next,
            true,
        )
        .unwrap();
    assert_eq!(mtp_logits.len(), 128);
    assert!(mtp_logits.iter().all(|v| v.is_finite()));
    assert_eq!(draft.last_hidden().len(), rt.model.config.n_embd);
    assert_eq!(draft.cache_len(), 1);
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

#[test]
fn gdp_and_kv_rollback_matches_serial_decode_for_partial_accept() {
    let (base, _mtp) = temps("rollback");
    let be = cpu_backend();
    let prompt = LoadedModel::load(&base)
        .unwrap()
        .tokenizer
        .encode("ab")
        .unwrap();

    let mut serial = Runtime::new(be.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let mut logits = serial.prefill(&prompt).unwrap();
    let t0 = redpyre_core::sample::argmax(&logits);
    logits = serial.forward_token(t0).unwrap();
    let t1 = redpyre_core::sample::argmax(&logits);
    let _ = serial.forward_token(t1).unwrap();
    serial.snapshot_state().unwrap();
    let serial_len = serial.seq_len();
    let serial_hidden = serial.last_hidden().to_vec();

    let mut spec = Runtime::new(be, LoadedModel::load(&base).unwrap(), 64).unwrap();
    let _ = spec.prefill(&prompt).unwrap();
    spec.snapshot_state().unwrap();
    // Verify a 1+K batch of 3 tokens, then keep only the first 2 (a=1).
    let reject = (t1 + 1) % 128;
    let _ = spec.forward_tokens_trace(&[t0, t1, reject]).unwrap();
    spec.rollback_state().unwrap();
    let replay = spec.forward_tokens_trace(&[t0, t1]).unwrap();
    assert_eq!(spec.seq_len(), serial_len);
    assert_eq!(replay.last().unwrap().1, serial_hidden);

    // Full reject (a=0): only the accepted token is committed.
    spec.rollback_state().unwrap();
    let _ = spec.forward_tokens_trace(&[t0]).unwrap();
    let mut serial0 = Runtime::new(cpu_backend(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let _ = serial0.prefill(&prompt).unwrap();
    let _ = serial0.forward_token(t0).unwrap();
    serial0.snapshot_state().unwrap();
    assert_eq!(spec.seq_len(), serial0.seq_len());
    assert_eq!(spec.last_hidden(), serial0.last_hidden());

    // Checkpoint restore after a 3-token verify must match serial decode of the prefix.
    let mut ckpt = Runtime::new(cpu_backend(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let _ = ckpt.prefill(&prompt).unwrap();
    ckpt.begin_verify_checkpoints(3).unwrap();
    let trace = ckpt.forward_tokens_trace(&[t0, t1, reject]).unwrap();
    ckpt.commit_verify_prefix(1, trace[1].1.clone()).unwrap();
    assert_eq!(ckpt.seq_len(), serial_len);
    assert_eq!(ckpt.last_hidden(), serial_hidden.as_slice());

    let _ = std::fs::remove_file(base);
}

#[test]
fn checkpoint_restore_n_tokens_9_matches_serial_prefix() {
    let (base, _mtp) = temps("ckpt9");
    let prompt = LoadedModel::load(&base)
        .unwrap()
        .tokenizer
        .encode("ab")
        .unwrap();
    let mut serial = Runtime::new(cpu_backend(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let mut logits = serial.prefill(&prompt).unwrap();
    let mut verify = Vec::new();
    for _ in 0..9 {
        let tok = redpyre_core::sample::argmax(&logits);
        verify.push(tok);
        logits = serial.forward_token(tok).unwrap();
    }
    // Keep the first 5 of 9 tokens (slot 4), matching draft_tokens = 8.
    let mut prefix = Runtime::new(cpu_backend(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let _ = prefix.prefill(&prompt).unwrap();
    for &tok in verify.iter().take(5) {
        let _ = prefix.forward_token(tok).unwrap();
    }

    let mut ckpt = Runtime::new(cpu_backend(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let _ = ckpt.prefill(&prompt).unwrap();
    ckpt.begin_verify_checkpoints(9).unwrap();
    let trace = ckpt.forward_tokens_trace(&verify).unwrap();
    ckpt.commit_verify_prefix(4, trace[4].1.clone()).unwrap();
    assert_eq!(ckpt.seq_len(), prefix.seq_len());
    assert_eq!(ckpt.last_hidden(), prefix.last_hidden());

    if let Some(vk) = vulkan_or_skip() {
        let mut serial_vk =
            Runtime::new(vk.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
        let mut logits = serial_vk.prefill(&prompt).unwrap();
        let mut verify_vk = Vec::new();
        for _ in 0..9 {
            let tok = redpyre_core::sample::argmax(&logits);
            verify_vk.push(tok);
            logits = serial_vk.forward_token(tok).unwrap();
        }
        let mut prefix_vk =
            Runtime::new(vk.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
        let _ = prefix_vk.prefill(&prompt).unwrap();
        for &tok in verify_vk.iter().take(5) {
            let _ = prefix_vk.forward_token(tok).unwrap();
        }
        let mut ckpt_vk = Runtime::new(vk, LoadedModel::load(&base).unwrap(), 64).unwrap();
        let _ = ckpt_vk.prefill(&prompt).unwrap();
        ckpt_vk.begin_verify_checkpoints(9).unwrap();
        let trace = ckpt_vk.forward_tokens_trace(&verify_vk).unwrap();
        ckpt_vk.commit_verify_prefix(4, trace[4].1.clone()).unwrap();
        assert_eq!(ckpt_vk.seq_len(), prefix_vk.seq_len());
        for (a, b) in ckpt_vk.last_hidden().iter().zip(prefix_vk.last_hidden()) {
            assert!(
                (a - b).abs() < 2e-3,
                "vk checkpoint hidden mismatch {a} vs {b}"
            );
        }
    }

    let _ = std::fs::remove_file(base);
}

#[test]
fn greedy_mtp_matches_non_mtp_tokens() {
    let (base, mtp) = temps("greedy");
    let req = GenerateRequest {
        prompt: "ab".into(),
        max_tokens: 8,
        sample: SampleParams::greedy(),
    };
    let plain = generate(cpu_backend(), LoadedModel::load(&base).unwrap(), &req).unwrap();
    let spec = generate_mtp(
        cpu_backend(),
        LoadedModel::load(&base).unwrap(),
        &req,
        Some(&mtp),
        2,
    )
    .unwrap();
    assert_eq!(plain.output_ids(), spec.output_ids());
    assert!(spec.mtp.is_some());
    for draft in [1usize, 2, 3] {
        let spec_k = generate_mtp(
            cpu_backend(),
            LoadedModel::load(&base).unwrap(),
            &req,
            Some(&mtp),
            draft,
        )
        .unwrap();
        assert_eq!(plain.output_ids(), spec_k.output_ids(), "draft {draft}");
    }
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

#[test]
fn residual_distribution_is_normalized_and_nonnegative() {
    let p = vec![0.5, 0.3, 0.2];
    let q = vec![0.1, 0.6, 0.3];
    let r = residual_distribution(&p, &q);
    assert!(r.iter().all(|v| *v >= 0.0));
    let s: f32 = r.iter().sum();
    assert!((s - 1.0).abs() < 1e-5);
    assert!(r[0] > r[1]);
}

#[test]
fn greedy_distribution_is_one_hot() {
    let logits = [0.1, 2.0, 0.3];
    let d = sampling_distribution(&logits, &SampleParams::greedy());
    assert_eq!(d, vec![0.0, 1.0, 0.0]);
}

#[test]
fn speculative_engine_cpu_prefill_and_decode() {
    let (base, mtp) = temps("engine");
    let be = cpu_backend();
    let rt = Runtime::new(be.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let draft = MtpRuntime::bind(
        &be,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    let mut engine = SpeculativeEngine::new(rt, Some(draft), 2);
    let tokens = engine.runtime.model.tokenizer.encode("ab").unwrap();
    let logits = engine.prefill(&tokens).unwrap();
    let out = engine
        .decode(logits, 4, SampleParams::greedy(), |_, _| Ok(true))
        .unwrap();
    assert!(!out.is_empty());
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

#[test]
fn vulkan_mtp_forward_if_available() {
    let Some(vk) = vulkan_or_skip() else {
        return;
    };
    let (base, mtp) = temps("vk");
    let mut rt = Runtime::new(vk.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let tokens = rt.model.tokenizer.encode("ab").unwrap();
    let logits = rt.prefill(&tokens).unwrap();
    let mut draft = MtpRuntime::bind(
        &vk,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    let mtp_logits = draft
        .forward(
            vk.as_ref(),
            &rt.model,
            rt.embed_handle(),
            rt.lm_head_handle(),
            rt.last_hidden(),
            redpyre_core::sample::argmax(&logits),
            true,
        )
        .unwrap();
    assert!(mtp_logits.iter().all(|v| v.is_finite()));
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

#[test]
fn mtp_cache_len_stays_aligned_across_acceptance_regimes() {
    let (base, mtp) = temps("align");
    let be = cpu_backend();
    let rt = Runtime::new(be.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let draft = MtpRuntime::bind(
        &be,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    let mut engine = SpeculativeEngine::new(rt, Some(draft), 2);
    let tokens = engine.runtime.model.tokenizer.encode("abcd").unwrap();
    let logits = engine.prefill(&tokens).unwrap();
    assert_eq!(engine.mtp_cache_len(), Some(tokens.len() - 1));
    assert_eq!(engine.runtime.seq_len(), tokens.len());

    let p0 = redpyre_core::sample::argmax(&logits);
    let mut serial = Runtime::new(cpu_backend(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let _ = serial.prefill(&tokens).unwrap();
    let g1 = redpyre_core::sample::argmax(&serial.forward_token(p0).unwrap());
    let g2 = redpyre_core::sample::argmax(&serial.forward_token(g1).unwrap());

    let n = engine
        .verify_forced_drafts(
            p0,
            vec![(g1 + 1) % 128, (g2 + 1) % 128],
            SampleParams::greedy(),
        )
        .unwrap();
    assert_eq!(n, 0, "zero-accept draft");
    assert_eq!(
        engine.mtp_cache_len().unwrap() + 1,
        engine.runtime.seq_len()
    );

    engine.reset().unwrap();
    let logits = engine.prefill(&tokens).unwrap();
    let p0 = redpyre_core::sample::argmax(&logits);
    let n = engine
        .verify_forced_drafts(p0, vec![g1, (g2 + 1) % 128], SampleParams::greedy())
        .unwrap();
    assert_eq!(n, 1, "partial-accept draft");
    assert_eq!(
        engine.mtp_cache_len().unwrap() + 1,
        engine.runtime.seq_len()
    );

    engine.reset().unwrap();
    let logits = engine.prefill(&tokens).unwrap();
    let p0 = redpyre_core::sample::argmax(&logits);
    let n = engine
        .verify_forced_drafts(p0, vec![g1, g2], SampleParams::greedy())
        .unwrap();
    assert_eq!(n, 2, "full-accept draft");
    assert_eq!(
        engine.mtp_cache_len().unwrap() + 1,
        engine.runtime.seq_len()
    );
    // reset() clears stats between regimes; the accepted counts above are the
    // evidence that zero, partial, and full acceptance each occurred.
    assert_eq!(engine.stats.full_accepts, 1);
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

#[test]
fn stochastic_mtp_decode_matches_serial_replay_of_accepted_tokens() {
    let (base, mtp) = temps("stoch");
    let be = cpu_backend();
    let rt = Runtime::new(be.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let draft = MtpRuntime::bind(
        &be,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    let mut engine = SpeculativeEngine::new(rt, Some(draft), 2);
    let tokens = engine.runtime.model.tokenizer.encode("ab").unwrap();
    let logits = engine.prefill(&tokens).unwrap();
    let sample = SampleParams {
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 7,
    };
    let out = engine.decode(logits, 5, sample, |_, _| Ok(true)).unwrap();
    assert!(!out.is_empty());
    let mut serial = Runtime::new(cpu_backend(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let _ = serial.prefill(&tokens).unwrap();
    for (committed, &tok) in (tokens.len()..).zip(out.iter()) {
        if committed >= engine.runtime.seq_len() {
            break;
        }
        let _ = serial.forward_token(tok).unwrap();
    }
    assert_eq!(engine.runtime.seq_len(), serial.seq_len());
    assert_eq!(engine.runtime.last_hidden(), serial.last_hidden());
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

fn prime_parity(backend: std::sync::Arc<dyn redpyre_hal::ComputeBackend>, tag: &str, prompt: &str) {
    let (base, mtp) = temps(tag);
    let mut rt = Runtime::new(backend.clone(), LoadedModel::load(&base).unwrap(), 64).unwrap();
    let tokens = rt.model.tokenizer.encode(prompt).unwrap();
    assert!(!tokens.is_empty(), "prompt produced no tokens");
    let _ = rt.prefill(&tokens).unwrap();
    let n = rt.materialize_batch_hiddens().unwrap();
    assert!(n >= tokens.len());
    let hidden = rt.batch_hidden_buffer().unwrap();
    let mut sequential = MtpRuntime::bind(
        &backend,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    let mut batched = MtpRuntime::bind(
        &backend,
        MtpWeights::load(&mtp).unwrap(),
        &rt.model,
        64,
        rt.embed_handle(),
        rt.lm_head_handle(),
    )
    .unwrap();
    sequential
        .prime_hidden_tokens_sequential(
            backend.as_ref(),
            &rt.model,
            rt.embed_handle(),
            rt.lm_head_handle(),
            hidden,
            &tokens,
        )
        .unwrap();
    batched
        .prime_hidden_tokens(
            backend.as_ref(),
            &rt.model,
            rt.embed_handle(),
            hidden,
            &tokens,
        )
        .unwrap();
    assert_eq!(sequential.cache_len(), tokens.len() - 1);
    assert_eq!(batched.cache_len(), sequential.cache_len());
    let next = tokens[0];
    let seq_logits = sequential
        .forward(
            backend.as_ref(),
            &rt.model,
            rt.embed_handle(),
            rt.lm_head_handle(),
            rt.last_hidden(),
            next,
            true,
        )
        .unwrap();
    let bat_logits = batched
        .forward(
            backend.as_ref(),
            &rt.model,
            rt.embed_handle(),
            rt.lm_head_handle(),
            rt.last_hidden(),
            next,
            true,
        )
        .unwrap();
    let mut max = 0.0f32;
    for (a, b) in seq_logits.iter().zip(bat_logits.iter()) {
        max = max.max((a - b).abs());
    }
    assert!(
        max < 2e-3,
        "{tag} batched MTP prime diverged from sequential: {max}"
    );
    let _ = std::fs::remove_file(base);
    let _ = std::fs::remove_file(mtp);
}

#[test]
fn batched_mtp_prime_matches_sequential_cpu() {
    prime_parity(cpu_backend(), "prime-cpu", "abcdefgh");
}

#[test]
fn batched_mtp_prime_matches_sequential_vulkan() {
    let Some(vk) = vulkan_or_skip() else {
        return;
    };
    prime_parity(vk, "prime-vk", "abcdefgh");
}

#[test]
fn batched_mtp_prime_short_prompts_match_sequential() {
    prime_parity(cpu_backend(), "prime-one", "a");
    prime_parity(cpu_backend(), "prime-two", "ab");
}
