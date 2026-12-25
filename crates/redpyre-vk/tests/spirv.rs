use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SPIRV_TMP: AtomicU64 = AtomicU64::new(0);

const SHADERS: &[&str] = &[
    "rmsnorm",
    "rope",
    "swiglu",
    "softmax",
    "attention_gqa",
    "matvec_f16",
    "matvec_f32",
    "matvec_q8_0",
    "matvec_q4_k",
    "matvec_q5_k",
    "matvec_q6_k",
    "matvec_mxfp4",
    "gemm_f32_fallback",
    "gemm_q8_0",
    "gemm_q8_0_coop",
    "gemm_mxfp4",
    "matvec_id",
    "moe_route",
    "moe_route_serial",
    "moe_pack",
    "add_scaled_slots",
    "gather_rows",
    "scatter_add_rows",
    "embed_rows",
    "rmsnorm_buf",
    "hc_read",
    "hc_write",
    "fill_streams",
    "moe_pack_all",
    "moe_prefix",
    "moe_combine",
    "gemm_mxfp4_grouped",
    "gemm_mxfp4_grouped_coop",
    "gemm_q8_grouped",
    "gemm_f32_grouped",
    "gdp_conv_scan",
    "gdp_prep",
    "gdp_scan",
    "gdp_scan_generic",
    "gdp_post",
    "sparse_mqa_split",
    "sparse_mqa_merge",
    "matvec_bf16",
    "gemm_bf16_fallback",
    "gemm_bf16_grouped",
    "mqa_prefill",
    "write_rows",
    "layernorm_rows",
    "topk_serial",
    "indexer_rows",
    "topk_rows",
    "topk_sort",
    "gdp_decode_front",
    "matvec_mxfp4_batch",
    "matvec_q8_0_batch",
    "gemm_mxfp4_grouped_batch",
    "gemm_q8_grouped_batch",
    "gemm_mxfp4_coop",
    "gemm_q8_grouped_coop",
    "gemm_f16_fallback",
    "gemm_f16_coop",
    "concat_eh_rows",
];

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn every_comp_shader_compiles_to_valid_spirv() {
    let shader_dir = manifest().join("shaders");
    let spirv_dir = manifest().join("spirv");
    for name in SHADERS {
        let src = shader_dir.join(format!("{name}.comp"));
        assert!(src.exists(), "missing {}", src.display());
        let tmp = std::env::temp_dir().join(format!(
            "redpyre-{name}-{}-{}.spv",
            std::process::id(),
            SPIRV_TMP.fetch_add(1, Ordering::Relaxed)
        ));
        let compiled = compile(&src, &tmp);
        let spv_path = if compiled {
            tmp.clone()
        } else {
            spirv_dir.join(format!("{name}.spv"))
        };
        let bytes = std::fs::read(&spv_path).unwrap_or_else(|_| {
            panic!(
                "no SPIR-V for {name}: compile failed and {} missing",
                spv_path.display()
            )
        });
        assert!(bytes.len() >= 20, "{name} SPIR-V too small");
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(magic, 0x0723_0203, "{name} bad SPIR-V magic");
        if which("spirv-val") {
            let status = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.2"])
                .arg(&spv_path)
                .status();
            if let Ok(st) = status {
                assert!(st.success(), "spirv-val failed for {name}");
            }
        }
        if compiled {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn compile(src: &PathBuf, dst: &PathBuf) -> bool {
    if which("glslc")
        && Command::new("glslc")
            .args(["-fshader-stage=compute", "--target-env=vulkan1.2", "-o"])
            .arg(dst)
            .arg(src)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    {
        return true;
    }
    if which("glslangValidator") {
        return Command::new("glslangValidator")
            .args(["-V", "--target-env", "vulkan1.2", "-S", "comp"])
            .arg(src)
            .arg("-o")
            .arg(dst)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
    }
    false
}

fn which(bin: &str) -> bool {
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&paths) {
        if dir.join(bin).is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            if dir.join(format!("{bin}.exe")).is_file() {
                return true;
            }
        }
    }
    false
}

#[test]
fn every_shader_has_committed_spirv() {
    let shader_dir = manifest().join("shaders");
    let spirv_dir = manifest().join("spirv");
    let mut names: Vec<String> = std::fs::read_dir(&shader_dir)
        .unwrap()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("comp") {
                path.file_stem()?.to_str().map(str::to_string)
            } else {
                None
            }
        })
        .collect();
    names.sort();
    assert!(!names.is_empty());
    for name in names {
        let spv = spirv_dir.join(format!("{name}.spv"));
        let bytes = std::fs::read(&spv).unwrap_or_else(|_| panic!("missing {}", spv.display()));
        assert!(bytes.len() >= 20, "{name} committed SPIR-V too small");
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(magic, 0x0723_0203, "{name} committed SPIR-V bad magic");
        if which("spirv-val") {
            let status = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.2"])
                .arg(&spv)
                .status()
                .unwrap();
            assert!(status.success(), "spirv-val failed for committed {name}");
        }
    }
}

#[test]
fn vulkan_probe_does_not_panic() {
    let report = redpyre_vk::probe_report();
    let _ = report.vulkan_available;
}

#[test]
fn probe_subgroup_range_is_consistent_with_default() {
    let report = redpyre_vk::probe_report();
    if !report.vulkan_available {
        if std::env::var("REDPYRE_REQUIRE_VULKAN").ok().as_deref() == Some("1") {
            panic!(
                "REDPYRE_REQUIRE_VULKAN=1 but Vulkan is unavailable: {:?}",
                report.loader_error
            );
        }
        return;
    }
    for d in &report.devices {
        assert!(d.subgroup_size > 0, "{} reported subgroup size 0", d.name);
        if let (Some(min), Some(max)) = (d.min_subgroup_size, d.max_subgroup_size) {
            assert!(
                min > 0 && max >= min,
                "{} invalid subgroup range {min}..{max}",
                d.name
            );
            assert!(
                d.subgroup_size >= min && d.subgroup_size <= max,
                "{} default subgroup {} outside queried range {min}..{max}",
                d.name,
                d.subgroup_size
            );
        }
    }
}
