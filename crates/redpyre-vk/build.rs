use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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
    "gemm_f32",
    "gemm_f32_fallback",
    "causal_conv",
    "causal_conv_shift",
    "gdp_recurrent",
    "hc_read",
    "hc_write",
    "elem",
    "softplus_decay",
    "rmsnorm_buf",
    "layernorm",
    "l2norm_heads",
    "gated_rmsnorm",
    "indexer_scores",
    "topk",
    "sparse_mqa",
    "write_row",
    "moe_route",
    "fill_streams",
    "copy_slice",
    "add_buf",
    "fill_iota",
    "embed_row",
    "fill_zero",
    "add_scaled_slot",
    "scale_buf",
    "silu_buf",
    "mul_buf",
    "matvec_id",
    "pack_heads",
    "embed_rows",
    "gemm_q8_0",
    "gemm_q8_0_coop",
    "gemm_mxfp4",
    "gather_rows",
    "scatter_add_rows",
    "moe_route_serial",
    "moe_pack",
    "add_scaled_slots",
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

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shader_dir = manifest.join("shaders");
    let spirv_dir = manifest.join("spirv");

    for name in SHADERS {
        let src = shader_dir.join(format!("{name}.comp"));
        let pre = spirv_dir.join(format!("{name}.spv"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());
        println!("cargo:rerun-if-changed={}", pre.display());

        let compiler_present = which("glslc") || which("glslangValidator");
        if compile_shader(&src, &dst) {
            continue;
        }
        if compiler_present {
            panic!(
                "shader compiler is installed but failed to compile {}",
                src.display()
            );
        }
        if pre.exists() {
            fs::copy(&pre, &dst).unwrap_or_else(|e| {
                panic!("failed to copy precompiled SPIR-V {}: {e}", pre.display())
            });
            continue;
        }
        panic!(
            "could not compile {} and no precompiled SPIR-V at {}",
            src.display(),
            pre.display()
        );
    }
}

fn compile_shader(src: &Path, dst: &Path) -> bool {
    if !src.exists() {
        return false;
    }
    if try_cmd(
        "glslc",
        &["-fshader-stage=compute", "--target-env=vulkan1.2", "-O"],
        src,
        dst,
    ) {
        return true;
    }
    if try_cmd(
        "glslangValidator",
        &["-V", "--target-env", "vulkan1.2", "-S", "comp"],
        src,
        dst,
    ) {
        return true;
    }
    false
}

fn which(bin: &str) -> bool {
    let Some(paths) = env::var_os("PATH") else {
        return false;
    };
    for dir in env::split_paths(&paths) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{bin}.exe"));
            if exe.is_file() {
                return true;
            }
        }
    }
    false
}

fn try_cmd(bin: &str, args: &[&str], src: &Path, dst: &Path) -> bool {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    if bin == "glslc" {
        cmd.arg("-o").arg(dst).arg(src);
    } else {
        cmd.arg(src).arg("-o").arg(dst);
    }
    matches!(cmd.status(), Ok(status) if status.success() && dst.exists())
}
