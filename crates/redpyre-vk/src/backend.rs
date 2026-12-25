//! Vulkan compute backend using host-visible unified memory when available.

use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk::Handle;
use ash::{vk, Device, Entry, Instance};
use redpyre_hal::error::{HalError, Result};
use redpyre_hal::ops::{
    AttentionGqa, BackendInfo, Buffer, ComputeBackend, MatvecKind, RopeKind, RopeParams,
    WeightHandle, MAX_ATTN_CTX,
};

use crate::caps::{cooperative_pipeline_wave32, wave32_control_available, DeviceCaps};
use crate::loader::{create_instance, load_entry};

const SHADER_RMSNORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
const SHADER_ROPE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rope.spv"));
const SHADER_SWIGLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/swiglu.spv"));
const SHADER_SOFTMAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/softmax.spv"));
const SHADER_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention_gqa.spv"));
const SHADER_MV_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_f32.spv"));
const SHADER_MV_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_f16.spv"));
const SHADER_MV_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q8_0.spv"));
const SHADER_MV_Q4K: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q4_k.spv"));
const SHADER_MV_Q5K: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q5_k.spv"));
const SHADER_MV_Q6K: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q6_k.spv"));
const SHADER_MV_MXFP4: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_mxfp4.spv"));
const SHADER_GEMM_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f32.spv"));
const SHADER_GEMM_F32_FALLBACK: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f32_fallback.spv"));
const SHADER_CAUSAL_CONV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/causal_conv.spv"));
const SHADER_CAUSAL_SHIFT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/causal_conv_shift.spv"));
const SHADER_GDP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp_recurrent.spv"));
const SHADER_HC_READ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hc_read.spv"));
const SHADER_HC_WRITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hc_write.spv"));
const SHADER_ELEM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/elem.spv"));
const SHADER_SOFTPLUS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/softplus_decay.spv"));
const SHADER_RMS_BUF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm_buf.spv"));
const SHADER_LAYERNORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/layernorm.spv"));
const SHADER_L2: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/l2norm_heads.spv"));
const SHADER_GATED_RMS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gated_rmsnorm.spv"));
const SHADER_INDEXER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/indexer_scores.spv"));
const SHADER_TOPK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/topk.spv"));
const SHADER_SPARSE_MQA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sparse_mqa.spv"));
const SHADER_WRITE_ROW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/write_row.spv"));
const SHADER_MOE_ROUTE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_route.spv"));
const SHADER_FILL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill_streams.spv"));
const SHADER_COPY_SLICE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/copy_slice.spv"));
const SHADER_ADD_BUF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add_buf.spv"));
const SHADER_FILL_IOTA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill_iota.spv"));
const SHADER_EMBED_ROW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/embed_row.spv"));
const SHADER_FILL_ZERO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill_zero.spv"));
const SHADER_ADD_SLOT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add_scaled_slot.spv"));
const SHADER_SCALE_BUF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scale_buf.spv"));
const SHADER_SILU_BUF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/silu_buf.spv"));
const SHADER_MUL_BUF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mul_buf.spv"));
const SHADER_MATVEC_ID: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_id.spv"));
const SHADER_PACK_HEADS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pack_heads.spv"));
const SHADER_EMBED_ROWS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/embed_rows.spv"));
const SHADER_GEMM_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_q8_0.spv"));
const SHADER_GEMM_MXFP4: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_mxfp4.spv"));
const SHADER_GATHER_ROWS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gather_rows.spv"));
const SHADER_SCATTER_ADD_ROWS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/scatter_add_rows.spv"));
const SHADER_MOE_ROUTE_SERIAL: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/moe_route_serial.spv"));
const SHADER_MOE_PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_pack.spv"));
const SHADER_ADD_SLOTS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add_scaled_slots.spv"));
const SHADER_MOE_PACK_ALL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_pack_all.spv"));
const SHADER_MOE_PREFIX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_prefix.spv"));
const SHADER_MOE_COMBINE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_combine.spv"));
const SHADER_GEMM_MXFP4_G: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_mxfp4_grouped.spv"));
const SHADER_GEMM_MXFP4_G_COOP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_mxfp4_grouped_coop.spv"));
const SHADER_GEMM_Q8_COOP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_q8_0_coop.spv"));
const SHADER_GEMM_Q8_G: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_q8_grouped.spv"));
const SHADER_GEMM_F32_G: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f32_grouped.spv"));
const SHADER_GDP_CONV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp_conv_scan.spv"));
const SHADER_GDP_PREP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp_prep.spv"));
const SHADER_GDP_SCAN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp_scan.spv"));
const SHADER_GDP_SCAN_GENERIC: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gdp_scan_generic.spv"));
const SHADER_SPARSE_MQA_SPLIT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sparse_mqa_split.spv"));
const SHADER_SPARSE_MQA_MERGE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/sparse_mqa_merge.spv"));
const SHADER_MV_BF16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_bf16.spv"));
const SHADER_GEMM_BF16_FALLBACK: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_bf16_fallback.spv"));
const SHADER_GEMM_BF16_G: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_bf16_grouped.spv"));
const SHADER_GDP_POST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdp_post.spv"));
const SHADER_MQA_PREFILL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mqa_prefill.spv"));
const SHADER_INDEXER_ROWS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/indexer_rows.spv"));
const SHADER_TOPK_ROWS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/topk_rows.spv"));
const SHADER_TOPK_SERIAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/topk_serial.spv"));
const SHADER_TOPK_SORT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/topk_sort.spv"));
const SHADER_GDP_DECODE_FRONT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gdp_decode_front.spv"));
const SHADER_MV_MXFP4_BATCH: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matvec_mxfp4_batch.spv"));
const SHADER_MV_Q8_BATCH: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q8_0_batch.spv"));
const SHADER_GEMM_MXFP4_G_BATCH: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_mxfp4_grouped_batch.spv"));
const SHADER_GEMM_Q8_G_BATCH: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_q8_grouped_batch.spv"));
const SHADER_GEMM_MXFP4_COOP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_mxfp4_coop.spv"));
const SHADER_GEMM_Q8_G_COOP: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_q8_grouped_coop.spv"));
const SHADER_GEMM_F16_FALLBACK: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f16_fallback.spv"));
const SHADER_GEMM_F16_COOP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f16_coop.spv"));
const SHADER_CONCAT_EH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/concat_eh_rows.spv"));
const SHADER_WRITE_ROWS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/write_rows.spv"));
const SHADER_LN_ROWS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/layernorm_rows.spv"));

fn as_u32(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| HalError::Shape(format!("{what} {v} exceeds u32")))
}

struct InFlight {
    fence: vk::Fence,
    sets: Vec<(vk::DescriptorSetLayout, vk::DescriptorSet)>,
    dispatches: u32,
}

struct RecordState {
    cmds: [vk::CommandBuffer; 2],
    slot: usize,
    recording: bool,
    pending_sets: Vec<(vk::DescriptorSetLayout, vk::DescriptorSet)>,
    free_sets: HashMap<u64, Vec<vk::DescriptorSet>>,
    dispatches: u32,
    inflight: [Option<InFlight>; 2],
    submit_seq: u64,
    pending_reads: HashSet<u64>,
    pending_writes: HashSet<u64>,
}

impl RecordState {
    fn cmd(&self) -> vk::CommandBuffer {
        self.cmds[self.slot]
    }
}

struct AllocState {
    _entry: Entry,
    instance: Instance,
    device: Device,
    command_pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    pool_max_sets: u32,
    pool_descriptors: u32,
    sets_allocated: AtomicU32,
    descriptors_allocated: AtomicU32,
    live: AtomicUsize,
    cookies: Mutex<HashMap<usize, vk::Buffer>>,
    queue: vk::Queue,
    record: Mutex<RecordState>,
    host_syncs: AtomicU64,
    retired: Mutex<Vec<Box<dyn Buffer>>>,
}

impl AllocState {
    fn flush(&self) -> Result<()> {
        let mut rec = self
            .record
            .lock()
            .map_err(|_| HalError::Message("record mutex poisoned".into()))?;
        let idle = !rec.recording && rec.inflight.iter().all(|slot| slot.is_none());
        let flushed = if idle {
            Ok(())
        } else {
            // A readback or buffer drop waits for every submission still in flight.
            unsafe { self.flush_recorded(&mut rec) }
        };
        // VkBuf::drop locks `record` again. Release it before dropping retired buffers.
        drop(rec);
        flushed?;
        self.drop_retired();
        Ok(())
    }

    fn drop_retired(&self) {
        let drained = self
            .retired
            .lock()
            .map(|mut retired| std::mem::take(&mut *retired))
            .unwrap_or_default();
        drop(drained);
    }

    fn submit_budget(&self) -> Result<()> {
        let mut rec = self
            .record
            .lock()
            .map_err(|_| HalError::Message("record mutex poisoned".into()))?;
        if rec.recording && rec.dispatches >= 512 {
            unsafe { self.submit_async(&mut rec) }?;
        }
        Ok(())
    }

    fn invalidate_sets(&self) {
        if self.flush().is_err() {
            return;
        }
        if let Ok(mut rec) = self.record.lock() {
            rec.free_sets.clear();
            rec.pending_sets.clear();
            for slot in &mut rec.inflight {
                if let Some(flight) = slot.take() {
                    unsafe {
                        self.device.destroy_fence(flight.fence, None);
                    }
                }
            }
            unsafe {
                let _ = self.device.reset_descriptor_pool(
                    self.descriptor_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                );
            }
            self.sets_allocated.store(0, Ordering::SeqCst);
            self.descriptors_allocated.store(0, Ordering::SeqCst);
        }
    }

    unsafe fn submit_async(&self, rec: &mut RecordState) -> Result<()> {
        if !rec.recording {
            return Ok(());
        }
        let slot = rec.slot;
        if !rec.pending_writes.is_empty() || !rec.pending_reads.is_empty() {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            self.device.cmd_pipeline_barrier(
                rec.cmds[slot],
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            rec.pending_reads.clear();
            rec.pending_writes.clear();
        }
        self.device
            .end_command_buffer(rec.cmds[slot])
            .map_err(|e| HalError::Message(format!("end cmd: {e}")))?;
        rec.recording = false;
        let other = 1 - slot;
        if rec.inflight[other].is_some() {
            self.wait_slot(rec, other)?;
        }
        let fence = self
            .device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| HalError::Message(format!("fence: {e}")))?;
        let cmds = [rec.cmds[slot]];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        let submitted = self
            .device
            .queue_submit(self.queue, std::slice::from_ref(&submit), fence)
            .map_err(|e| HalError::Message(format!("submit: {e}")));
        rec.submit_seq += 1;
        if std::env::var_os("REDPYRE_SUBMIT_TRACE").is_some() {
            eprintln!(
                "redpyre submit seq={} dispatches={} queued=1",
                rec.submit_seq, rec.dispatches
            );
        }
        let sets = std::mem::take(&mut rec.pending_sets);
        let dispatches = rec.dispatches;
        rec.dispatches = 0;
        rec.inflight[slot] = Some(InFlight {
            fence,
            sets,
            dispatches,
        });
        rec.slot = other;
        submitted
    }

    unsafe fn wait_slot(&self, rec: &mut RecordState, slot: usize) -> Result<()> {
        let Some(flight) = rec.inflight[slot].take() else {
            return Ok(());
        };
        let started = std::time::Instant::now();
        self.host_syncs.fetch_add(1, Ordering::SeqCst);
        let waited = self
            .device
            .wait_for_fences(&[flight.fence], true, u64::MAX)
            .map_err(|e| HalError::Message(format!("wait fence: {e}")));
        if std::env::var_os("REDPYRE_SUBMIT_TRACE").is_some() {
            eprintln!(
                "redpyre wait dispatches={} wait_ms={:.3}",
                flight.dispatches,
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        self.device.destroy_fence(flight.fence, None);
        if waited.is_ok() {
            for (layout, set) in flight.sets {
                rec.free_sets.entry(layout.as_raw()).or_default().push(set);
            }
        } else {
            rec.free_sets.clear();
        }
        waited
    }

    unsafe fn flush_recorded(&self, rec: &mut RecordState) -> Result<()> {
        if rec.recording {
            self.submit_async(rec)?;
        }
        self.wait_slot(rec, 0)?;
        self.wait_slot(rec, 1)?;
        rec.recording = false;
        Ok(())
    }
}

impl Drop for AllocState {
    fn drop(&mut self) {
        let _ = self.flush();
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub struct VkBuf {
    state: Arc<AllocState>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    ptr: *mut u8,
    n_f32: usize,
}

unsafe impl Send for VkBuf {}
unsafe impl Sync for VkBuf {}

impl Drop for VkBuf {
    fn drop(&mut self) {
        let _ = self.state.flush();
        unsafe {
            if let Ok(mut cookies) = self.state.cookies.lock() {
                cookies.remove(&(self.ptr as usize));
            }
            self.state.device.unmap_memory(self.memory);
            self.state.device.destroy_buffer(self.buffer, None);
            self.state.device.free_memory(self.memory, None);
        }
        self.state.live.fetch_sub(1, Ordering::SeqCst);
        self.state.invalidate_sets();
    }
}

impl Buffer for VkBuf {
    fn len_bytes(&self) -> usize {
        self.size as usize
    }

    fn as_f32_slice(&self) -> Result<Vec<f32>> {
        self.state.flush()?;
        let mut out = vec![0.0f32; self.n_f32];
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr as *const f32, out.as_mut_ptr(), self.n_f32);
        }
        Ok(out)
    }

    fn write_f32(&self, data: &[f32]) -> Result<()> {
        self.state.flush()?;
        if data.len() != self.n_f32 {
            return Err(HalError::Shape(format!(
                "vk write_f32 {} != {}",
                data.len(),
                self.n_f32
            )));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr as *mut f32, self.n_f32);
        }
        Ok(())
    }

    fn cookie(&self) -> usize {
        self.ptr as usize
    }
}

struct Pipelines {
    rmsnorm: Pipe,
    rope: Pipe,
    swiglu: Pipe,
    softmax: Pipe,
    attn: Pipe,
    mv_f32: Pipe,
    mv_bf16: Pipe,
    mv_f16: Pipe,
    mv_q8: Pipe,
    mv_q4k: Pipe,
    mv_q5k: Pipe,
    mv_q6k: Pipe,
    mv_mxfp4: Pipe,
    gemm_f32: Pipe,
    gemm_bf16: Pipe,
    gemm_coop: bool,
    gemm_bf16_coop: bool,
    causal_conv: Pipe,
    causal_shift: Pipe,
    gdp: Pipe,
    hc_read: Pipe,
    gdp_decode_front: Pipe,
    hc_write: Pipe,
    elem: Pipe,
    softplus: Pipe,
    rms_buf: Pipe,
    layernorm: Pipe,
    l2: Pipe,
    gated_rms: Pipe,
    indexer: Pipe,
    topk: Pipe,
    topk_serial: Pipe,
    topk_sort: Option<Pipe>,
    indexer_rows: Pipe,
    topk_rows: Pipe,
    sparse_mqa: Pipe,
    write_row: Pipe,
    moe_route: Option<Pipe>,
    fill: Pipe,
    copy_slice: Pipe,
    add_buf: Pipe,
    fill_iota: Pipe,
    embed_row: Pipe,
    fill_zero: Pipe,
    add_slot: Pipe,
    scale_buf: Pipe,
    silu_buf: Pipe,
    mul_buf: Pipe,
    matvec_id: Pipe,
    pack_heads: Pipe,
    embed_rows: Pipe,
    gemm_q8: Pipe,
    gemm_mxfp4: Pipe,
    gather_rows: Pipe,
    scatter_add_rows: Pipe,
    moe_route_serial: Pipe,
    moe_pack: Pipe,
    add_slots: Pipe,
    moe_pack_all: Pipe,
    moe_prefix: Pipe,
    moe_combine: Pipe,
    gemm_mxfp4_g: Pipe,
    gemm_mxfp4_g_coop: Option<Pipe>,
    gemm_q8_coop: Option<Pipe>,
    decode_wave32: bool,
    gemm_q8_g: Pipe,
    gemm_f32_g: Pipe,
    gemm_bf16_g: Pipe,
    gdp_conv: Pipe,
    gdp_prep: Pipe,
    gdp_scan: Pipe,
    gdp_scan_generic: Pipe,
    gdp_post: Pipe,
    sparse_mqa_split: Pipe,
    sparse_mqa_merge: Pipe,
    mqa_prefill: Pipe,
    write_rows: Pipe,
    ln_rows: Pipe,
    mv_mxfp4_batch: Pipe,
    mv_q8_batch: Pipe,
    gemm_mxfp4_g_batch: Pipe,
    gemm_q8_g_batch: Pipe,
    gemm_mxfp4_coop: Option<Pipe>,
    gemm_q8_g_coop: Option<Pipe>,
    gemm_f16: Pipe,
    gemm_f16_coop: Option<Pipe>,
    concat_eh: Pipe,
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
}

struct WeightGpu {
    buf: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    nbytes: usize,
}

unsafe impl Send for WeightGpu {}
unsafe impl Sync for WeightGpu {}

pub struct VulkanBackend {
    device: Device,
    #[allow(dead_code)]
    queue: vk::Queue,
    #[allow(dead_code)]
    command_pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    memory_type: u32,
    pipelines: Pipelines,
    info: BackendInfo,
    weights: Mutex<HashMap<u64, WeightGpu>>,
    next_weight: AtomicU64,
    alloc: Arc<AllocState>,
    #[allow(dead_code)]
    queue_lock: Mutex<()>,
    max_shared_memory: u32,
    max_workgroup_invocations: u32,
    max_workgroup_x: u32,
    max_workgroup_count_x: u32,
    max_workgroup_count_y: u32,
    gemm_x: Mutex<Option<Box<dyn Buffer>>>,
    gemm_y: Mutex<Option<Box<dyn Buffer>>>,
    gemm_count: Mutex<Option<Box<dyn Buffer>>>,
    moe_counts: Mutex<Option<Box<dyn Buffer>>>,
    moe_offsets: Mutex<Option<Box<dyn Buffer>>>,
    moe_pack_cookie: Mutex<Option<usize>>,
    moe_pack_tokens: Mutex<usize>,
    moe_pack_experts: Mutex<usize>,
    moe_pack_prompt: Mutex<usize>,
    mqa_scores: Mutex<Option<Box<dyn Buffer>>>,
    mqa_indices: Mutex<Option<Box<dyn Buffer>>>,
    topk_taken: Mutex<Option<Box<dyn Buffer>>>,
    mqa_partial: Mutex<Option<Box<dyn Buffer>>>,
}

unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

impl VulkanBackend {
    pub fn new() -> Result<Self> {
        unsafe { Self::init() }
    }

    /// Fence waits performed for a host readback, buffer drop, or pipeline stall.
    /// A flush counts each waited submission once.
    pub fn host_sync_count(&self) -> u64 {
        self.alloc.host_syncs.load(Ordering::SeqCst)
    }

    /// True when decode top-k uses the shared-memory bitonic sort.
    pub fn topk_sort_enabled(&self) -> bool {
        self.pipelines.topk_sort.is_some()
    }

    /// True when packed grouped MXFP4 can dispatch the single-expert cooperative kernel.
    pub fn mxfp4_grouped_coop_enabled(&self) -> bool {
        self.pipelines.gemm_mxfp4_g_coop.is_some()
            && coop_env_allows(std::env::var("REDPYRE_MXFP4_COOP").ok().as_deref())
    }

    /// True when dense Q8_0 GEMM can dispatch the cooperative-matrix kernel.
    pub fn q8_gemm_coop_enabled(&self) -> bool {
        self.pipelines.gemm_q8_coop.is_some()
            && coop_env_allows(std::env::var("REDPYRE_Q8_COOP").ok().as_deref())
    }

    /// True when dense MXFP4 GEMM can dispatch the cooperative-matrix kernel.
    pub fn mxfp4_gemm_coop_enabled(&self) -> bool {
        self.pipelines.gemm_mxfp4_coop.is_some()
            && coop_env_allows(std::env::var("REDPYRE_MXFP4_COOP").ok().as_deref())
    }

    /// True when packed grouped Q8_0 can dispatch the cooperative-matrix kernel.
    pub fn q8_grouped_coop_enabled(&self) -> bool {
        self.pipelines.gemm_q8_g_coop.is_some()
            && coop_env_allows(std::env::var("REDPYRE_Q8_COOP").ok().as_deref())
    }

    /// True when F16 GEMM can dispatch the cooperative-matrix kernel.
    pub fn f16_gemm_coop_enabled(&self) -> bool {
        self.pipelines.gemm_f16_coop.is_some()
            && coop_env_allows(std::env::var("REDPYRE_F16_COOP").ok().as_deref())
    }

    /// True when decode Q8 and MXFP4 matvecs require subgroup size 32.
    pub fn decode_wave32_enabled(&self) -> bool {
        self.pipelines.decode_wave32
    }

    /// BF16 GEMM stays on the F32 fallback so the 1e-4 CPU tolerance holds.
    pub fn bf16_gemm_coop_enabled(&self) -> bool {
        false
    }

    /// True when F32 GEMM dispatches the 16x16x16 cooperative-matrix kernel.
    pub fn f32_gemm_coop_enabled(&self) -> bool {
        self.pipelines.gemm_coop
    }

    pub fn reset_host_sync_count(&self) {
        self.alloc.host_syncs.store(0, Ordering::SeqCst);
    }

    unsafe fn init() -> Result<Self> {
        let entry = load_entry().map_err(|e| HalError::Unavailable {
            backend: "vk".into(),
            reason: e,
        })?;
        let instance = create_instance(&entry, c"redpyre").map_err(|e| HalError::Unavailable {
            backend: "vk".into(),
            reason: e,
        })?;

        let pdevs = instance
            .enumerate_physical_devices()
            .map_err(|e| HalError::Message(format!("enumerate devices: {e}")))?;
        if pdevs.is_empty() {
            instance.destroy_instance(None);
            return Err(HalError::Unavailable {
                backend: "vk".into(),
                reason: "no Vulkan physical devices".into(),
            });
        }

        // Prefer a discrete/integrated GPU over CPU (lavapipe still works).
        let mut chosen = pdevs[0];
        for pd in &pdevs {
            let p = instance.get_physical_device_properties(*pd);
            if p.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
                || p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
            {
                chosen = *pd;
                break;
            }
        }
        let props = instance.get_physical_device_properties(chosen);
        let device_name = CStr::from_ptr(props.device_name.as_ptr())
            .to_string_lossy()
            .into_owned();

        let qfs = instance.get_physical_device_queue_family_properties(chosen);
        let qfi = qfs
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| HalError::Message("no compute queue".into()))? as u32;

        let prio = [1.0f32];
        let qci = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfi)
            .queue_priorities(&prio);

        let ext_props = instance
            .enumerate_device_extension_properties(chosen)
            .unwrap_or_default();
        let ext_names: Vec<String> = ext_props
            .iter()
            .map(|e| {
                CStr::from_ptr(e.extension_name.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        let mut enabled_ext_c = Vec::new();
        let mut enabled_ext_ptrs = Vec::new();
        for want in [
            "VK_KHR_shader_float16_int8",
            "VK_KHR_16bit_storage",
            "VK_KHR_storage_buffer_storage_class",
            "VK_KHR_cooperative_matrix",
            "VK_EXT_external_memory_host",
            "VK_KHR_shader_subgroup_extended_types",
            "VK_EXT_subgroup_size_control",
            "VK_KHR_portability_subset",
        ] {
            if ext_names.iter().any(|e| e == want) {
                enabled_ext_c.push(std::ffi::CString::new(want).unwrap());
            }
        }
        for c in &enabled_ext_c {
            enabled_ext_ptrs.push(c.as_ptr());
        }

        let has_f16 = ext_names.iter().any(|e| e == "VK_KHR_shader_float16_int8");
        let has_16bit = ext_names.iter().any(|e| e == "VK_KHR_16bit_storage");
        let mut coop_query = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut feat_query = vk::PhysicalDeviceFeatures2::default().push_next(&mut coop_query);
        instance.get_physical_device_features2(chosen, &mut feat_query);
        let coop_shape_ok = if ext_names.iter().any(|e| e == "VK_KHR_cooperative_matrix") {
            cooperative_matrix_f16_16x16x16(&entry, &instance, chosen)
        } else {
            false
        };
        let has_coop = ext_names.iter().any(|e| e == "VK_KHR_cooperative_matrix")
            && coop_query.cooperative_matrix != 0
            && coop_shape_ok;
        // The instance is Vulkan 1.2, so subgroup-size control is available only
        // through VK_EXT_subgroup_size_control.
        let has_size_control = ext_names
            .iter()
            .any(|e| e == "VK_EXT_subgroup_size_control");
        let mut size_feat = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut size_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        if has_size_control {
            let mut feat2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut size_feat);
            instance.get_physical_device_features2(chosen, &mut feat2);
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut size_props);
            instance.get_physical_device_properties2(chosen, &mut props2);
        }
        let wave32_caps = DeviceCaps {
            name: device_name.clone(),
            api_major: vk::api_version_major(props.api_version),
            api_minor: vk::api_version_minor(props.api_version),
            default_subgroup_size: 0,
            min_subgroup_size: size_props.min_subgroup_size,
            max_subgroup_size: size_props.max_subgroup_size,
            subgroup_size_control: has_size_control && size_feat.subgroup_size_control != 0,
            compute_required_subgroup_size: size_props
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE),
            cooperative_matrix: has_coop,
            coop_16x16x16_f16_f32: coop_shape_ok,
            portability_subset: ext_names.iter().any(|e| e == "VK_KHR_portability_subset"),
            shader_float16: has_f16,
            max_shared_memory: 0,
            max_workgroup_invocations: 0,
            max_workgroup_x: 0,
            max_compute_workgroup_subgroups: size_props.max_compute_workgroup_subgroups,
        };
        let wave32_control = wave32_control_available(&wave32_caps);
        let mut subgroup_early = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2_early =
            vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_early);
        instance.get_physical_device_properties2(chosen, &mut props2_early);
        if subgroup_early.subgroup_size > 32 && !wave32_control {
            instance.destroy_instance(None);
            return Err(HalError::Unavailable {
                backend: "vk".into(),
                reason: format!(
                    "device '{}' defaults to subgroup size {} and cannot require Wave32 via VK_EXT_subgroup_size_control",
                    device_name, subgroup_early.subgroup_size
                ),
            });
        }
        let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
        let mut s16 =
            vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
        let mut coop_feat =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut size_enable =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&qci))
            .enabled_extension_names(&enabled_ext_ptrs);
        if has_f16 {
            dci = dci.push_next(&mut f16);
        }
        if has_16bit {
            dci = dci.push_next(&mut s16);
        }
        if has_coop {
            dci = dci.push_next(&mut coop_feat);
        }
        if wave32_control {
            dci = dci.push_next(&mut size_enable);
        }

        let device = instance
            .create_device(chosen, &dci, None)
            .map_err(|e| HalError::Message(format!("vkCreateDevice: {e}")))?;
        let queue = device.get_device_queue(qfi, 0);

        let mem_props = instance.get_physical_device_memory_properties(chosen);
        let memory_type = pick_memory_type(&mem_props)
            .ok_or_else(|| HalError::Message("no host-visible coherent memory type".into()))?;
        let mt = mem_props.memory_types[memory_type as usize];
        let dl_hv = mt.property_flags.contains(
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE,
        );

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qfi)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = device
            .create_command_pool(&pool_info, None)
            .map_err(|e| HalError::Message(format!("command pool: {e}")))?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 2_097_152,
        }];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(262144)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = device
            .create_descriptor_pool(&dp_info, None)
            .map_err(|e| HalError::Message(format!("descriptor pool: {e}")))?;

        let max_shared_memory = props.limits.max_compute_shared_memory_size;
        let max_workgroup_invocations = props.limits.max_compute_work_group_invocations;
        let max_workgroup_x = props.limits.max_compute_work_group_size[0];
        let max_workgroup_count_x = props.limits.max_compute_work_group_count[0];
        let max_workgroup_count_y = props.limits.max_compute_work_group_count[1];
        if max_shared_memory < 1024 {
            return Err(HalError::Message(format!(
                "device maxComputeSharedMemorySize {max_shared_memory} is below the Vulkan minimum"
            )));
        }

        let cmd_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(2);
        let rec_cmds = device
            .allocate_command_buffers(&cmd_info)
            .map_err(|e| HalError::Message(format!("alloc record cmd: {e}")))?;
        let rec_cmd = [rec_cmds[0], rec_cmds[1]];

        let pipelines = Pipelines {
            rmsnorm: create_pipe(&device, SHADER_RMSNORM, 3, 12)?,
            rope: create_pipe(&device, SHADER_ROPE, 2, 28)?,
            swiglu: create_pipe(&device, SHADER_SWIGLU, 3, 4)?,
            softmax: create_pipe(&device, SHADER_SOFTMAX, 1, 8)?,
            attn: create_pipe(&device, SHADER_ATTN, 4, 24)?,
            mv_f32: create_pipe(&device, SHADER_MV_F32, 3, 12)?,
            mv_bf16: create_pipe(&device, SHADER_MV_BF16, 3, 12)?,
            mv_f16: create_pipe(&device, SHADER_MV_F16, 3, 12)?,
            mv_q8: create_pipe(&device, SHADER_MV_Q8, 3, 12)?,
            mv_q4k: create_pipe(&device, SHADER_MV_Q4K, 3, 12)?,
            mv_q5k: create_pipe(&device, SHADER_MV_Q5K, 3, 12)?,
            mv_q6k: create_pipe(&device, SHADER_MV_Q6K, 3, 12)?,
            mv_mxfp4: create_pipe(&device, SHADER_MV_MXFP4, 3, 12)?,
            gemm_f32: create_pipe(&device, SHADER_GEMM_F32_FALLBACK, 4, 20)?,
            gemm_bf16: create_pipe(&device, SHADER_GEMM_BF16_FALLBACK, 4, 20)?,
            gemm_coop: false,
            gemm_bf16_coop: false,
            causal_conv: create_pipe(&device, SHADER_CAUSAL_CONV, 4, 8)?,
            causal_shift: create_pipe(&device, SHADER_CAUSAL_SHIFT, 2, 8)?,
            gdp: create_pipe(&device, SHADER_GDP, 7, 16)?,
            hc_read: create_pipe(&device, SHADER_HC_READ, 3, 12)?,
            gdp_decode_front: create_pipe(&device, SHADER_GDP_DECODE_FRONT, 11, 28)?,
            hc_write: create_pipe(&device, SHADER_HC_WRITE, 5, 12)?,
            elem: create_pipe(&device, SHADER_ELEM, 1, 12)?,
            softplus: create_pipe(&device, SHADER_SOFTPLUS, 3, 8)?,
            rms_buf: create_pipe(&device, SHADER_RMS_BUF, 3, 12)?,
            layernorm: create_pipe(&device, SHADER_LAYERNORM, 4, 8)?,
            l2: create_pipe(&device, SHADER_L2, 1, 12)?,
            gated_rms: create_pipe(&device, SHADER_GATED_RMS, 4, 16)?,
            indexer: create_pipe(&device, SHADER_INDEXER, 4, 20)?,
            topk: create_pipe(&device, SHADER_TOPK, 3, 8)?,
            topk_serial: create_pipe(&device, SHADER_TOPK_SERIAL, 3, 8)?,
            topk_sort: None,
            indexer_rows: create_pipe(&device, SHADER_INDEXER_ROWS, 4, 28)?,
            topk_rows: create_pipe(&device, SHADER_TOPK_ROWS, 3, 16)?,
            sparse_mqa: create_pipe(&device, SHADER_SPARSE_MQA, 5, 12)?,
            write_row: create_pipe(&device, SHADER_WRITE_ROW, 2, 8)?,
            moe_route: None,
            fill: create_pipe(&device, SHADER_FILL, 2, 12)?,
            copy_slice: create_pipe(&device, SHADER_COPY_SLICE, 2, 12)?,
            add_buf: create_pipe(&device, SHADER_ADD_BUF, 3, 8)?,
            fill_iota: create_pipe(&device, SHADER_FILL_IOTA, 1, 4)?,
            embed_row: create_pipe(&device, SHADER_EMBED_ROW, 2, 12)?,
            fill_zero: create_pipe(&device, SHADER_FILL_ZERO, 1, 4)?,
            add_slot: create_pipe(&device, SHADER_ADD_SLOT, 4, 8)?,
            scale_buf: create_pipe(&device, SHADER_SCALE_BUF, 1, 8)?,
            silu_buf: create_pipe(&device, SHADER_SILU_BUF, 1, 4)?,
            mul_buf: create_pipe(&device, SHADER_MUL_BUF, 3, 4)?,
            matvec_id: create_pipe(&device, SHADER_MATVEC_ID, 4, 32)?,
            pack_heads: create_pipe(&device, SHADER_PACK_HEADS, 2, 12)?,
            embed_rows: create_pipe(&device, SHADER_EMBED_ROWS, 3, 16)?,
            gemm_q8: create_pipe(&device, SHADER_GEMM_Q8, 4, 20)?,
            gemm_mxfp4: create_pipe(&device, SHADER_GEMM_MXFP4, 4, 20)?,
            gather_rows: create_pipe(&device, SHADER_GATHER_ROWS, 4, 12)?,
            scatter_add_rows: create_pipe(&device, SHADER_SCATTER_ADD_ROWS, 5, 12)?,
            moe_route_serial: create_pipe(&device, SHADER_MOE_ROUTE_SERIAL, 4, 24)?,
            moe_pack: create_pipe(&device, SHADER_MOE_PACK, 5, 12)?,
            add_slots: create_pipe(&device, SHADER_ADD_SLOTS, 3, 8)?,
            moe_pack_all: create_pipe(&device, SHADER_MOE_PACK_ALL, 8, 16)?,
            moe_prefix: create_pipe(&device, SHADER_MOE_PREFIX, 2, 4)?,
            moe_combine: create_pipe(&device, SHADER_MOE_COMBINE, 4, 12)?,
            gemm_mxfp4_g: create_pipe(&device, SHADER_GEMM_MXFP4_G, 4, 20)?,
            gemm_mxfp4_g_coop: None,
            gemm_q8_coop: None,
            decode_wave32: false,
            gemm_q8_g: create_pipe(&device, SHADER_GEMM_Q8_G, 4, 20)?,
            gemm_f32_g: create_pipe(&device, SHADER_GEMM_F32_G, 4, 20)?,
            gemm_bf16_g: create_pipe(&device, SHADER_GEMM_BF16_G, 4, 20)?,
            gdp_conv: create_pipe(&device, SHADER_GDP_CONV, 6, 24)?,
            gdp_prep: create_pipe(&device, SHADER_GDP_PREP, 4, 24)?,
            gdp_scan: create_pipe(&device, SHADER_GDP_SCAN, 7, 24)?,
            gdp_scan_generic: create_pipe(&device, SHADER_GDP_SCAN_GENERIC, 7, 24)?,
            gdp_post: create_pipe(&device, SHADER_GDP_POST, 4, 20)?,
            sparse_mqa_split: create_pipe(&device, SHADER_SPARSE_MQA_SPLIT, 5, 16)?,
            sparse_mqa_merge: create_pipe(&device, SHADER_SPARSE_MQA_MERGE, 2, 12)?,
            mqa_prefill: create_pipe(&device, SHADER_MQA_PREFILL, 5, 28)?,
            write_rows: create_pipe(&device, SHADER_WRITE_ROWS, 2, 12)?,
            ln_rows: create_pipe(&device, SHADER_LN_ROWS, 4, 12)?,
            mv_mxfp4_batch: create_pipe(&device, SHADER_MV_MXFP4_BATCH, 3, 16)?,
            mv_q8_batch: create_pipe(&device, SHADER_MV_Q8_BATCH, 3, 16)?,
            gemm_mxfp4_g_batch: create_pipe(&device, SHADER_GEMM_MXFP4_G_BATCH, 4, 16)?,
            gemm_q8_g_batch: create_pipe(&device, SHADER_GEMM_Q8_G_BATCH, 4, 16)?,
            gemm_mxfp4_coop: None,
            gemm_q8_g_coop: None,
            gemm_f16: create_pipe(&device, SHADER_GEMM_F16_FALLBACK, 4, 20)?,
            gemm_f16_coop: None,
            concat_eh: create_pipe(&device, SHADER_CONCAT_EH, 3, 8)?,
        };
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        instance.get_physical_device_properties2(chosen, &mut props2);

        // Cooperative-matrix shaders use one 32-lane subgroup. A device whose
        // default subgroup is wider, such as RADV gfx1151 at 64, can still run
        // them when compute pipelines may require subgroup size 32.
        let coop_wave32 = cooperative_pipeline_wave32(
            subgroup.subgroup_size,
            size_props.min_subgroup_size,
            size_props.max_subgroup_size,
            wave32_control,
        );
        let require_wave32 = subgroup.subgroup_size != 32 && wave32_control;
        let pipelines = if has_coop && coop_wave32 && !coopmat_disabled() {
            match create_pipe_subgroup(&device, SHADER_GEMM_F32, 4, 20, require_wave32) {
                Ok(coop) => {
                    destroy_pipe(&device, &pipelines.gemm_f32);
                    // BF16 stays on the F32 fallback. The cooperative BF16 kernel
                    // rounds to FP16 and missed the 1e-4 CPU tolerance on RADV.
                    let coop_shared = max_shared_memory >= 24576
                        && max_workgroup_invocations >= 128
                        && max_workgroup_x >= 128
                        && size_props.max_compute_workgroup_subgroups >= 4;
                    let gemm_f16_coop = if coop_shared {
                        create_pipe_subgroup(&device, SHADER_GEMM_F16_COOP, 4, 20, require_wave32)
                            .ok()
                    } else {
                        None
                    };
                    Pipelines {
                        gemm_f32: coop,
                        gemm_bf16: pipelines.gemm_bf16,
                        gemm_coop: true,
                        gemm_bf16_coop: false,
                        gemm_f16_coop,
                        gemm_mxfp4_g_coop: if coop_shared {
                            create_pipe_subgroup(
                                &device,
                                SHADER_GEMM_MXFP4_G_COOP,
                                5,
                                16,
                                require_wave32,
                            )
                            .ok()
                        } else {
                            None
                        },
                        gemm_q8_coop: if coop_shared {
                            create_pipe_subgroup(
                                &device,
                                SHADER_GEMM_Q8_COOP,
                                4,
                                20,
                                require_wave32,
                            )
                            .ok()
                        } else {
                            None
                        },
                        gemm_mxfp4_coop: if coop_shared {
                            create_pipe_subgroup(
                                &device,
                                SHADER_GEMM_MXFP4_COOP,
                                4,
                                20,
                                require_wave32,
                            )
                            .ok()
                        } else {
                            None
                        },
                        gemm_q8_g_coop: if coop_shared {
                            create_pipe_subgroup(
                                &device,
                                SHADER_GEMM_Q8_G_COOP,
                                5,
                                16,
                                require_wave32,
                            )
                            .ok()
                        } else {
                            None
                        },
                        ..pipelines
                    }
                }
                Err(_) => pipelines,
            }
        } else {
            pipelines
        };
        let mut pipelines = pipelines;
        // RADV gfx1151 defaults to subgroup size 64. A 32-thread matvec then
        // occupies a partial wave. Require wave32 when the device allows it.
        if wave32_control && subgroup.subgroup_size != 32 {
            let q8 = create_pipe_subgroup(&device, SHADER_MV_Q8, 3, 12, true);
            let id = create_pipe_subgroup(&device, SHADER_MATVEC_ID, 4, 32, true);
            match (q8, id) {
                (Ok(q8), Ok(id)) => {
                    destroy_pipe(&device, &pipelines.mv_q8);
                    destroy_pipe(&device, &pipelines.matvec_id);
                    pipelines.mv_q8 = q8;
                    pipelines.matvec_id = id;
                    pipelines.decode_wave32 = true;
                }
                (q8, id) => {
                    if let Ok(pipe) = q8 {
                        destroy_pipe(&device, &pipe);
                    }
                    if let Ok(pipe) = id {
                        destroy_pipe(&device, &pipe);
                    }
                }
            }
            if let Ok(p) = create_pipe_subgroup(&device, SHADER_MV_MXFP4, 3, 12, true) {
                destroy_pipe(&device, &pipelines.mv_mxfp4);
                pipelines.mv_mxfp4 = p;
            }
            if let Ok(p) = create_pipe_subgroup(&device, SHADER_MV_MXFP4_BATCH, 3, 16, true) {
                destroy_pipe(&device, &pipelines.mv_mxfp4_batch);
                pipelines.mv_mxfp4_batch = p;
            }
            if let Ok(p) = create_pipe_subgroup(&device, SHADER_MV_Q8_BATCH, 3, 16, true) {
                destroy_pipe(&device, &pipelines.mv_q8_batch);
                pipelines.mv_q8_batch = p;
            }
            if let Ok(p) = create_pipe_subgroup(&device, SHADER_GEMM_MXFP4_G_BATCH, 4, 16, true) {
                destroy_pipe(&device, &pipelines.gemm_mxfp4_g_batch);
                pipelines.gemm_mxfp4_g_batch = p;
            }
            if let Ok(p) = create_pipe_subgroup(&device, SHADER_GEMM_Q8_G_BATCH, 4, 16, true) {
                destroy_pipe(&device, &pipelines.gemm_q8_g_batch);
                pipelines.gemm_q8_g_batch = p;
            }
        }
        if max_workgroup_invocations >= 512 && max_workgroup_x >= 512 {
            pipelines.moe_route = Some(create_pipe(&device, SHADER_MOE_ROUTE, 4, 24)?);
        }
        if max_shared_memory >= 32768 && max_workgroup_invocations >= 256 && max_workgroup_x >= 256
        {
            pipelines.topk_sort = Some(create_pipe(&device, SHADER_TOPK_SORT, 2, 8)?);
        }

        let info = BackendInfo {
            backend: "vk".into(),
            device_name: device_name.clone(),
            vendor: format!("0x{:04x}", props.vendor_id),
            driver: format!("vulkan {}", props.driver_version),
            wave_size: subgroup.subgroup_size,
            unified_memory: dl_hv,
            device_local_host_visible: dl_hv,
            cooperative_matrix: ext_names.iter().any(|e| e == "VK_KHR_cooperative_matrix"),
            notes: vec![
                format!("compute queue family {qfi}"),
                format!(
                    "memory type {memory_type} ({})",
                    if dl_hv {
                        "DEVICE_LOCAL|HOST_VISIBLE"
                    } else {
                        "HOST_VISIBLE fallback"
                    }
                ),
            ],
        };

        let alloc = Arc::new(AllocState {
            _entry: entry,
            instance,
            device: device.clone(),
            command_pool,
            descriptor_pool,
            pool_max_sets: 262144,
            pool_descriptors: 2_097_152,
            sets_allocated: AtomicU32::new(0),
            descriptors_allocated: AtomicU32::new(0),
            live: AtomicUsize::new(0),
            cookies: Mutex::new(HashMap::new()),
            queue,
            host_syncs: AtomicU64::new(0),
            retired: Mutex::new(Vec::new()),
            record: Mutex::new(RecordState {
                cmds: rec_cmd,
                slot: 0,
                recording: false,
                pending_sets: Vec::new(),
                free_sets: HashMap::new(),
                dispatches: 0,
                inflight: [None, None],
                submit_seq: 0,
                pending_reads: HashSet::new(),
                pending_writes: HashSet::new(),
            }),
        });

        Ok(Self {
            device,
            queue,
            command_pool,
            descriptor_pool,
            mem_props,
            memory_type,
            pipelines,
            info,
            weights: Mutex::new(HashMap::new()),
            next_weight: AtomicU64::new(1),
            alloc,
            queue_lock: Mutex::new(()),
            max_shared_memory,
            max_workgroup_invocations,
            max_workgroup_x,
            max_workgroup_count_x,
            max_workgroup_count_y,
            gemm_x: Mutex::new(None),
            gemm_y: Mutex::new(None),
            gemm_count: Mutex::new(None),
            moe_counts: Mutex::new(None),
            moe_offsets: Mutex::new(None),
            moe_pack_cookie: Mutex::new(None),
            moe_pack_tokens: Mutex::new(0),
            moe_pack_experts: Mutex::new(0),
            moe_pack_prompt: Mutex::new(0),
            mqa_scores: Mutex::new(None),
            mqa_indices: Mutex::new(None),
            topk_taken: Mutex::new(None),
            mqa_partial: Mutex::new(None),
        })
    }

    fn alloc_raw(&self, nbytes: usize, n_f32: usize) -> Result<VkBuf> {
        unsafe {
            let size = nbytes.max(4) as vk::DeviceSize;
            let bci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self
                .device
                .create_buffer(&bci, None)
                .map_err(|e| HalError::Message(format!("create buffer: {e}")))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mem_type = find_compatible(&self.mem_props, req.memory_type_bits, self.memory_type)
                .unwrap_or(self.memory_type);
            let mai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let memory = self
                .device
                .allocate_memory(&mai, None)
                .map_err(|e| HalError::Message(format!("alloc memory: {e}")))?;
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| HalError::Message(format!("bind memory: {e}")))?;
            let ptr = self
                .device
                .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())
                .map_err(|e| HalError::Message(format!("map memory: {e}")))?
                as *mut u8;
            std::ptr::write_bytes(ptr, 0, nbytes.max(4));
            self.alloc
                .cookies
                .lock()
                .map_err(|_| HalError::Message("cookie mutex poisoned".into()))?
                .insert(ptr as usize, buffer);
            self.alloc.live.fetch_add(1, Ordering::SeqCst);
            Ok(VkBuf {
                state: self.alloc.clone(),
                buffer,
                memory,
                size,
                ptr,
                n_f32,
            })
        }
    }

    fn weight_nbytes(&self, handle: WeightHandle) -> Result<usize> {
        self.weights
            .lock()
            .map_err(|_| HalError::Message("weight mutex poisoned".into()))?
            .get(&handle.0)
            .map(|w| w.nbytes)
            .ok_or_else(|| HalError::Message(format!("unknown weight handle {}", handle.0)))
    }

    fn weight_buf(&self, handle: WeightHandle) -> Result<vk::Buffer> {
        self.weights
            .lock()
            .map_err(|_| HalError::Message("weight mutex poisoned".into()))?
            .get(&handle.0)
            .map(|w| w.buf)
            .ok_or_else(|| HalError::Message(format!("unknown weight handle {}", handle.0)))
    }

    fn alloc_weight_raw(&self, nbytes: usize) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
        unsafe {
            let size = nbytes.max(4) as vk::DeviceSize;
            let bci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self
                .device
                .create_buffer(&bci, None)
                .map_err(|e| HalError::Message(format!("create weight buffer: {e}")))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mem_type = find_compatible(&self.mem_props, req.memory_type_bits, self.memory_type)
                .unwrap_or(self.memory_type);
            let mai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let memory = self
                .device
                .allocate_memory(&mai, None)
                .map_err(|e| HalError::Message(format!("alloc weight memory: {e}")))?;
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| HalError::Message(format!("bind weight memory: {e}")))?;
            let ptr = self
                .device
                .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())
                .map_err(|e| HalError::Message(format!("map weight memory: {e}")))?
                as *mut u8;
            std::ptr::write_bytes(ptr, 0, nbytes.max(4));
            Ok((buffer, memory, ptr))
        }
    }

    fn weight_host(&self, handle: WeightHandle) -> Result<Vec<u8>> {
        self.weights
            .lock()
            .map_err(|_| HalError::Message("weight mutex poisoned".into()))?
            .get(&handle.0)
            .map(|w| {
                let mut out = vec![0u8; w.nbytes];
                unsafe {
                    std::ptr::copy_nonoverlapping(w.ptr, out.as_mut_ptr(), w.nbytes);
                }
                out
            })
            .ok_or_else(|| HalError::Message(format!("unknown weight handle {}", handle.0)))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        pipe: &Pipe,
        buffers: &[vk::Buffer],
        writes: &[vk::Buffer],
        push: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<()> {
        unsafe {
            let mut rec = self
                .alloc
                .record
                .lock()
                .map_err(|_| HalError::Message("record mutex poisoned".into()))?;
            let bindings = buffers.len() as u32;
            let sets_live = self.alloc.sets_allocated.load(Ordering::SeqCst);
            let desc_live = self.alloc.descriptors_allocated.load(Ordering::SeqCst);
            if rec.dispatches >= 512
                || sets_live + 1 >= self.alloc.pool_max_sets
                || desc_live + bindings >= self.alloc.pool_descriptors
            {
                let pool_full = sets_live + 1 >= self.alloc.pool_max_sets
                    || desc_live + bindings >= self.alloc.pool_descriptors;
                drop(rec);
                if pool_full {
                    self.alloc.flush()?;
                    self.alloc.invalidate_sets();
                } else {
                    self.alloc.submit_budget()?;
                }
                rec = self
                    .alloc
                    .record
                    .lock()
                    .map_err(|_| HalError::Message("record mutex poisoned".into()))?;
            }
            if !rec.recording {
                self.device
                    .reset_command_buffer(rec.cmd(), vk::CommandBufferResetFlags::empty())
                    .map_err(|e| HalError::Message(format!("reset cmd: {e}")))?;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .begin_command_buffer(rec.cmd(), &begin)
                    .map_err(|e| HalError::Message(format!("begin cmd: {e}")))?;
                rec.recording = true;
            }
            let write_ids: HashSet<u64> = if writes.is_empty() {
                buffers.iter().map(|b| b.as_raw()).collect()
            } else {
                writes.iter().map(|b| b.as_raw()).collect()
            };
            let read_ids: HashSet<u64> = buffers
                .iter()
                .map(|b| b.as_raw())
                .filter(|id| !write_ids.contains(id))
                .collect();
            let hazard = write_ids
                .iter()
                .any(|id| rec.pending_reads.contains(id) || rec.pending_writes.contains(id))
                || read_ids.iter().any(|id| rec.pending_writes.contains(id));
            if hazard {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                self.device.cmd_pipeline_barrier(
                    rec.cmd(),
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                rec.pending_reads.clear();
                rec.pending_writes.clear();
            }
            let layout_key = pipe.set_layout.as_raw();
            let set = if let Some(set) = rec.free_sets.get_mut(&layout_key).and_then(|v| v.pop()) {
                set
            } else {
                let layouts = [pipe.set_layout];
                let ds_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&layouts);
                match self.device.allocate_descriptor_sets(&ds_info) {
                    Ok(sets) => {
                        self.alloc.sets_allocated.fetch_add(1, Ordering::SeqCst);
                        self.alloc
                            .descriptors_allocated
                            .fetch_add(bindings, Ordering::SeqCst);
                        sets[0]
                    }
                    Err(_) => {
                        drop(rec);
                        self.alloc.flush()?;
                        // Flush recycles sets but does not return them to the pool.
                        // A long prompt can exhaust descriptors even when the set
                        // count is under the old cap, so reset the idle pool.
                        self.alloc.invalidate_sets();
                        rec = self
                            .alloc
                            .record
                            .lock()
                            .map_err(|_| HalError::Message("record mutex poisoned".into()))?;
                        if !rec.recording {
                            self.device
                                .reset_command_buffer(
                                    rec.cmd(),
                                    vk::CommandBufferResetFlags::empty(),
                                )
                                .map_err(|e| HalError::Message(format!("reset cmd: {e}")))?;
                            let begin = vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                            self.device
                                .begin_command_buffer(rec.cmd(), &begin)
                                .map_err(|e| HalError::Message(format!("begin cmd: {e}")))?;
                            rec.recording = true;
                        }
                        let sets = self
                            .device
                            .allocate_descriptor_sets(&ds_info)
                            .map_err(|e| HalError::Message(format!("alloc descriptor: {e}")))?;
                        self.alloc.sets_allocated.fetch_add(1, Ordering::SeqCst);
                        self.alloc
                            .descriptors_allocated
                            .fetch_add(bindings, Ordering::SeqCst);
                        sets[0]
                    }
                }
            };
            rec.pending_sets.push((pipe.set_layout, set));
            let infos: Vec<vk::DescriptorBufferInfo> = buffers
                .iter()
                .map(|b| vk::DescriptorBufferInfo {
                    buffer: *b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| vk::WriteDescriptorSet {
                    dst_set: set,
                    dst_binding: i as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    p_image_info: std::ptr::null(),
                    p_buffer_info: info as *const vk::DescriptorBufferInfo,
                    p_texel_buffer_view: std::ptr::null(),
                    ..Default::default()
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);
            let cmd = rec.cmd();
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &[set],
                &[],
            );
            if !push.is_empty() {
                self.device.cmd_push_constants(
                    cmd,
                    pipe.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            self.device
                .cmd_dispatch(cmd, gx.max(1), gy.max(1), gz.max(1));
            rec.dispatches = rec.dispatches.saturating_add(1);
            rec.pending_reads.extend(read_ids);
            rec.pending_writes.extend(write_ids);
            Ok(())
        }
    }
}

impl VulkanBackend {
    fn lookup(&self, buf: &dyn Buffer) -> Result<vk::Buffer> {
        let cookie = buf.cookie();
        self.alloc
            .cookies
            .lock()
            .map_err(|_| HalError::Message("cookie mutex poisoned".into()))?
            .get(&cookie)
            .copied()
            .ok_or_else(|| HalError::Message("unknown Vulkan buffer".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_small_batch(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let pipe = if kind == MatvecKind::Q8_0 {
            &self.pipelines.mv_q8_batch
        } else {
            &self.pipelines.mv_mxfp4_batch
        };
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(rows, "small gemm rows")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(cols, "small gemm cols")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(byte_offset, "small gemm offset")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(n_tokens, "small gemm tokens")?.to_le_bytes());
        self.dispatch(
            pipe,
            &[self.weight_buf(weights)?, self.lookup(x)?, self.lookup(y)?],
            &[self.lookup(y)?],
            &pc,
            as_u32(rows, "small gemm rows")?,
            1,
            1,
        )
    }

    fn copy_transfer(
        &self,
        src: &dyn Buffer,
        src_off: usize,
        dst: &dyn Buffer,
        dst_off: usize,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let src_buf = self.lookup(src)?;
        let dst_buf = self.lookup(dst)?;
        unsafe {
            let mut rec = self
                .alloc
                .record
                .lock()
                .map_err(|_| HalError::Message("record mutex poisoned".into()))?;
            if rec.dispatches >= 512 {
                drop(rec);
                self.alloc.submit_budget()?;
                rec = self
                    .alloc
                    .record
                    .lock()
                    .map_err(|_| HalError::Message("record mutex poisoned".into()))?;
            }
            if !rec.recording {
                self.device
                    .reset_command_buffer(rec.cmd(), vk::CommandBufferResetFlags::empty())
                    .map_err(|e| HalError::Message(format!("reset cmd: {e}")))?;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .begin_command_buffer(rec.cmd(), &begin)
                    .map_err(|e| HalError::Message(format!("begin cmd: {e}")))?;
                rec.recording = true;
            }
            if src_buf == dst_buf {
                let src_end = src_off.saturating_add(n);
                let dst_end = dst_off.saturating_add(n);
                if src_off < dst_end && dst_off < src_end {
                    return Err(HalError::Shape(
                        "overlapping copy_slice on the same buffer".into(),
                    ));
                }
            }
            let barrier_to_xfer = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            self.device.cmd_pipeline_barrier(
                rec.cmd(),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier_to_xfer],
                &[],
                &[],
            );
            let region = vk::BufferCopy::default()
                .src_offset((src_off * 4) as u64)
                .dst_offset((dst_off * 4) as u64)
                .size((n * 4) as u64);
            self.device
                .cmd_copy_buffer(rec.cmd(), src_buf, dst_buf, &[region]);
            let barrier_to_compute = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            self.device.cmd_pipeline_barrier(
                rec.cmd(),
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier_to_compute],
                &[],
                &[],
            );
            rec.pending_reads.clear();
            rec.pending_writes.clear();
            rec.dispatches = rec.dispatches.saturating_add(1);
            Ok(())
        }
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        let _ = self.alloc.flush();
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Ok(mut cache) = self.weights.lock() {
                for w in cache.values() {
                    self.device.unmap_memory(w.memory);
                    self.device.destroy_buffer(w.buf, None);
                    self.device.free_memory(w.memory, None);
                }
                cache.clear();
            }
            destroy_pipe(&self.device, &self.pipelines.rmsnorm);
            destroy_pipe(&self.device, &self.pipelines.rope);
            destroy_pipe(&self.device, &self.pipelines.swiglu);
            destroy_pipe(&self.device, &self.pipelines.softmax);
            destroy_pipe(&self.device, &self.pipelines.attn);
            destroy_pipe(&self.device, &self.pipelines.mv_f32);
            destroy_pipe(&self.device, &self.pipelines.mv_bf16);
            destroy_pipe(&self.device, &self.pipelines.mv_f16);
            destroy_pipe(&self.device, &self.pipelines.mv_q8);
            destroy_pipe(&self.device, &self.pipelines.mv_q4k);
            destroy_pipe(&self.device, &self.pipelines.mv_q5k);
            destroy_pipe(&self.device, &self.pipelines.mv_q6k);
            destroy_pipe(&self.device, &self.pipelines.mv_mxfp4);
            destroy_pipe(&self.device, &self.pipelines.gemm_f32);
            destroy_pipe(&self.device, &self.pipelines.gemm_bf16);
            destroy_pipe(&self.device, &self.pipelines.causal_conv);
            destroy_pipe(&self.device, &self.pipelines.causal_shift);
            destroy_pipe(&self.device, &self.pipelines.gdp);
            destroy_pipe(&self.device, &self.pipelines.hc_read);
            destroy_pipe(&self.device, &self.pipelines.gdp_decode_front);
            destroy_pipe(&self.device, &self.pipelines.hc_write);
            destroy_pipe(&self.device, &self.pipelines.elem);
            destroy_pipe(&self.device, &self.pipelines.softplus);
            destroy_pipe(&self.device, &self.pipelines.rms_buf);
            destroy_pipe(&self.device, &self.pipelines.layernorm);
            destroy_pipe(&self.device, &self.pipelines.l2);
            destroy_pipe(&self.device, &self.pipelines.gated_rms);
            destroy_pipe(&self.device, &self.pipelines.indexer);
            destroy_pipe(&self.device, &self.pipelines.topk);
            destroy_pipe(&self.device, &self.pipelines.topk_serial);
            if let Some(pipe) = &self.pipelines.topk_sort {
                destroy_pipe(&self.device, pipe);
            }
            destroy_pipe(&self.device, &self.pipelines.indexer_rows);
            destroy_pipe(&self.device, &self.pipelines.topk_rows);
            destroy_pipe(&self.device, &self.pipelines.sparse_mqa);
            destroy_pipe(&self.device, &self.pipelines.write_row);
            if let Some(pipe) = &self.pipelines.moe_route {
                destroy_pipe(&self.device, pipe);
            }
            destroy_pipe(&self.device, &self.pipelines.fill);
            destroy_pipe(&self.device, &self.pipelines.copy_slice);
            destroy_pipe(&self.device, &self.pipelines.add_buf);
            destroy_pipe(&self.device, &self.pipelines.fill_iota);
            destroy_pipe(&self.device, &self.pipelines.embed_row);
            destroy_pipe(&self.device, &self.pipelines.fill_zero);
            destroy_pipe(&self.device, &self.pipelines.add_slot);
            destroy_pipe(&self.device, &self.pipelines.scale_buf);
            destroy_pipe(&self.device, &self.pipelines.silu_buf);
            destroy_pipe(&self.device, &self.pipelines.mul_buf);
            destroy_pipe(&self.device, &self.pipelines.matvec_id);
            destroy_pipe(&self.device, &self.pipelines.pack_heads);
            destroy_pipe(&self.device, &self.pipelines.embed_rows);
            destroy_pipe(&self.device, &self.pipelines.gemm_q8);
            if let Some(pipe) = &self.pipelines.gemm_q8_coop {
                destroy_pipe(&self.device, pipe);
            }
            destroy_pipe(&self.device, &self.pipelines.gemm_mxfp4);
            destroy_pipe(&self.device, &self.pipelines.gather_rows);
            destroy_pipe(&self.device, &self.pipelines.scatter_add_rows);
            destroy_pipe(&self.device, &self.pipelines.moe_route_serial);
            destroy_pipe(&self.device, &self.pipelines.moe_pack);
            destroy_pipe(&self.device, &self.pipelines.add_slots);
            destroy_pipe(&self.device, &self.pipelines.moe_pack_all);
            destroy_pipe(&self.device, &self.pipelines.moe_prefix);
            destroy_pipe(&self.device, &self.pipelines.moe_combine);
            destroy_pipe(&self.device, &self.pipelines.gemm_mxfp4_g);
            if let Some(pipe) = &self.pipelines.gemm_mxfp4_g_coop {
                destroy_pipe(&self.device, pipe);
            }
            destroy_pipe(&self.device, &self.pipelines.gemm_q8_g);
            destroy_pipe(&self.device, &self.pipelines.gemm_f32_g);
            destroy_pipe(&self.device, &self.pipelines.gemm_bf16_g);
            destroy_pipe(&self.device, &self.pipelines.gdp_conv);
            destroy_pipe(&self.device, &self.pipelines.gdp_prep);
            destroy_pipe(&self.device, &self.pipelines.gdp_scan);
            destroy_pipe(&self.device, &self.pipelines.gdp_scan_generic);
            destroy_pipe(&self.device, &self.pipelines.gdp_post);
            destroy_pipe(&self.device, &self.pipelines.sparse_mqa_split);
            destroy_pipe(&self.device, &self.pipelines.sparse_mqa_merge);
            destroy_pipe(&self.device, &self.pipelines.mqa_prefill);
            destroy_pipe(&self.device, &self.pipelines.write_rows);
            destroy_pipe(&self.device, &self.pipelines.ln_rows);
            destroy_pipe(&self.device, &self.pipelines.mv_mxfp4_batch);
            destroy_pipe(&self.device, &self.pipelines.mv_q8_batch);
            destroy_pipe(&self.device, &self.pipelines.gemm_mxfp4_g_batch);
            destroy_pipe(&self.device, &self.pipelines.gemm_q8_g_batch);
            if let Some(pipe) = &self.pipelines.gemm_mxfp4_coop {
                destroy_pipe(&self.device, pipe);
            }
            if let Some(pipe) = &self.pipelines.gemm_q8_g_coop {
                destroy_pipe(&self.device, pipe);
            }
            destroy_pipe(&self.device, &self.pipelines.gemm_f16);
            if let Some(pipe) = &self.pipelines.gemm_f16_coop {
                destroy_pipe(&self.device, pipe);
            }
            destroy_pipe(&self.device, &self.pipelines.concat_eh);
        }
    }
}

/// Cooperative-matrix kernels stay off when `REDPYRE_NO_COOPMAT=1`.
pub fn coopmat_disabled() -> bool {
    std::env::var("REDPYRE_NO_COOPMAT").ok().as_deref() == Some("1")
}

/// A cooperative path stays enabled unless the matching env var is exactly `0`
/// or `REDPYRE_NO_COOPMAT=1`.
pub fn coop_env_allows(value: Option<&str>) -> bool {
    !coopmat_disabled() && value != Some("0")
}

fn cooperative_matrix_f16_16x16x16(
    entry: &Entry,
    instance: &Instance,
    pd: vk::PhysicalDevice,
) -> bool {
    let fp = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let Ok(props) = (unsafe { fp.get_physical_device_cooperative_matrix_properties(pd) }) else {
        return false;
    };
    props.into_iter().any(|p| {
        p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.a_type == vk::ComponentTypeKHR::FLOAT16
            && p.b_type == vk::ComponentTypeKHR::FLOAT16
            && p.c_type == vk::ComponentTypeKHR::FLOAT32
            && p.result_type == vk::ComponentTypeKHR::FLOAT32
            && p.scope == vk::ScopeKHR::SUBGROUP
    })
}

fn pick_memory_type(props: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let mut fallback = None;
    for i in 0..props.memory_type_count {
        let t = props.memory_types[i as usize];
        let hv = t.property_flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        if !hv {
            continue;
        }
        if t.property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            return Some(i);
        }
        if fallback.is_none() {
            fallback = Some(i);
        }
    }
    fallback
}

fn find_compatible(
    props: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    preferred: u32,
) -> Option<u32> {
    if bits & (1 << preferred) != 0 {
        return Some(preferred);
    }
    for i in 0..props.memory_type_count {
        if bits & (1 << i) != 0 {
            let t = props.memory_types[i as usize];
            if t.property_flags.contains(
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) {
                return Some(i);
            }
        }
    }
    None
}

unsafe fn create_pipe(
    device: &Device,
    spirv: &[u8],
    bindings: u32,
    push_size: u32,
) -> Result<Pipe> {
    create_pipe_subgroup(device, spirv, bindings, push_size, false)
}

unsafe fn create_pipe_subgroup(
    device: &Device,
    spirv: &[u8],
    bindings: u32,
    push_size: u32,
    require_wave32: bool,
) -> Result<Pipe> {
    let words = spirv_words(spirv)?;
    let sm_info = vk::ShaderModuleCreateInfo::default().code(&words);
    let module = device
        .create_shader_module(&sm_info, None)
        .map_err(|e| HalError::Message(format!("shader module: {e}")))?;

    let binds: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let sl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds);
    let set_layout = device
        .create_descriptor_set_layout(&sl_info, None)
        .map_err(|e| HalError::Message(format!("set layout: {e}")))?;
    let push = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: push_size,
    };
    let set_layouts = [set_layout];
    let mut pl_builder = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    let ranges = [push];
    if push_size > 0 {
        pl_builder = pl_builder.push_constant_ranges(&ranges);
    }
    let layout = device
        .create_pipeline_layout(&pl_builder, None)
        .map_err(|e| HalError::Message(format!("pipeline layout: {e}")))?;
    let entry = c"main";
    let mut required =
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    if require_wave32 {
        stage = stage.push_next(&mut required);
    }
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline = device
        .create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&cp_info),
            None,
        )
        .map_err(|(_, e)| HalError::Message(format!("compute pipeline: {e}")))?[0];
    device.destroy_shader_module(module, None);
    let _ = (bindings, push_size);
    Ok(Pipe {
        pipeline,
        layout,
        set_layout,
    })
}

unsafe fn destroy_pipe(device: &Device, p: &Pipe) {
    device.destroy_pipeline(p.pipeline, None);
    device.destroy_pipeline_layout(p.layout, None);
    device.destroy_descriptor_set_layout(p.set_layout, None);
}

fn spirv_words(bytes: &[u8]) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(HalError::Message("SPIR-V length not multiple of 4".into()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

// ComputeBackend impl is completed after HAL cookie lands.
impl ComputeBackend for VulkanBackend {
    fn info(&self) -> BackendInfo {
        self.info.clone()
    }

    fn alloc_f32(&self, n: usize) -> Result<Box<dyn Buffer>> {
        Ok(Box::new(self.alloc_raw(n * 4, n)?))
    }

    fn upload_weight(&self, bytes: &[u8]) -> Result<WeightHandle> {
        if bytes.is_empty() {
            return Err(HalError::Shape("cannot upload an empty weight".into()));
        }
        // Extra 16 bytes so unaligned 32-bit loads at the last quant block stay in-bounds.
        let padded = bytes.len().div_ceil(4) * 4 + 16;
        let (buf, memory, ptr) = self.alloc_weight_raw(padded.max(4))?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
        let id = self.next_weight.fetch_add(1, Ordering::Relaxed);
        self.weights
            .lock()
            .map_err(|_| HalError::Message("weight mutex poisoned".into()))?
            .insert(
                id,
                WeightGpu {
                    buf,
                    memory,
                    ptr,
                    nbytes: bytes.len(),
                },
            );
        self.alloc.live.fetch_add(1, Ordering::SeqCst);
        Ok(WeightHandle(id))
    }

    fn release_weight(&self, handle: WeightHandle) -> Result<()> {
        self.alloc.flush()?;
        let mut weights = self
            .weights
            .lock()
            .map_err(|_| HalError::Message("weight mutex poisoned".into()))?;
        if let Some(w) = weights.remove(&handle.0) {
            unsafe {
                self.device.unmap_memory(w.memory);
                self.device.destroy_buffer(w.buf, None);
                self.device.free_memory(w.memory, None);
            }
            self.alloc.live.fetch_sub(1, Ordering::SeqCst);
        }
        self.alloc.invalidate_sets();
        Ok(())
    }

    fn weight_bytes(&self, handle: WeightHandle) -> Result<Vec<u8>> {
        self.weight_host(handle)
    }

    fn live_allocations(&self) -> usize {
        self.alloc.live.load(Ordering::SeqCst)
    }

    fn rmsnorm(
        &self,
        x: &dyn Buffer,
        weight: WeightHandle,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let wb = self.weight_buf(weight)?;
        let mut pc = Vec::new();
        pc.extend_from_slice(&(rows as u32).to_le_bytes());
        pc.extend_from_slice(&(cols as u32).to_le_bytes());
        pc.extend_from_slice(&eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.rmsnorm,
            &[self.lookup(x)?, wb, self.lookup(y)?],
            &[],
            &pc,
            rows as u32,
            1,
            1,
        )
    }

    fn rope(&self, q: &dyn Buffer, k: &dyn Buffer, p: RopeParams) -> Result<()> {
        let mut pc = Vec::new();
        for v in [
            p.n_heads as u32,
            p.n_kv_heads as u32,
            p.head_dim as u32,
            p.n_tokens as u32,
            p.pos as u32,
        ] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        pc.extend_from_slice(&p.theta.to_le_bytes());
        let kind = match p.kind {
            RopeKind::Interleaved => 0u32,
            RopeKind::Neox => 1u32,
        };
        pc.extend_from_slice(&kind.to_le_bytes());
        let pairs = (p.n_tokens * (p.n_heads + p.n_kv_heads) * (p.head_dim / 2)) as u32;
        let groups = pairs.div_ceil(32);
        self.dispatch(
            &self.pipelines.rope,
            &[self.lookup(q)?, self.lookup(k)?],
            &[],
            &pc,
            groups,
            1,
            1,
        )
    }

    fn swiglu(&self, gate: &dyn Buffer, up: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        let pc = (n as u32).to_le_bytes();
        let groups = (n as u32).div_ceil(32);
        self.dispatch(
            &self.pipelines.swiglu,
            &[self.lookup(gate)?, self.lookup(up)?, self.lookup(out)?],
            &[],
            &pc,
            groups,
            1,
            1,
        )
    }

    fn softmax(&self, x: &dyn Buffer, rows: usize, cols: usize) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(rows as u32).to_le_bytes());
        pc.extend_from_slice(&(cols as u32).to_le_bytes());
        self.dispatch(
            &self.pipelines.softmax,
            &[self.lookup(x)?],
            &[],
            &pc,
            rows as u32,
            1,
            1,
        )
    }

    fn attention_gqa(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        out: &dyn Buffer,
        p: AttentionGqa,
    ) -> Result<()> {
        if p.pos0 + p.n_tokens > MAX_ATTN_CTX {
            return Err(HalError::Shape(format!(
                "attention context {} exceeds limit {MAX_ATTN_CTX}",
                p.pos0 + p.n_tokens
            )));
        }
        if p.head_dim == 0 || p.head_dim > 512 {
            return Err(HalError::Shape(format!(
                "attention head_dim {} exceeds kernel limit 512",
                p.head_dim
            )));
        }
        if p.head_dim.div_ceil(32) > 16 {
            return Err(HalError::Shape(format!(
                "attention head_dim {} exceeds per-thread accumulator slots",
                p.head_dim
            )));
        }
        let _ = self.max_shared_memory;
        let mut pc = Vec::new();
        for v in [
            p.n_heads as u32,
            p.n_kv_heads as u32,
            p.head_dim as u32,
            p.n_tokens as u32,
            p.pos0 as u32,
            p.seq_len as u32,
        ] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        self.dispatch(
            &self.pipelines.attn,
            &[
                self.lookup(q)?,
                self.lookup(k_cache)?,
                self.lookup(v_cache)?,
                self.lookup(out)?,
            ],
            &[],
            &pc,
            p.n_heads as u32,
            p.n_tokens as u32,
            1,
        )
    }

    fn matvec(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.matvec_at(kind, weights, 0, x, y, rows, cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_at(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let pipe = match kind {
            MatvecKind::F32 => &self.pipelines.mv_f32,
            MatvecKind::Bf16 => &self.pipelines.mv_bf16,
            MatvecKind::F16 => &self.pipelines.mv_f16,
            MatvecKind::Q8_0 => &self.pipelines.mv_q8,
            MatvecKind::Q4K => &self.pipelines.mv_q4k,
            MatvecKind::Q5K => &self.pipelines.mv_q5k,
            MatvecKind::Q6K => &self.pipelines.mv_q6k,
            MatvecKind::Mxfp4 => &self.pipelines.mv_mxfp4,
        };
        if byte_offset > u32::MAX as usize {
            return Err(HalError::Shape(format!(
                "matvec byte_offset {byte_offset} exceeds u32"
            )));
        }
        match kind {
            MatvecKind::F32 if !byte_offset.is_multiple_of(4) => {
                return Err(HalError::Shape(
                    "F32 matvec offset must be 4-byte aligned".into(),
                ));
            }
            MatvecKind::F16 | MatvecKind::Bf16 if !byte_offset.is_multiple_of(2) => {
                return Err(HalError::Shape(
                    "F16/BF16 matvec offset must be 2-byte aligned".into(),
                ));
            }
            _ => {}
        }
        let wb = self.weight_buf(weights)?;
        if kind == MatvecKind::Q8_0 && std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            static TRACE_Q8_MATVEC: AtomicBool = AtomicBool::new(false);
            if !TRACE_Q8_MATVEC.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "redpyre decode q8_matvec_path={}",
                    if self.pipelines.decode_wave32 {
                        "one_row_wave32"
                    } else {
                        "one_row"
                    }
                );
            }
        }
        let mut pc = Vec::new();
        pc.extend_from_slice(&(rows as u32).to_le_bytes());
        pc.extend_from_slice(&(cols as u32).to_le_bytes());
        pc.extend_from_slice(&(byte_offset as u32).to_le_bytes());
        let yb = self.lookup(y)?;
        self.dispatch(
            pipe,
            &[wb, self.lookup(x)?, yb],
            &[yb],
            &pc,
            rows as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        x: &dyn Buffer,
        y: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.gemm_at(kind, weights, 0, x, y, n_tokens, rows, cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_at(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.gemm_dispatch(kind, weights, byte_offset, x, y, None, n_tokens, rows, cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_at_count(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        count: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.gemm_dispatch(
            kind,
            weights,
            byte_offset,
            x,
            y,
            Some(count),
            n_tokens,
            rows,
            cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_dispatch(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        byte_offset: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        count: Option<&dyn Buffer>,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if n_tokens <= 1 && count.is_none() {
            return self.matvec_at(kind, weights, byte_offset, x, y, rows, cols);
        }
        if (2..=8).contains(&n_tokens)
            && count.is_none()
            && matches!(kind, MatvecKind::Q8_0 | MatvecKind::Mxfp4)
        {
            return self.gemm_small_batch(kind, weights, byte_offset, x, y, n_tokens, rows, cols);
        }
        match kind {
            MatvecKind::Q8_0 | MatvecKind::Mxfp4 => {
                let pipe = if kind == MatvecKind::Q8_0 {
                    &self.pipelines.gemm_q8
                } else {
                    &self.pipelines.gemm_mxfp4
                };
                let mut pc = Vec::new();
                pc.extend_from_slice(&as_u32(n_tokens, "gemm n_tokens")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(rows, "gemm rows")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(cols, "gemm cols")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(byte_offset, "gemm offset")?.to_le_bytes());
                pc.extend_from_slice(&u32::from(count.is_some()).to_le_bytes());
                let count_buf = self.gemm_count_buf(count)?;
                let q8_coop = kind == MatvecKind::Q8_0
                    && n_tokens >= 64
                    && cols.is_multiple_of(32)
                    && self.q8_gemm_coop_enabled()
                    && count.is_none();
                let mxfp4_coop = kind == MatvecKind::Mxfp4
                    && n_tokens >= 64
                    && cols.is_multiple_of(32)
                    && self.mxfp4_gemm_coop_enabled()
                    && count.is_none();
                if kind == MatvecKind::Q8_0 && std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
                    eprintln!(
                        "redpyre gemm q8_path={}",
                        if q8_coop { "coop" } else { "two_row" }
                    );
                }
                if kind == MatvecKind::Mxfp4 && std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
                    eprintln!(
                        "redpyre gemm mxfp4_dense_path={}",
                        if mxfp4_coop { "coop" } else { "tile8" }
                    );
                }
                if q8_coop || mxfp4_coop {
                    let pipe = if q8_coop {
                        self.pipelines.gemm_q8_coop.as_ref().unwrap()
                    } else {
                        self.pipelines.gemm_mxfp4_coop.as_ref().unwrap()
                    };
                    return self.dispatch(
                        pipe,
                        &[
                            self.weight_buf(weights)?,
                            self.lookup(x)?,
                            self.lookup(y)?,
                            count_buf,
                        ],
                        &[],
                        &pc,
                        as_u32(rows.div_ceil(128), "quant coop rows")?,
                        as_u32(n_tokens.div_ceil(64), "quant coop tokens")?,
                        1,
                    );
                }
                let tile = if kind == MatvecKind::Q8_0 { 16 } else { 8 };
                self.dispatch(
                    pipe,
                    &[
                        self.weight_buf(weights)?,
                        self.lookup(x)?,
                        self.lookup(y)?,
                        count_buf,
                    ],
                    &[],
                    &pc,
                    as_u32(
                        rows.div_ceil(if kind == MatvecKind::Q8_0 { 2 } else { 1 }),
                        "gemm rows",
                    )?,
                    as_u32(n_tokens.div_ceil(tile), "gemm tiles")?,
                    1,
                )
            }
            MatvecKind::F16 if byte_offset.is_multiple_of(2) => {
                let wb = self.weight_buf(weights)?;
                let mut pc = Vec::new();
                pc.extend_from_slice(&as_u32(n_tokens, "gemm n_tokens")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(rows, "gemm rows")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(cols, "gemm cols")?.to_le_bytes());
                pc.extend_from_slice(&u32::from(count.is_some()).to_le_bytes());
                pc.extend_from_slice(&as_u32(byte_offset, "gemm f16 offset")?.to_le_bytes());
                let count_buf = self.gemm_count_buf(count)?;
                let use_coop = n_tokens >= 64 && self.f16_gemm_coop_enabled() && count.is_none();
                let (pipe, gx, gy) = if use_coop {
                    (
                        self.pipelines.gemm_f16_coop.as_ref().unwrap(),
                        as_u32(rows.div_ceil(16), "f16 coop rows")?,
                        as_u32(n_tokens.div_ceil(16), "f16 coop tokens")?,
                    )
                } else {
                    (
                        &self.pipelines.gemm_f16,
                        as_u32(rows, "f16 gemm rows")?,
                        as_u32(n_tokens.div_ceil(8), "f16 gemm tiles")?,
                    )
                };
                self.dispatch(
                    pipe,
                    &[wb, self.lookup(x)?, self.lookup(y)?, count_buf],
                    &[],
                    &pc,
                    gx,
                    gy,
                    1,
                )
            }
            MatvecKind::Bf16 if byte_offset.is_multiple_of(2) => {
                let wb = self.weight_buf(weights)?;
                let mut pc = Vec::new();
                pc.extend_from_slice(&as_u32(n_tokens, "gemm n_tokens")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(rows, "gemm rows")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(cols, "gemm cols")?.to_le_bytes());
                pc.extend_from_slice(&u32::from(count.is_some()).to_le_bytes());
                pc.extend_from_slice(&as_u32(byte_offset, "gemm bf16 offset")?.to_le_bytes());
                let count_buf = self.gemm_count_buf(count)?;
                let gx = if self.pipelines.gemm_bf16_coop {
                    rows.div_ceil(16) as u32
                } else {
                    rows as u32
                };
                let gy = if self.pipelines.gemm_bf16_coop {
                    n_tokens.div_ceil(16) as u32
                } else {
                    n_tokens.div_ceil(8) as u32
                };
                self.dispatch(
                    &self.pipelines.gemm_bf16,
                    &[wb, self.lookup(x)?, self.lookup(y)?, count_buf],
                    &[],
                    &pc,
                    gx,
                    gy,
                    1,
                )
            }
            MatvecKind::F32 if byte_offset.is_multiple_of(4) => {
                let wb = self.weight_buf(weights)?;
                let mut pc = Vec::new();
                pc.extend_from_slice(&as_u32(n_tokens, "gemm n_tokens")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(rows, "gemm rows")?.to_le_bytes());
                pc.extend_from_slice(&as_u32(cols, "gemm cols")?.to_le_bytes());
                pc.extend_from_slice(&u32::from(count.is_some()).to_le_bytes());
                pc.extend_from_slice(&as_u32(byte_offset / 4, "gemm f32 offset")?.to_le_bytes());
                let count_buf = self.gemm_count_buf(count)?;
                let gx = if self.pipelines.gemm_coop {
                    rows.div_ceil(16) as u32
                } else {
                    rows as u32
                };
                let gy = if self.pipelines.gemm_coop {
                    n_tokens.div_ceil(16) as u32
                } else {
                    n_tokens as u32
                };
                self.dispatch(
                    &self.pipelines.gemm_f32,
                    &[wb, self.lookup(x)?, self.lookup(y)?, count_buf],
                    &[],
                    &pc,
                    gx,
                    gy,
                    1,
                )
            }
            _ => {
                self.ensure_gemm_scratch(cols, rows)?;
                let xg = self.gemm_x.lock().unwrap();
                let yg = self.gemm_y.lock().unwrap();
                let xs = xg.as_ref().unwrap();
                let ys = yg.as_ref().unwrap();
                for t in 0..n_tokens {
                    self.copy_slice(x, t * cols, xs.as_ref(), 0, cols)?;
                    self.matvec_at(
                        kind,
                        weights,
                        byte_offset,
                        xs.as_ref(),
                        ys.as_ref(),
                        rows,
                        cols,
                    )?;
                    self.copy_slice(ys.as_ref(), 0, y, t * rows, rows)?;
                }
                Ok(())
            }
        }
    }

    fn add(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        self.add_scaled(a, b, out, n, 1.0)
    }

    fn mul(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        let pc = (n as u32).to_le_bytes();
        self.dispatch(
            &self.pipelines.mul_buf,
            &[self.lookup(a)?, self.lookup(b)?, self.lookup(out)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn copy(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize) -> Result<()> {
        self.copy_slice(src, 0, dst, 0, n)
    }

    fn embed(
        &self,
        kind: MatvecKind,
        table: WeightHandle,
        token: u32,
        out: &dyn Buffer,
        dim: usize,
        vocab: usize,
    ) -> Result<()> {
        if token as usize >= vocab {
            return Err(HalError::Shape("embed token out of range".into()));
        }
        let kind_id = match kind {
            MatvecKind::F32 => 0u32,
            MatvecKind::F16 => 1,
            MatvecKind::Bf16 => 2,
            MatvecKind::Q8_0 => 3,
            MatvecKind::Q4K => 4,
            MatvecKind::Q5K => 5,
            MatvecKind::Q6K => 6,
            MatvecKind::Mxfp4 => 7,
        };
        let mut pc = Vec::new();
        pc.extend_from_slice(&(token.saturating_mul(dim as u32)).to_le_bytes());
        pc.extend_from_slice(&(dim as u32).to_le_bytes());
        pc.extend_from_slice(&kind_id.to_le_bytes());
        self.dispatch(
            &self.pipelines.embed_row,
            &[self.weight_buf(table)?, self.lookup(out)?],
            &[],
            &pc,
            dim.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn silu(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let pc = (n as u32).to_le_bytes();
        self.dispatch(
            &self.pipelines.silu_buf,
            &[self.lookup(x)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn scale(&self, x: &dyn Buffer, s: f32, n: usize) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        pc.extend_from_slice(&s.to_le_bytes());
        self.dispatch(
            &self.pipelines.scale_buf,
            &[self.lookup(x)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn write_kv(
        &self,
        k_src: &dyn Buffer,
        v_src: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        layout: redpyre_hal::ops::KvLayout,
    ) -> Result<()> {
        let redpyre_hal::ops::KvLayout {
            n_kv_heads,
            head_dim,
            pos,
            n_tokens,
            max_seq,
        } = layout;
        if pos + n_tokens > max_seq {
            return Err(HalError::Shape("KV overflow".into()));
        }
        let ks = k_src.as_f32_slice()?;
        let vs = v_src.as_f32_slice()?;
        let mut kc = k_cache.as_f32_slice()?;
        let mut vc = v_cache.as_f32_slice()?;
        let stride = n_kv_heads * head_dim;
        for t in 0..n_tokens {
            let dst = (pos + t) * stride;
            let src = t * stride;
            kc[dst..dst + stride].copy_from_slice(&ks[src..src + stride]);
            vc[dst..dst + stride].copy_from_slice(&vs[src..src + stride]);
        }
        k_cache.write_f32(&kc)?;
        v_cache.write_f32(&vc)
    }

    fn axpy(&self, y: &dyn Buffer, x: &dyn Buffer, alpha: f32, n: usize) -> Result<()> {
        self.add_scaled(y, x, y, n, alpha)
    }

    fn sync(&self) -> Result<()> {
        self.alloc.flush()?;
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| HalError::Message(format!("wait idle: {e}")))?;
        }
        Ok(())
    }

    fn rmsnorm_buf(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        self.rmsnorm_rows(x, weight, y, 1, cols, eps)
    }

    fn rmsnorm_rows(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(cols, "rmsnorm cols")?.to_le_bytes());
        pc.extend_from_slice(&eps.to_le_bytes());
        pc.extend_from_slice(&as_u32(rows.max(1), "rmsnorm rows")?.to_le_bytes());
        self.dispatch(
            &self.pipelines.rms_buf,
            &[self.lookup(x)?, self.lookup(weight)?, self.lookup(y)?],
            &[],
            &pc,
            as_u32(rows.max(1), "rmsnorm rows")?,
            1,
            1,
        )
    }

    fn layernorm(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        bias: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        pc.extend_from_slice(&eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.layernorm,
            &[
                self.lookup(x)?,
                self.lookup(weight)?,
                self.lookup(bias)?,
                self.lookup(y)?,
            ],
            &[],
            &pc,
            1,
            1,
            1,
        )
    }

    fn l2norm_heads(&self, x: &dyn Buffer, heads: usize, dim: usize, eps: f32) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(heads as u32).to_le_bytes());
        pc.extend_from_slice(&(dim as u32).to_le_bytes());
        pc.extend_from_slice(&eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.l2,
            &[self.lookup(x)?],
            &[],
            &pc,
            heads as u32,
            1,
            1,
        )
    }

    fn causal_conv_silu(
        &self,
        state: &dyn Buffer,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        y: &dyn Buffer,
        channels: usize,
        k: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(channels as u32).to_le_bytes());
        pc.extend_from_slice(&(k as u32).to_le_bytes());
        let gx = channels.div_ceil(64) as u32;
        self.dispatch(
            &self.pipelines.causal_conv,
            &[
                self.lookup(state)?,
                self.lookup(x)?,
                self.lookup(weight)?,
                self.lookup(y)?,
            ],
            &[],
            &pc,
            gx,
            1,
            1,
        )?;
        self.dispatch(
            &self.pipelines.causal_shift,
            &[self.lookup(state)?, self.lookup(x)?],
            &[],
            &pc,
            gx,
            1,
            1,
        )
    }

    fn gdp_recurrent(
        &self,
        state: &dyn Buffer,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        decay: &dyn Buffer,
        beta: &dyn Buffer,
        out: &dyn Buffer,
        heads: usize,
        dim: usize,
        vdim: usize,
        steps: usize,
    ) -> Result<()> {
        if dim > 128 {
            return Err(HalError::Shape("gdp dim exceeds 128".into()));
        }
        let mut pc = Vec::new();
        for val in [heads as u32, dim as u32, vdim as u32, steps as u32] {
            pc.extend_from_slice(&val.to_le_bytes());
        }
        self.dispatch(
            &self.pipelines.gdp,
            &[
                self.lookup(state)?,
                self.lookup(q)?,
                self.lookup(k)?,
                self.lookup(v)?,
                self.lookup(decay)?,
                self.lookup(beta)?,
                self.lookup(out)?,
            ],
            &[],
            &pc,
            heads as u32,
            1,
            1,
        )
    }

    fn hc_read(
        &self,
        streams: &dyn Buffer,
        weights: &dyn Buffer,
        out: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        self.hc_read_rows(streams, weights, out, n_embd, hc, 1)
    }

    fn hc_read_rows(
        &self,
        streams: &dyn Buffer,
        weights: &dyn Buffer,
        out: &dyn Buffer,
        n_embd: usize,
        hc: usize,
        n_tokens: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n_embd as u32).to_le_bytes());
        pc.extend_from_slice(&(hc as u32).to_le_bytes());
        pc.extend_from_slice(&(n_tokens.max(1) as u32).to_le_bytes());
        self.dispatch(
            &self.pipelines.hc_read,
            &[
                self.lookup(streams)?,
                self.lookup(weights)?,
                self.lookup(out)?,
            ],
            &[],
            &pc,
            n_embd.div_ceil(64) as u32,
            n_tokens.max(1) as u32,
            1,
        )
    }

    fn hc_write(
        &self,
        streams: &dyn Buffer,
        mix: &dyn Buffer,
        write: &dyn Buffer,
        update: &dyn Buffer,
        prev: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        self.hc_write_rows(streams, mix, write, update, prev, n_embd, hc, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_write_rows(
        &self,
        streams: &dyn Buffer,
        mix: &dyn Buffer,
        write: &dyn Buffer,
        update: &dyn Buffer,
        prev: &dyn Buffer,
        n_embd: usize,
        hc: usize,
        n_tokens: usize,
    ) -> Result<()> {
        self.copy_slice(streams, 0, prev, 0, n_embd * hc * n_tokens.max(1))?;
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n_embd as u32).to_le_bytes());
        pc.extend_from_slice(&(hc as u32).to_le_bytes());
        pc.extend_from_slice(&(n_tokens.max(1) as u32).to_le_bytes());
        self.dispatch(
            &self.pipelines.hc_write,
            &[
                self.lookup(streams)?,
                self.lookup(mix)?,
                self.lookup(write)?,
                self.lookup(update)?,
                self.lookup(prev)?,
            ],
            &[],
            &pc,
            n_embd.div_ceil(64) as u32,
            hc as u32,
            n_tokens.max(1) as u32,
        )
    }

    fn relu_sqr_clamp(&self, x: &dyn Buffer, n: usize, scale: f32) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        pc.extend_from_slice(&1u32.to_le_bytes());
        pc.extend_from_slice(&scale.to_le_bytes());
        self.dispatch(
            &self.pipelines.elem,
            &[self.lookup(x)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn sigmoid_inplace(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        pc.extend_from_slice(&0u32.to_le_bytes());
        pc.extend_from_slice(&0f32.to_le_bytes());
        self.dispatch(
            &self.pipelines.elem,
            &[self.lookup(x)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn softplus_decay(
        &self,
        alpha: &dyn Buffer,
        dt_bias: &dyn Buffer,
        a: &dyn Buffer,
        n: usize,
        decay_min: f32,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        pc.extend_from_slice(&decay_min.to_le_bytes());
        self.dispatch(
            &self.pipelines.softplus,
            &[self.lookup(alpha)?, self.lookup(dt_bias)?, self.lookup(a)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_rmsnorm(
        &self,
        x: &dyn Buffer,
        gate: &dyn Buffer,
        weight: &dyn Buffer,
        out: &dyn Buffer,
        heads: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        // `dim` here is the per-head value width (v), and `x` is stored with
        // stride `state_dim` which the shader receives as `dim` in push...
        // The resident path packs x as [heads, v] before this call.
        if dim > 128 {
            return Err(HalError::Shape("gated rmsnorm dim exceeds 128".into()));
        }
        let mut pc = Vec::new();
        pc.extend_from_slice(&(heads as u32).to_le_bytes());
        pc.extend_from_slice(&(dim as u32).to_le_bytes());
        pc.extend_from_slice(&(dim as u32).to_le_bytes());
        pc.extend_from_slice(&eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.gated_rms,
            &[
                self.lookup(x)?,
                self.lookup(gate)?,
                self.lookup(weight)?,
                self.lookup(out)?,
            ],
            &[],
            &pc,
            heads as u32,
            1,
            1,
        )
    }

    fn indexer_scores(
        &self,
        iq: &dyn Buffer,
        ik_cache: &dyn Buffer,
        weights: &dyn Buffer,
        scores: &dyn Buffer,
        heads: usize,
        dim: usize,
        seq: usize,
        scale: f32,
    ) -> Result<()> {
        let mut pc = Vec::new();
        for val in [heads as u32, dim as u32, seq as u32] {
            pc.extend_from_slice(&val.to_le_bytes());
        }
        pc.extend_from_slice(&scale.to_le_bytes());
        let limit_x = self.max_workgroup_count_x.max(1);
        let limit_y = self.max_workgroup_count_y.max(1);
        let gx = (seq as u32).min(limit_x).max(1);
        let gy = (seq as u32).div_ceil(gx);
        if gy > limit_y {
            return Err(HalError::Shape(format!(
                "indexer sequence {seq} exceeds workgroup grid {limit_x}x{limit_y}"
            )));
        }
        pc.extend_from_slice(&gx.to_le_bytes());
        self.dispatch(
            &self.pipelines.indexer,
            &[
                self.lookup(iq)?,
                self.lookup(ik_cache)?,
                self.lookup(weights)?,
                self.lookup(scores)?,
            ],
            &[],
            &pc,
            gx,
            gy,
            1,
        )
    }

    fn topk_indices(
        &self,
        scores: &dyn Buffer,
        indices: &dyn Buffer,
        seq: usize,
        k: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(seq as u32).to_le_bytes());
        pc.extend_from_slice(&(k as u32).to_le_bytes());
        if seq <= 4096 {
            if let Some(pipe) = &self.pipelines.topk_sort {
                return self.dispatch(
                    pipe,
                    &[self.lookup(scores)?, self.lookup(indices)?],
                    &[],
                    &pc,
                    1,
                    1,
                    1,
                );
            }
        }
        self.ensure_topk_taken(seq)?;
        let taken = self.topk_taken.lock().unwrap();
        let taken = taken.as_ref().unwrap();
        let pipe = if self.max_workgroup_invocations >= 256 && self.max_workgroup_x >= 256 {
            &self.pipelines.topk
        } else {
            &self.pipelines.topk_serial
        };
        self.dispatch(
            pipe,
            &[
                self.lookup(scores)?,
                self.lookup(indices)?,
                self.lookup(taken.as_ref())?,
            ],
            &[],
            &pc,
            1,
            1,
            1,
        )
    }

    fn sparse_mqa(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        indices: &dyn Buffer,
        out: &dyn Buffer,
        heads: usize,
        dim: usize,
        k: usize,
    ) -> Result<()> {
        if dim.div_ceil(32) > 8 {
            return Err(HalError::Shape("sparse mqa head dim exceeds 256".into()));
        }
        // Long decode contexts split the key walk across workgroups. Short
        // contexts keep the sequential kernel so the reduction order stays put.
        if k >= 256 {
            let splits = k.div_ceil(32).clamp(8, 64);
            let partial_n = heads.saturating_mul(splits).saturating_mul(dim + 2);
            {
                let mut partial = self
                    .mqa_partial
                    .lock()
                    .map_err(|_| HalError::Message("mqa partial mutex poisoned".into()))?;
                if partial.as_ref().map(|b| b.len_bytes() / 4).unwrap_or(0) < partial_n {
                    if let Some(old) = partial.replace(self.alloc_f32(partial_n)?) {
                        self.alloc.retired.lock().unwrap().push(old);
                    }
                }
            }
            let partial = self.mqa_partial.lock().unwrap();
            let partial = partial.as_ref().unwrap();
            let mut pc = Vec::new();
            for val in [heads as u32, dim as u32, k as u32, splits as u32] {
                pc.extend_from_slice(&val.to_le_bytes());
            }
            self.dispatch(
                &self.pipelines.sparse_mqa_split,
                &[
                    self.lookup(q)?,
                    self.lookup(k_cache)?,
                    self.lookup(v_cache)?,
                    self.lookup(indices)?,
                    self.lookup(partial.as_ref())?,
                ],
                &[],
                &pc,
                heads as u32,
                splits as u32,
                1,
            )?;
            pc.clear();
            for val in [heads as u32, dim as u32, splits as u32] {
                pc.extend_from_slice(&val.to_le_bytes());
            }
            return self.dispatch(
                &self.pipelines.sparse_mqa_merge,
                &[self.lookup(partial.as_ref())?, self.lookup(out)?],
                &[],
                &pc,
                heads as u32,
                1,
                1,
            );
        }
        let mut pc = Vec::new();
        for val in [heads as u32, dim as u32, k as u32] {
            pc.extend_from_slice(&val.to_le_bytes());
        }
        self.dispatch(
            &self.pipelines.sparse_mqa,
            &[
                self.lookup(q)?,
                self.lookup(k_cache)?,
                self.lookup(v_cache)?,
                self.lookup(indices)?,
                self.lookup(out)?,
            ],
            &[],
            &pc,
            heads as u32,
            1,
            1,
        )
    }

    fn write_row(&self, src: &dyn Buffer, cache: &dyn Buffer, row: usize, n: usize) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(row as u32).to_le_bytes());
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        self.dispatch(
            &self.pipelines.write_row,
            &[self.lookup(src)?, self.lookup(cache)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route(
        &self,
        logits: &dyn Buffer,
        bias: &dyn Buffer,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        n_expert: usize,
        n_used: usize,
        bias_on_logits: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<()> {
        if n_expert > 512 {
            return Err(HalError::Shape(format!(
                "moe_route supports at most 512 experts, got {n_expert}"
            )));
        }
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n_expert as u32).to_le_bytes());
        pc.extend_from_slice(&(n_used as u32).to_le_bytes());
        pc.extend_from_slice(&(u32::from(bias_on_logits)).to_le_bytes());
        pc.extend_from_slice(&(u32::from(normalize)).to_le_bytes());
        pc.extend_from_slice(&scale.to_le_bytes());
        pc.extend_from_slice(&1u32.to_le_bytes());
        let pipe = self.moe_route_pipe();
        self.dispatch(
            pipe,
            &[
                self.lookup(logits)?,
                self.lookup(bias)?,
                self.lookup(ids)?,
                self.lookup(weights)?,
            ],
            &[],
            &pc,
            1,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_rows(
        &self,
        logits: &dyn Buffer,
        bias: &dyn Buffer,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        n_tokens: usize,
        n_expert: usize,
        n_used: usize,
        bias_on_logits: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<()> {
        if n_expert > 512 {
            return Err(HalError::Shape(format!(
                "moe_route supports at most 512 experts, got {n_expert}"
            )));
        }
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n_expert as u32).to_le_bytes());
        pc.extend_from_slice(&(n_used as u32).to_le_bytes());
        pc.extend_from_slice(&(u32::from(bias_on_logits)).to_le_bytes());
        pc.extend_from_slice(&(u32::from(normalize)).to_le_bytes());
        pc.extend_from_slice(&scale.to_le_bytes());
        pc.extend_from_slice(&(n_tokens.max(1) as u32).to_le_bytes());
        let pipe = self.moe_route_pipe();
        self.dispatch(
            pipe,
            &[
                self.lookup(logits)?,
                self.lookup(bias)?,
                self.lookup(ids)?,
                self.lookup(weights)?,
            ],
            &[],
            &pc,
            1,
            n_tokens.max(1) as u32,
            1,
        )
    }

    fn matvec_id(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        ids: &dyn Buffer,
        slot: usize,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.dispatch_matvec_id(
            kind, weights, ids, slot, 1, stride, x, y, rows, cols, 0, rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_id_n(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        ids: &dyn Buffer,
        n_slots: usize,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<()> {
        self.dispatch_matvec_id(
            kind, weights, ids, 0, n_slots, stride, x, y, rows, cols, x_stride, y_stride,
        )
    }

    fn add_scaled_slot(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        weights: &dyn Buffer,
        slot: usize,
        out: &dyn Buffer,
        n: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        pc.extend_from_slice(&(slot as u32).to_le_bytes());
        self.dispatch(
            &self.pipelines.add_slot,
            &[
                self.lookup(a)?,
                self.lookup(b)?,
                self.lookup(weights)?,
                self.lookup(out)?,
            ],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_rows(
        &self,
        kind: MatvecKind,
        table: WeightHandle,
        tokens: &dyn Buffer,
        out: &dyn Buffer,
        n_tokens: usize,
        dim: usize,
        vocab: usize,
    ) -> Result<()> {
        let kind_id = match kind {
            MatvecKind::F32 => 0u32,
            MatvecKind::F16 => 1,
            MatvecKind::Bf16 => 2,
            MatvecKind::Q8_0 => 3,
            MatvecKind::Q4K => 4,
            MatvecKind::Q5K => 5,
            MatvecKind::Q6K => 6,
            MatvecKind::Mxfp4 => 7,
        };
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(n_tokens, "embed_rows n_tokens")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(dim, "embed_rows dim")?.to_le_bytes());
        pc.extend_from_slice(&kind_id.to_le_bytes());
        pc.extend_from_slice(&as_u32(vocab, "embed_rows vocab")?.to_le_bytes());
        let n = n_tokens * dim;
        self.dispatch(
            &self.pipelines.embed_rows,
            &[
                self.weight_buf(table)?,
                self.lookup(tokens)?,
                self.lookup(out)?,
            ],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn pack_heads(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        heads: usize,
        src_dim: usize,
        dst_dim: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        for v in [heads as u32, src_dim as u32, dst_dim as u32] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let n = heads * dst_dim;
        self.dispatch(
            &self.pipelines.pack_heads,
            &[self.lookup(src)?, self.lookup(dst)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn fill_zero(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let pc = (n as u32).to_le_bytes();
        self.dispatch(
            &self.pipelines.fill_zero,
            &[self.lookup(x)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn fill_iota(&self, indices: &dyn Buffer, n: usize) -> Result<()> {
        let pc = (n as u32).to_le_bytes();
        self.dispatch(
            &self.pipelines.fill_iota,
            &[self.lookup(indices)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn fill_streams(
        &self,
        streams: &dyn Buffer,
        x: &dyn Buffer,
        n_embd: usize,
        hc: usize,
    ) -> Result<()> {
        self.fill_streams_rows(streams, x, n_embd, hc, 1)
    }

    fn fill_streams_rows(
        &self,
        streams: &dyn Buffer,
        x: &dyn Buffer,
        n_embd: usize,
        hc: usize,
        n_tokens: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n_embd as u32).to_le_bytes());
        pc.extend_from_slice(&(hc as u32).to_le_bytes());
        pc.extend_from_slice(&(n_tokens.max(1) as u32).to_le_bytes());
        self.dispatch(
            &self.pipelines.fill,
            &[self.lookup(streams)?, self.lookup(x)?],
            &[],
            &pc,
            n_embd.div_ceil(64) as u32,
            n_tokens.max(1) as u32,
            1,
        )
    }

    fn add_scaled(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        out: &dyn Buffer,
        n: usize,
        scale_b: f32,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&(n as u32).to_le_bytes());
        pc.extend_from_slice(&scale_b.to_le_bytes());
        self.dispatch(
            &self.pipelines.add_buf,
            &[self.lookup(a)?, self.lookup(b)?, self.lookup(out)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn copy_slice(
        &self,
        src: &dyn Buffer,
        src_off: usize,
        dst: &dyn Buffer,
        dst_off: usize,
        n: usize,
    ) -> Result<()> {
        self.copy_transfer(src, src_off, dst, dst_off, n)
    }

    fn concat_eh_rows(
        &self,
        e: &dyn Buffer,
        h: &dyn Buffer,
        cat: &dyn Buffer,
        n_tokens: usize,
        n_embd: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(n_tokens, "concat tokens")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(n_embd, "concat embd")?.to_le_bytes());
        if n_tokens == 0 || n_embd == 0 {
            return Ok(());
        }
        self.dispatch(
            &self.pipelines.concat_eh,
            &[self.lookup(e)?, self.lookup(h)?, self.lookup(cat)?],
            &[self.lookup(cat)?],
            &pc,
            as_u32(n_embd.div_ceil(64), "concat cols")?,
            as_u32(n_tokens, "concat tokens")?,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_rows(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        count: &dyn Buffer,
        n: usize,
        dim: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(n, "gather n")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(dim, "gather dim")?.to_le_bytes());
        pc.extend_from_slice(&1u32.to_le_bytes());
        let total = n.saturating_mul(dim);
        self.dispatch(
            &self.pipelines.gather_rows,
            &[
                self.lookup(src)?,
                self.lookup(idx)?,
                self.lookup(dst)?,
                self.lookup(count)?,
            ],
            &[],
            &pc,
            total.div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_add_rows(
        &self,
        dst: &dyn Buffer,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        scale: &dyn Buffer,
        count: &dyn Buffer,
        n: usize,
        dim: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(n, "scatter n")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(dim, "scatter dim")?.to_le_bytes());
        let dst_rows = (dst.len_bytes() / 4 / dim.max(1)).max(1);
        pc.extend_from_slice(&as_u32(dst_rows, "scatter dst_rows")?.to_le_bytes());
        let total = dst_rows.saturating_mul(dim);
        self.dispatch(
            &self.pipelines.scatter_add_rows,
            &[
                self.lookup(dst)?,
                self.lookup(src)?,
                self.lookup(idx)?,
                self.lookup(scale)?,
                self.lookup(count)?,
            ],
            &[],
            &pc,
            total.div_ceil(64) as u32,
            1,
            1,
        )
    }

    fn add_scaled_slots(
        &self,
        down: &dyn Buffer,
        weights: &dyn Buffer,
        out: &dyn Buffer,
        n: usize,
        n_slots: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(n, "add slots n")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(n_slots, "add slots")?.to_le_bytes());
        self.dispatch(
            &self.pipelines.add_slots,
            &[self.lookup(down)?, self.lookup(weights)?, self.lookup(out)?],
            &[],
            &pc,
            n.div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_pack(
        &self,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        tok: &dyn Buffer,
        scale: &dyn Buffer,
        count: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        expert: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(n_tokens, "moe pack tokens")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(n_used, "moe pack used")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(expert, "moe pack expert")?.to_le_bytes());
        self.dispatch(
            &self.pipelines.moe_pack,
            &[
                self.lookup(ids)?,
                self.lookup(weights)?,
                self.lookup(tok)?,
                self.lookup(scale)?,
                self.lookup(count)?,
            ],
            &[],
            &pc,
            1,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_pack_all(
        &self,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        tok: &dyn Buffer,
        scale: &dyn Buffer,
        expert: &dyn Buffer,
        slot_row: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        n_expert: usize,
    ) -> Result<()> {
        self.pack_all_experts(
            ids, weights, tok, scale, expert, slot_row, n_tokens, n_used, n_expert, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_pack_all_distinct(
        &self,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        tok: &dyn Buffer,
        scale: &dyn Buffer,
        expert: &dyn Buffer,
        slot_row: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        n_expert: usize,
    ) -> Result<()> {
        // Production routing (`moe_route` / `moe_route_rows`) never repeats an
        // expert inside one token, so each expert run is at most `n_tokens`.
        self.pack_all_experts(
            ids, weights, tok, scale, expert, slot_row, n_tokens, n_used, n_expert, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_grouped(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        expert: &dyn Buffer,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        n_tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let pipe = match kind {
            MatvecKind::Mxfp4 => &self.pipelines.gemm_mxfp4_g,
            MatvecKind::Q8_0 => &self.pipelines.gemm_q8_g,
            MatvecKind::F32 => &self.pipelines.gemm_f32_g,
            MatvecKind::Bf16 => &self.pipelines.gemm_bf16_g,
            _ => {
                return Err(HalError::Message(
                    "grouped expert GEMM supports F32, BF16, Q8_0, and MXFP4".into(),
                ))
            }
        };
        let stride_units = if kind == MatvecKind::F32 {
            stride / 4
        } else {
            stride
        };
        let packed_cookie = *self
            .moe_pack_cookie
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))?;
        let packed_tokens = *self
            .moe_pack_tokens
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))?;
        let packed_experts = *self
            .moe_pack_experts
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))?;
        let packed_prompt = *self
            .moe_pack_prompt
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))?;
        let weight_bytes = if matches!(kind, MatvecKind::Mxfp4 | MatvecKind::Q8_0) {
            self.weight_nbytes(weights)?
        } else {
            0
        };
        let bytes_ok = !matches!(kind, MatvecKind::Mxfp4 | MatvecKind::Q8_0)
            || (stride > 0
                && weight_bytes <= u32::MAX as usize
                && weight_bytes.is_multiple_of(stride)
                && packed_experts > 0
                && weight_bytes / stride == packed_experts);
        // `n_tokens` here is packed rows (`prompt * n_expert_used`). Gate on
        // average tokens per expert so a 22-token prompt with 128 experts stays
        // off the cooperative path. Trace and dispatch share this boolean.
        let packed_ready = packed_cookie == Some(expert.cookie())
            && packed_tokens == n_tokens
            && packed_experts > 0
            && n_tokens > 64
            && n_tokens >= packed_experts.saturating_mul(8)
            && cols > 0
            && cols.is_multiple_of(32)
            && stride > 0
            && bytes_ok;
        let expert_coop =
            kind == MatvecKind::Mxfp4 && self.mxfp4_grouped_coop_enabled() && packed_ready;
        let q8_expert_coop =
            kind == MatvecKind::Q8_0 && self.q8_grouped_coop_enabled() && packed_ready;
        // Gate on the cooperative path actually being taken, not merely on
        // `packed_ready`: when the grouped coop kernels are unavailable
        // (no coopmat, or REDPYRE_NO_COOPMAT=1) a packed 65..=128 row batch
        // still gets the tiled grouped-batch kernels instead of scalar.
        let use_batch = n_tokens <= 128
            && !(expert_coop || q8_expert_coop)
            && matches!(kind, MatvecKind::Mxfp4 | MatvecKind::Q8_0);
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            let mxfp4_path = if use_batch && kind == MatvecKind::Mxfp4 {
                "batch"
            } else if expert_coop {
                "expert_coop"
            } else {
                "scalar"
            };
            let q8_path = if use_batch && kind == MatvecKind::Q8_0 {
                "batch"
            } else if q8_expert_coop {
                "expert_coop"
            } else {
                "scalar"
            };
            eprintln!(
                "redpyre gemm mxfp4_path={} q8_grouped_path={} bf16_path=f32 f32_path={} mxfp4_coop_used={} bf16_coop_used=0",
                mxfp4_path,
                q8_path,
                if self.pipelines.gemm_coop { "coop" } else { "fallback" },
                u8::from(expert_coop)
            );
        }
        // Keep the PR #5 small-batch grouped kernels for decode / MTP verify.
        if use_batch {
            let pipe = if kind == MatvecKind::Mxfp4 {
                &self.pipelines.gemm_mxfp4_g_batch
            } else {
                &self.pipelines.gemm_q8_g_batch
            };
            let mut pc: Vec<u8> = Vec::new();
            for v in [n_tokens, rows, cols, stride_units] {
                pc.extend_from_slice(&as_u32(v, "grouped batch gemm")?.to_le_bytes());
            }
            return self.dispatch(
                pipe,
                &[
                    self.weight_buf(weights)?,
                    self.lookup(x)?,
                    self.lookup(y)?,
                    self.lookup(expert)?,
                ],
                &[self.lookup(y)?],
                &pc,
                as_u32(rows, "grouped batch rows")?,
                as_u32(n_tokens.div_ceil(8), "grouped batch tiles")?,
                1,
            );
        }
        if expert_coop || q8_expert_coop {
            let counts = self.moe_counts.lock().unwrap();
            let offsets = self.moe_offsets.lock().unwrap();
            let counts = counts.as_ref().unwrap();
            let offsets = offsets.as_ref().unwrap();
            let mut pc: Vec<u8> = Vec::new();
            for v in [rows, cols, stride_units, packed_experts] {
                pc.extend_from_slice(&as_u32(v, "expert coop gemm")?.to_le_bytes());
            }
            let pipe = if expert_coop {
                self.pipelines.gemm_mxfp4_g_coop.as_ref().unwrap()
            } else {
                self.pipelines.gemm_q8_g_coop.as_ref().unwrap()
            };
            // `moe_pack_all_distinct` records the prompt length because each
            // token selects an expert at most once. Generic `moe_pack_all`
            // leaves that bound at 0, so z covers every packed row.
            let z_tokens = if packed_prompt > 0 {
                packed_prompt.min(n_tokens)
            } else {
                n_tokens
            };
            return self.dispatch(
                pipe,
                &[
                    self.weight_buf(weights)?,
                    self.lookup(x)?,
                    self.lookup(y)?,
                    self.lookup(counts.as_ref())?,
                    self.lookup(offsets.as_ref())?,
                ],
                &[],
                &pc,
                as_u32(rows.div_ceil(64), "expert coop rows")?,
                as_u32(packed_experts, "expert coop experts")?,
                as_u32(z_tokens.div_ceil(64), "expert coop tokens")?,
            );
        }
        let chunk = 1024usize;
        let mut tok_base = 0usize;
        while tok_base < n_tokens {
            let n = (n_tokens - tok_base).min(chunk);
            let mut pc: Vec<u8> = Vec::new();
            for v in [n_tokens, rows, cols, stride_units, tok_base] {
                pc.extend_from_slice(&as_u32(v, "grouped gemm")?.to_le_bytes());
            }
            let gy = if kind == MatvecKind::F32 || kind == MatvecKind::Bf16 {
                n as u32
            } else {
                n.div_ceil(8) as u32
            };
            let gx = rows as u32;
            self.dispatch(
                pipe,
                &[
                    self.weight_buf(weights)?,
                    self.lookup(x)?,
                    self.lookup(y)?,
                    self.lookup(expert)?,
                ],
                &[],
                &pc,
                gx,
                gy,
                1,
            )?;
            tok_base += n;
        }
        Ok(())
    }

    fn gather_exact(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        dim: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(n, "gather n")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(dim, "gather dim")?.to_le_bytes());
        pc.extend_from_slice(&0u32.to_le_bytes());
        let total = n.saturating_mul(dim);
        self.dispatch(
            &self.pipelines.gather_rows,
            &[
                self.lookup(src)?,
                self.lookup(idx)?,
                self.lookup(dst)?,
                self.lookup(dst)?,
            ],
            &[],
            &pc,
            total.div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_combine(
        &self,
        down: &dyn Buffer,
        slot_row: &dyn Buffer,
        scale: &dyn Buffer,
        routed: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        dim: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        for v in [n_tokens, n_used, dim] {
            pc.extend_from_slice(&as_u32(v, "moe combine")?.to_le_bytes());
        }
        self.dispatch(
            &self.pipelines.moe_combine,
            &[
                self.lookup(down)?,
                self.lookup(slot_row)?,
                self.lookup(scale)?,
                self.lookup(routed)?,
            ],
            &[],
            &pc,
            (n_tokens * dim).div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdp_prefill(
        &self,
        conv: &dyn Buffer,
        ssm: &dyn Buffer,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        alpha: &dyn Buffer,
        beta: &dyn Buffer,
        gate: &dyn Buffer,
        conv_w: &dyn Buffer,
        dt: &dyn Buffer,
        a: &dyn Buffer,
        norm: &dyn Buffer,
        conv_tmp: &dyn Buffer,
        gated: &dyn Buffer,
        n_tokens: usize,
        heads: usize,
        dim: usize,
        vdim: usize,
        ranks: usize,
        conv_k: usize,
        decay_min: f32,
        eps: f32,
        rms_eps: f32,
    ) -> Result<bool> {
        if dim > 128 || vdim > 128 {
            return Ok(false);
        }
        let trace = std::env::var_os("REDPYRE_STAGE_TRACE").is_some();
        let mut mark = std::time::Instant::now();
        let qn = heads * dim;
        let kn = ranks * heads * dim;
        let vn = ranks * heads * vdim;
        let channels = qn + kn + vn;
        if n_tokens == 1 && conv_k > 0 {
            let mut pc = Vec::new();
            for val in [heads, dim, vdim, ranks, conv_k] {
                pc.extend_from_slice(&as_u32(val, "gdp decode front")?.to_le_bytes());
            }
            pc.extend_from_slice(&eps.to_le_bytes());
            pc.extend_from_slice(&decay_min.to_le_bytes());
            let groups = heads + ranks * heads + ranks * heads;
            self.dispatch(
                &self.pipelines.gdp_decode_front,
                &[
                    self.lookup(conv)?,
                    self.lookup(q)?,
                    self.lookup(k)?,
                    self.lookup(v)?,
                    self.lookup(conv_w)?,
                    self.lookup(q)?,
                    self.lookup(k)?,
                    self.lookup(v)?,
                    self.lookup(alpha)?,
                    self.lookup(dt)?,
                    self.lookup(a)?,
                ],
                &[],
                &pc,
                groups as u32,
                1,
                1,
            )?;
            if trace {
                self.sync()?;
                eprintln!(
                    "redpyre gdp front_ms={:.3}",
                    mark.elapsed().as_secs_f64() * 1000.0
                );
            }
            let (pipe, gy) = if dim == 128 {
                (&self.pipelines.gdp_scan, 4u32)
            } else {
                (&self.pipelines.gdp_scan_generic, 1u32)
            };
            let mut pc = Vec::new();
            for val in [n_tokens, heads, dim, vdim, ranks, 0] {
                pc.extend_from_slice(&as_u32(val, "gdp scan")?.to_le_bytes());
            }
            self.dispatch(
                pipe,
                &[
                    self.lookup(ssm)?,
                    self.lookup(q)?,
                    self.lookup(k)?,
                    self.lookup(v)?,
                    self.lookup(alpha)?,
                    self.lookup(beta)?,
                    self.lookup(conv_tmp)?,
                ],
                &[],
                &pc,
                heads as u32,
                gy,
                1,
            )?;
            pc.clear();
            for val in [n_tokens, heads, dim, vdim] {
                pc.extend_from_slice(&as_u32(val, "gdp post")?.to_le_bytes());
            }
            pc.extend_from_slice(&rms_eps.to_le_bytes());
            self.dispatch(
                &self.pipelines.gdp_post,
                &[
                    self.lookup(conv_tmp)?,
                    self.lookup(gate)?,
                    self.lookup(norm)?,
                    self.lookup(gated)?,
                ],
                &[],
                &pc,
                heads as u32,
                n_tokens as u32,
                1,
            )?;
            return Ok(true);
        }
        let mut tok0 = 0usize;
        while tok0 < n_tokens {
            let mut pc = Vec::new();
            for v in [n_tokens, qn, kn, vn, conv_k, tok0] {
                pc.extend_from_slice(&as_u32(v, "gdp conv")?.to_le_bytes());
            }
            self.dispatch(
                &self.pipelines.gdp_conv,
                &[
                    self.lookup(conv)?,
                    self.lookup(q)?,
                    self.lookup(k)?,
                    self.lookup(v)?,
                    self.lookup(conv_w)?,
                    self.lookup(conv_tmp)?,
                ],
                &[],
                &pc,
                channels.div_ceil(64) as u32,
                1,
                1,
            )?;
            tok0 += 32;
        }
        if trace {
            self.sync()?;
            eprintln!(
                "redpyre gdp conv_ms={:.3}",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        let mut pc = Vec::new();
        for val in [n_tokens, heads, dim, vdim, ranks] {
            pc.extend_from_slice(&as_u32(val, "gdp prep")?.to_le_bytes());
        }
        pc.extend_from_slice(&eps.to_le_bytes());
        let gx = heads + ranks * heads + ranks * heads;
        self.dispatch(
            &self.pipelines.gdp_prep,
            &[
                self.lookup(conv_tmp)?,
                self.lookup(q)?,
                self.lookup(k)?,
                self.lookup(v)?,
            ],
            &[],
            &pc,
            gx as u32,
            n_tokens as u32,
            1,
        )?;
        if trace {
            self.sync()?;
            eprintln!(
                "redpyre gdp prep_ms={:.3}",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        self.softplus_decay(alpha, dt, a, n_tokens * heads, decay_min)?;
        if trace {
            self.sync()?;
            eprintln!(
                "redpyre gdp softplus_ms={:.3}",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        let mut tok0 = 0usize;
        while tok0 < n_tokens {
            let mut pc = Vec::new();
            for val in [n_tokens, heads, dim, vdim, ranks, tok0] {
                pc.extend_from_slice(&as_u32(val, "gdp scan")?.to_le_bytes());
            }
            let (pipe, gy) = if dim == 128 {
                (&self.pipelines.gdp_scan, 4u32)
            } else {
                (&self.pipelines.gdp_scan_generic, 1u32)
            };
            self.dispatch(
                pipe,
                &[
                    self.lookup(ssm)?,
                    self.lookup(q)?,
                    self.lookup(k)?,
                    self.lookup(v)?,
                    self.lookup(alpha)?,
                    self.lookup(beta)?,
                    self.lookup(conv_tmp)?,
                ],
                &[],
                &pc,
                heads as u32,
                gy,
                1,
            )?;
            tok0 += 32;
        }
        if trace {
            self.sync()?;
            eprintln!(
                "redpyre gdp scan_ms={:.3}",
                mark.elapsed().as_secs_f64() * 1000.0
            );
            mark = std::time::Instant::now();
        }
        pc.clear();
        for val in [n_tokens, heads, dim, vdim] {
            pc.extend_from_slice(&as_u32(val, "gdp post")?.to_le_bytes());
        }
        pc.extend_from_slice(&rms_eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.gdp_post,
            &[
                self.lookup(conv_tmp)?,
                self.lookup(gate)?,
                self.lookup(norm)?,
                self.lookup(gated)?,
            ],
            &[],
            &pc,
            heads as u32,
            n_tokens as u32,
            1,
        )?;
        if trace {
            self.sync()?;
            eprintln!(
                "redpyre gdp post_ms={:.3}",
                mark.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdp_prefill_record(
        &self,
        conv: &dyn Buffer,
        ssm: &dyn Buffer,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        alpha: &dyn Buffer,
        beta: &dyn Buffer,
        gate: &dyn Buffer,
        conv_w: &dyn Buffer,
        dt: &dyn Buffer,
        a: &dyn Buffer,
        norm: &dyn Buffer,
        conv_tmp: &dyn Buffer,
        gated: &dyn Buffer,
        n_tokens: usize,
        heads: usize,
        dim: usize,
        vdim: usize,
        ranks: usize,
        conv_k: usize,
        decay_min: f32,
        eps: f32,
        rms_eps: f32,
        conv_ckpt: Option<&dyn Buffer>,
        ssm_ckpt: Option<&dyn Buffer>,
        conv_n: usize,
        ssm_n: usize,
    ) -> Result<bool> {
        if conv_ckpt.is_none() || ssm_ckpt.is_none() || n_tokens == 0 {
            return self.gdp_prefill(
                conv, ssm, q, k, v, alpha, beta, gate, conv_w, dt, a, norm, conv_tmp, gated,
                n_tokens, heads, dim, vdim, ranks, conv_k, decay_min, eps, rms_eps,
            );
        }
        // Checkpoints were requested: never fall back to an unrecorded prefill.
        // Record every token slot, including n_tokens > 8 (draft_tokens >= 8).
        if dim > 128 || vdim > 128 {
            return Ok(false);
        }
        let conv_ckpt = conv_ckpt.unwrap();
        let ssm_ckpt = ssm_ckpt.unwrap();
        let qn = heads * dim;
        let kn = ranks * heads * dim;
        let vn = ranks * heads * vdim;
        let channels = qn + kn + vn;
        for t in 0..n_tokens {
            let mut pc = Vec::new();
            for v in [t + 1, qn, kn, vn, conv_k, t] {
                pc.extend_from_slice(&as_u32(v, "gdp conv ckpt")?.to_le_bytes());
            }
            self.dispatch(
                &self.pipelines.gdp_conv,
                &[
                    self.lookup(conv)?,
                    self.lookup(q)?,
                    self.lookup(k)?,
                    self.lookup(v)?,
                    self.lookup(conv_w)?,
                    self.lookup(conv_tmp)?,
                ],
                &[],
                &pc,
                channels.div_ceil(64) as u32,
                1,
                1,
            )?;
            self.copy_slice(conv, 0, conv_ckpt, t * conv_n, conv_n)?;
        }
        let mut pc = Vec::new();
        for val in [n_tokens, heads, dim, vdim, ranks] {
            pc.extend_from_slice(&as_u32(val, "gdp prep")?.to_le_bytes());
        }
        pc.extend_from_slice(&eps.to_le_bytes());
        let gx = heads + ranks * heads + ranks * heads;
        self.dispatch(
            &self.pipelines.gdp_prep,
            &[
                self.lookup(conv_tmp)?,
                self.lookup(q)?,
                self.lookup(k)?,
                self.lookup(v)?,
            ],
            &[],
            &pc,
            gx as u32,
            n_tokens as u32,
            1,
        )?;
        self.softplus_decay(alpha, dt, a, n_tokens * heads, decay_min)?;
        let (pipe, gy) = if dim == 128 {
            (&self.pipelines.gdp_scan, 4u32)
        } else {
            (&self.pipelines.gdp_scan_generic, 1u32)
        };
        for t in 0..n_tokens {
            let mut pc = Vec::new();
            for val in [t + 1, heads, dim, vdim, ranks, t] {
                pc.extend_from_slice(&as_u32(val, "gdp scan ckpt")?.to_le_bytes());
            }
            self.dispatch(
                pipe,
                &[
                    self.lookup(ssm)?,
                    self.lookup(q)?,
                    self.lookup(k)?,
                    self.lookup(v)?,
                    self.lookup(alpha)?,
                    self.lookup(beta)?,
                    self.lookup(conv_tmp)?,
                ],
                &[],
                &pc,
                heads as u32,
                gy,
                1,
            )?;
            self.copy_slice(ssm, 0, ssm_ckpt, t * ssm_n, ssm_n)?;
        }
        pc.clear();
        for val in [n_tokens, heads, dim, vdim] {
            pc.extend_from_slice(&as_u32(val, "gdp post")?.to_le_bytes());
        }
        pc.extend_from_slice(&rms_eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.gdp_post,
            &[
                self.lookup(conv_tmp)?,
                self.lookup(gate)?,
                self.lookup(norm)?,
                self.lookup(gated)?,
            ],
            &[],
            &pc,
            heads as u32,
            n_tokens as u32,
            1,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn mqa_prefill(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        v_cache: &dyn Buffer,
        iq: &dyn Buffer,
        ik: &dyn Buffer,
        iw: &dyn Buffer,
        out: &dyn Buffer,
        n_tokens: usize,
        start: usize,
        heads: usize,
        dim: usize,
        idx_heads: usize,
        idx_dim: usize,
        top_k: usize,
        scale: f32,
    ) -> Result<bool> {
        if top_k > 2048
            || dim > 256
            || self.max_workgroup_invocations < 256
            || self.max_workgroup_x < 256
        {
            return Ok(false);
        }
        let max_kv = start + n_tokens;
        let use_sel = max_kv > top_k;
        self.ensure_mqa_scratch(n_tokens, max_kv, top_k)?;
        let scores = self.mqa_scores.lock().unwrap();
        let indices = self.mqa_indices.lock().unwrap();
        let scores = scores.as_ref().unwrap();
        let indices = indices.as_ref().unwrap();
        if use_sel {
            let mut pc = Vec::new();
            for v in [n_tokens, start, idx_heads, idx_dim, max_kv] {
                pc.extend_from_slice(&as_u32(v, "indexer rows")?.to_le_bytes());
            }
            pc.extend_from_slice(&scale.to_le_bytes());
            let total = n_tokens.saturating_mul(max_kv);
            let groups = total.div_ceil(64) as u32;
            let gx = groups.min(65535);
            let gy = groups.div_ceil(gx.max(1));
            pc.extend_from_slice(&gx.to_le_bytes());
            self.dispatch(
                &self.pipelines.indexer_rows,
                &[
                    self.lookup(iq)?,
                    self.lookup(ik)?,
                    self.lookup(iw)?,
                    self.lookup(scores.as_ref())?,
                ],
                &[],
                &pc,
                gx,
                gy,
                1,
            )?;
            pc.clear();
            for v in [n_tokens, start, top_k, max_kv] {
                pc.extend_from_slice(&as_u32(v, "topk rows")?.to_le_bytes());
            }
            self.ensure_topk_taken(n_tokens.saturating_mul(max_kv))?;
            let taken = self.topk_taken.lock().unwrap();
            let taken = taken.as_ref().unwrap();
            self.dispatch(
                &self.pipelines.topk_rows,
                &[
                    self.lookup(scores.as_ref())?,
                    self.lookup(indices.as_ref())?,
                    self.lookup(taken.as_ref())?,
                ],
                &[],
                &pc,
                n_tokens as u32,
                1,
                1,
            )?;
        }
        let mut tok0 = 0usize;
        while tok0 < n_tokens {
            let chunk = (n_tokens - tok0).min(64);
            let mut pc = Vec::new();
            for v in [
                n_tokens,
                start,
                heads,
                dim,
                top_k,
                tok0,
                usize::from(use_sel),
            ] {
                pc.extend_from_slice(&as_u32(v, "mqa prefill")?.to_le_bytes());
            }
            self.dispatch(
                &self.pipelines.mqa_prefill,
                &[
                    self.lookup(q)?,
                    self.lookup(k_cache)?,
                    self.lookup(v_cache)?,
                    self.lookup(indices.as_ref())?,
                    self.lookup(out)?,
                ],
                &[],
                &pc,
                heads as u32,
                chunk as u32,
                1,
            )?;
            tok0 += chunk;
        }
        Ok(true)
    }

    fn write_rows(
        &self,
        src: &dyn Buffer,
        cache: &dyn Buffer,
        n_tokens: usize,
        start: usize,
        dim: usize,
    ) -> Result<()> {
        let mut pc = Vec::new();
        for v in [n_tokens, start, dim] {
            pc.extend_from_slice(&as_u32(v, "write rows")?.to_le_bytes());
        }
        self.dispatch(
            &self.pipelines.write_rows,
            &[self.lookup(src)?, self.lookup(cache)?],
            &[],
            &pc,
            (n_tokens * dim).div_ceil(64) as u32,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn layernorm_rows(
        &self,
        x: &dyn Buffer,
        weight: &dyn Buffer,
        bias: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        let mut pc = Vec::new();
        pc.extend_from_slice(&as_u32(rows, "ln rows")?.to_le_bytes());
        pc.extend_from_slice(&as_u32(n, "ln n")?.to_le_bytes());
        pc.extend_from_slice(&eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.ln_rows,
            &[
                self.lookup(x)?,
                self.lookup(weight)?,
                self.lookup(bias)?,
                self.lookup(y)?,
            ],
            &[],
            &pc,
            rows as u32,
            1,
            1,
        )
    }
}

impl VulkanBackend {
    #[allow(clippy::too_many_arguments)]
    fn pack_all_experts(
        &self,
        ids: &dyn Buffer,
        weights: &dyn Buffer,
        tok: &dyn Buffer,
        scale: &dyn Buffer,
        expert: &dyn Buffer,
        slot_row: &dyn Buffer,
        n_tokens: usize,
        n_used: usize,
        n_expert: usize,
        distinct_per_token: bool,
    ) -> Result<()> {
        self.ensure_moe_meta(n_expert)?;
        let counts = self.moe_counts.lock().unwrap();
        let offsets = self.moe_offsets.lock().unwrap();
        let counts = counts.as_ref().unwrap();
        let offsets = offsets.as_ref().unwrap();
        let mut pc = Vec::new();
        for v in [n_tokens, n_used, n_expert, 0] {
            pc.extend_from_slice(&as_u32(v, "moe pack")?.to_le_bytes());
        }
        self.dispatch(
            &self.pipelines.moe_pack_all,
            &[
                self.lookup(ids)?,
                self.lookup(weights)?,
                self.lookup(tok)?,
                self.lookup(scale)?,
                self.lookup(expert)?,
                self.lookup(slot_row)?,
                self.lookup(counts.as_ref())?,
                self.lookup(offsets.as_ref())?,
            ],
            &[],
            &pc,
            n_expert.max(1) as u32,
            1,
            1,
        )?;
        let pc1 = as_u32(n_expert, "moe prefix")?.to_le_bytes();
        self.dispatch(
            &self.pipelines.moe_prefix,
            &[
                self.lookup(counts.as_ref())?,
                self.lookup(offsets.as_ref())?,
            ],
            &[],
            &pc1,
            1,
            1,
            1,
        )?;
        pc.clear();
        for v in [n_tokens, n_used, n_expert, 1] {
            pc.extend_from_slice(&as_u32(v, "moe pack")?.to_le_bytes());
        }
        self.dispatch(
            &self.pipelines.moe_pack_all,
            &[
                self.lookup(ids)?,
                self.lookup(weights)?,
                self.lookup(tok)?,
                self.lookup(scale)?,
                self.lookup(expert)?,
                self.lookup(slot_row)?,
                self.lookup(counts.as_ref())?,
                self.lookup(offsets.as_ref())?,
            ],
            &[],
            &pc,
            n_expert.max(1) as u32,
            1,
            1,
        )?;
        *self
            .moe_pack_cookie
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))? =
            Some(expert.cookie());
        *self
            .moe_pack_tokens
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))? =
            n_tokens.saturating_mul(n_used);
        *self
            .moe_pack_experts
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))? = n_expert;
        // Generic packs may repeat an expert inside one token, so the only
        // sound z bound is the packed row count. A distinct-per-token pack
        // records the prompt length instead.
        *self
            .moe_pack_prompt
            .lock()
            .map_err(|_| HalError::Message("moe pack mutex poisoned".into()))? =
            if distinct_per_token { n_tokens } else { 0 };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_moe_meta(&self, n_expert: usize) -> Result<()> {
        let n = n_expert.max(1);
        let mut counts = self
            .moe_counts
            .lock()
            .map_err(|_| HalError::Message("moe counts mutex poisoned".into()))?;
        let mut offsets = self
            .moe_offsets
            .lock()
            .map_err(|_| HalError::Message("moe offsets mutex poisoned".into()))?;
        let want = n.max(512);
        if counts.as_ref().map(|b| b.len_bytes() / 4).unwrap_or(0) < want {
            *counts = Some(self.alloc_f32(want)?);
            *offsets = Some(self.alloc_f32(want)?);
        }
        Ok(())
    }

    fn ensure_topk_taken(&self, n: usize) -> Result<()> {
        let mut taken = self
            .topk_taken
            .lock()
            .map_err(|_| HalError::Message("topk taken mutex poisoned".into()))?;
        if taken.as_ref().map(|b| b.len_bytes() / 4).unwrap_or(0) < n.max(1) {
            if let Some(old) = taken.replace(self.alloc_f32(n.max(1))?) {
                self.alloc.retired.lock().unwrap().push(old);
            }
        }
        Ok(())
    }

    fn ensure_mqa_scratch(&self, n_tokens: usize, max_kv: usize, top_k: usize) -> Result<()> {
        let score_n = n_tokens.saturating_mul(max_kv).max(1);
        let index_n = n_tokens.saturating_mul(top_k.max(1)).max(1);
        let mut scores = self
            .mqa_scores
            .lock()
            .map_err(|_| HalError::Message("mqa scores mutex poisoned".into()))?;
        let mut indices = self
            .mqa_indices
            .lock()
            .map_err(|_| HalError::Message("mqa indices mutex poisoned".into()))?;
        if scores.as_ref().map(|b| b.len_bytes() / 4).unwrap_or(0) < score_n {
            if let Some(old) = scores.replace(self.alloc_f32(score_n)?) {
                self.alloc.retired.lock().unwrap().push(old);
            }
        }
        if indices.as_ref().map(|b| b.len_bytes() / 4).unwrap_or(0) < index_n {
            if let Some(old) = indices.replace(self.alloc_f32(index_n)?) {
                self.alloc.retired.lock().unwrap().push(old);
            }
        }
        Ok(())
    }

    fn moe_route_pipe(&self) -> &Pipe {
        if self.max_workgroup_invocations >= 512 && self.max_workgroup_x >= 512 {
            if let Some(pipe) = &self.pipelines.moe_route {
                return pipe;
            }
        }
        &self.pipelines.moe_route_serial
    }

    fn gemm_count_buf(&self, count: Option<&dyn Buffer>) -> Result<vk::Buffer> {
        if let Some(count) = count {
            return self.lookup(count);
        }
        let mut slot = self
            .gemm_count
            .lock()
            .map_err(|_| HalError::Message("gemm count mutex poisoned".into()))?;
        if slot.is_none() {
            *slot = Some(self.alloc_f32(1)?);
        }
        self.lookup(slot.as_ref().unwrap().as_ref())
    }

    fn ensure_gemm_scratch(&self, cols: usize, rows: usize) -> Result<()> {
        let mut x = self
            .gemm_x
            .lock()
            .map_err(|_| HalError::Message("gemm scratch mutex poisoned".into()))?;
        let mut y = self
            .gemm_y
            .lock()
            .map_err(|_| HalError::Message("gemm scratch mutex poisoned".into()))?;
        if x.as_ref().map(|b| b.len_bytes() / 4).unwrap_or(0) < cols {
            *x = Some(self.alloc_f32(cols)?);
        }
        if y.as_ref().map(|b| b.len_bytes() / 4).unwrap_or(0) < rows {
            *y = Some(self.alloc_f32(rows)?);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_matvec_id(
        &self,
        kind: MatvecKind,
        weights: WeightHandle,
        ids: &dyn Buffer,
        slot: usize,
        n_slots: usize,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<()> {
        let kind_id = match kind {
            MatvecKind::F32 => 0u32,
            MatvecKind::F16 => 1,
            MatvecKind::Bf16 => 2,
            MatvecKind::Q8_0 => 3,
            MatvecKind::Q4K => 4,
            MatvecKind::Q5K => 5,
            MatvecKind::Q6K => 6,
            MatvecKind::Mxfp4 => 7,
        };
        let mut pc = Vec::new();
        for v in [
            as_u32(rows, "matvec_id rows")?,
            as_u32(cols, "matvec_id cols")?,
            as_u32(stride, "matvec_id stride")?,
            as_u32(slot, "matvec_id slot")?,
            kind_id,
            as_u32(n_slots.max(1), "matvec_id slots")?,
            as_u32(x_stride, "matvec_id x_stride")?,
            as_u32(y_stride, "matvec_id y_stride")?,
        ] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        if std::env::var_os("REDPYRE_STAGE_TRACE").is_some() {
            static TRACE_MATVEC_ID: AtomicBool = AtomicBool::new(false);
            if !TRACE_MATVEC_ID.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "redpyre decode matvec_id_path={}",
                    if self.pipelines.decode_wave32 {
                        "one_row_wave32"
                    } else {
                        "one_row"
                    }
                );
            }
        }
        self.dispatch(
            &self.pipelines.matvec_id,
            &[
                self.weight_buf(weights)?,
                self.lookup(x)?,
                self.lookup(y)?,
                self.lookup(ids)?,
            ],
            &[self.lookup(y)?],
            &pc,
            as_u32(rows, "matvec_id rows")?,
            as_u32(n_slots.max(1), "matvec_id slots")?,
            1,
        )
    }
}
