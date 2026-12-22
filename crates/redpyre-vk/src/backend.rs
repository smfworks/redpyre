//! Vulkan compute backend using host-visible unified memory when available.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::Mutex;

use ash::{vk, Device, Entry, Instance};
use redpyre_formats::{dequantize_tensor, GgmlType};
use redpyre_hal::error::{HalError, Result};
use redpyre_hal::ops::{AttentionGqa, BackendInfo, Buffer, ComputeBackend, MatvecKind, RopeParams};

const SHADER_RMSNORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
const SHADER_ROPE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rope.spv"));
const SHADER_SWIGLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/swiglu.spv"));
const SHADER_SOFTMAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/softmax.spv"));
const SHADER_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention_gqa.spv"));
const SHADER_MV_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_f32.spv"));
const SHADER_MV_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_f16.spv"));
const SHADER_MV_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q8_0.spv"));
const SHADER_MV_Q4K: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q4_k.spv"));

pub struct VkBuf {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    ptr: *mut u8,
    n_f32: usize,
}

unsafe impl Send for VkBuf {}
unsafe impl Sync for VkBuf {}

impl Buffer for VkBuf {
    fn len_bytes(&self) -> usize {
        self.size as usize
    }

    fn as_f32_slice(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.n_f32];
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr as *const f32, out.as_mut_ptr(), self.n_f32);
        }
        Ok(out)
    }

    fn write_f32(&self, data: &[f32]) -> Result<()> {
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
    mv_f16: Pipe,
    mv_q8: Pipe,
    mv_q4k: Pipe,
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
}

struct WeightCache {
    buf: vk::Buffer,
    memory: vk::DeviceMemory,
}

pub struct VulkanBackend {
    _entry: Entry,
    instance: Instance,
    device: Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    memory_type: u32,
    pipelines: Pipelines,
    info: BackendInfo,
    weights: Mutex<HashMap<(usize, usize), WeightCache>>,
    live: Mutex<Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>>,
}

unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

impl VulkanBackend {
    pub fn new() -> Result<Self> {
        unsafe { Self::init() }
    }

    unsafe fn init() -> Result<Self> {
        let entry = Entry::load().map_err(|e| HalError::Unavailable {
            backend: "vk".into(),
            reason: format!("Vulkan loader: {e}"),
        })?;
        let app_name = c"redpyre";
        let app = vk::ApplicationInfo::default()
            .application_name(app_name)
            .api_version(vk::API_VERSION_1_2);
        let ici = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = entry
            .create_instance(&ici, None)
            .map_err(|e| HalError::Unavailable {
                backend: "vk".into(),
                reason: format!("vkCreateInstance: {e}"),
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
        ] {
            if ext_names.iter().any(|e| e == want) {
                enabled_ext_c.push(std::ffi::CString::new(want).unwrap());
            }
        }
        for c in &enabled_ext_c {
            enabled_ext_ptrs.push(c.as_ptr());
        }

        let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
        let mut s16 =
            vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&qci))
            .enabled_extension_names(&enabled_ext_ptrs)
            .push_next(&mut f16)
            .push_next(&mut s16);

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
            descriptor_count: 4096,
        }];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1024)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let descriptor_pool = device
            .create_descriptor_pool(&dp_info, None)
            .map_err(|e| HalError::Message(format!("descriptor pool: {e}")))?;

        let pipelines = Pipelines {
            rmsnorm: create_pipe(&device, SHADER_RMSNORM, 3, 12)?,
            rope: create_pipe(&device, SHADER_ROPE, 2, 24)?,
            swiglu: create_pipe(&device, SHADER_SWIGLU, 3, 4)?,
            softmax: create_pipe(&device, SHADER_SOFTMAX, 1, 8)?,
            attn: create_pipe(&device, SHADER_ATTN, 4, 24)?,
            mv_f32: create_pipe(&device, SHADER_MV_F32, 3, 8)?,
            mv_f16: create_pipe(&device, SHADER_MV_F16, 3, 8)?,
            mv_q8: create_pipe(&device, SHADER_MV_Q8, 3, 8)?,
            mv_q4k: create_pipe(&device, SHADER_MV_Q4K, 3, 8)?,
        };

        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        instance.get_physical_device_properties2(chosen, &mut props2);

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

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            command_pool,
            descriptor_pool,
            mem_props,
            memory_type,
            pipelines,
            info,
            weights: Mutex::new(HashMap::new()),
            live: Mutex::new(Vec::new()),
        })
    }

    fn alloc_raw(&self, nbytes: usize, n_f32: usize) -> Result<VkBuf> {
        self.alloc_raw_ex(nbytes, n_f32, true)
    }

    fn alloc_raw_ex(&self, nbytes: usize, n_f32: usize, track: bool) -> Result<VkBuf> {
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
            if track {
                self.live.lock().unwrap().push((buffer, memory, ptr));
            }
            Ok(VkBuf {
                buffer,
                memory,
                size,
                ptr,
                n_f32,
            })
        }
    }

    fn upload_weights(&self, bytes: &[u8]) -> Result<vk::Buffer> {
        let key = (bytes.as_ptr() as usize, bytes.len());
        {
            let cache = self.weights.lock().unwrap();
            if let Some(w) = cache.get(&key) {
                return Ok(w.buf);
            }
        }
        let padded = (bytes.len() + 3) & !3;
        let vkbuf = self.alloc_raw_ex(padded.max(4), 0, false)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), vkbuf.ptr, bytes.len());
        }
        let buffer = vkbuf.buffer;
        self.weights.lock().unwrap().insert(
            key,
            WeightCache {
                buf: vkbuf.buffer,
                memory: vkbuf.memory,
            },
        );
        Ok(buffer)
    }

    fn dispatch(
        &self,
        pipe: &Pipe,
        buffers: &[vk::Buffer],
        push: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<()> {
        unsafe {
            let layouts = [pipe.set_layout];
            let ds_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.descriptor_pool)
                .set_layouts(&layouts);
            let sets = self
                .device
                .allocate_descriptor_sets(&ds_info)
                .map_err(|e| HalError::Message(format!("alloc descriptor: {e}")))?;
            let set = sets[0];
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

            let cmd_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmds = self
                .device
                .allocate_command_buffers(&cmd_info)
                .map_err(|e| HalError::Message(format!("alloc cmd: {e}")))?;
            let cmd = cmds[0];
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| HalError::Message(format!("begin cmd: {e}")))?;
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
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| HalError::Message(format!("end cmd: {e}")))?;

            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| HalError::Message(format!("fence: {e}")))?;
            self.device
                .queue_submit(self.queue, std::slice::from_ref(&submit), fence)
                .map_err(|e| HalError::Message(format!("submit: {e}")))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| HalError::Message(format!("wait fence: {e}")))?;
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.command_pool, &cmds);
            let _ = self
                .device
                .free_descriptor_sets(self.descriptor_pool, &sets);
            Ok(())
        }
    }
}

impl VulkanBackend {
    fn lookup(&self, buf: &dyn Buffer) -> Result<vk::Buffer> {
        let cookie = buf.cookie();
        let live = self.live.lock().unwrap();
        for (b, _, ptr) in live.iter() {
            if *ptr as usize == cookie {
                return Ok(*b);
            }
        }
        Err(HalError::Message("unknown Vulkan buffer".into()))
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Ok(cache) = self.weights.lock() {
                for w in cache.values() {
                    self.device.destroy_buffer(w.buf, None);
                    self.device.unmap_memory(w.memory);
                    self.device.free_memory(w.memory, None);
                }
            }
            if let Ok(live) = self.live.lock() {
                for (b, m, _) in live.iter() {
                    self.device.destroy_buffer(*b, None);
                    self.device.unmap_memory(*m);
                    self.device.free_memory(*m, None);
                }
            }
            destroy_pipe(&self.device, &self.pipelines.rmsnorm);
            destroy_pipe(&self.device, &self.pipelines.rope);
            destroy_pipe(&self.device, &self.pipelines.swiglu);
            destroy_pipe(&self.device, &self.pipelines.softmax);
            destroy_pipe(&self.device, &self.pipelines.attn);
            destroy_pipe(&self.device, &self.pipelines.mv_f32);
            destroy_pipe(&self.device, &self.pipelines.mv_f16);
            destroy_pipe(&self.device, &self.pipelines.mv_q8);
            destroy_pipe(&self.device, &self.pipelines.mv_q4k);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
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
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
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

fn kind_dtype(kind: MatvecKind) -> GgmlType {
    match kind {
        MatvecKind::F32 => GgmlType::F32,
        MatvecKind::F16 => GgmlType::F16,
        MatvecKind::Bf16 => GgmlType::Bf16,
        MatvecKind::Q8_0 => GgmlType::Q8_0,
        MatvecKind::Q4K => GgmlType::Q4K,
    }
}

// ComputeBackend impl is completed after HAL cookie lands.
impl ComputeBackend for VulkanBackend {
    fn info(&self) -> BackendInfo {
        self.info.clone()
    }

    fn alloc_f32(&self, n: usize) -> Result<Box<dyn Buffer>> {
        Ok(Box::new(self.alloc_raw(n * 4, n)?))
    }

    fn rmsnorm(
        &self,
        x: &dyn Buffer,
        weight: &[f32],
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let wbytes: Vec<u8> = weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wb = self.upload_weights(&wbytes)?;
        let mut pc = Vec::new();
        pc.extend_from_slice(&(rows as u32).to_le_bytes());
        pc.extend_from_slice(&(cols as u32).to_le_bytes());
        pc.extend_from_slice(&eps.to_le_bytes());
        self.dispatch(
            &self.pipelines.rmsnorm,
            &[self.lookup(x)?, wb, self.lookup(y)?],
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
        let pairs = (p.n_tokens * (p.n_heads + p.n_kv_heads) * (p.head_dim / 2)) as u32;
        let groups = pairs.div_ceil(32);
        self.dispatch(
            &self.pipelines.rope,
            &[self.lookup(q)?, self.lookup(k)?],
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
            &pc,
            p.n_heads as u32,
            p.n_tokens as u32,
            1,
        )
    }

    fn matvec(
        &self,
        kind: MatvecKind,
        weights: &[u8],
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let pipe = match kind {
            MatvecKind::F32 => &self.pipelines.mv_f32,
            MatvecKind::F16 => &self.pipelines.mv_f16,
            MatvecKind::Q8_0 => &self.pipelines.mv_q8,
            MatvecKind::Q4K => &self.pipelines.mv_q4k,
            MatvecKind::Bf16 => {
                // Convert BF16 weights to F32 once per call (Phase 1 correctness path).
                let f = dequantize_tensor(GgmlType::Bf16, weights, rows * cols)?;
                let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
                return self.matvec(MatvecKind::F32, &bytes, x, y, rows, cols);
            }
        };
        let wb = self.upload_weights(weights)?;
        let mut pc = Vec::new();
        pc.extend_from_slice(&(rows as u32).to_le_bytes());
        pc.extend_from_slice(&(cols as u32).to_le_bytes());
        self.dispatch(
            pipe,
            &[wb, self.lookup(x)?, self.lookup(y)?],
            &pc,
            rows as u32,
            1,
            1,
        )
    }

    fn add(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        let av = a.as_f32_slice()?;
        let bv = b.as_f32_slice()?;
        let mut o = vec![0.0; n];
        for i in 0..n {
            o[i] = av[i] + bv[i];
        }
        out.write_f32(&o)
    }

    fn mul(&self, a: &dyn Buffer, b: &dyn Buffer, out: &dyn Buffer, n: usize) -> Result<()> {
        let av = a.as_f32_slice()?;
        let bv = b.as_f32_slice()?;
        let mut o = vec![0.0; n];
        for i in 0..n {
            o[i] = av[i] * bv[i];
        }
        out.write_f32(&o)
    }

    fn copy(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize) -> Result<()> {
        let s = src.as_f32_slice()?;
        dst.write_f32(&s[..n])
    }

    fn embed(
        &self,
        kind: MatvecKind,
        table: &[u8],
        token: u32,
        out: &dyn Buffer,
        dim: usize,
        vocab: usize,
    ) -> Result<()> {
        if token as usize >= vocab {
            return Err(HalError::Shape("embed token out of range".into()));
        }
        let w = dequantize_tensor(kind_dtype(kind), table, vocab * dim)?;
        let start = token as usize * dim;
        out.write_f32(&w[start..start + dim])
    }

    fn silu(&self, x: &dyn Buffer, n: usize) -> Result<()> {
        let mut v = x.as_f32_slice()?;
        for slot in v.iter_mut().take(n) {
            let z = *slot;
            *slot = z / (1.0 + (-z).exp());
        }
        x.write_f32(&v)
    }

    fn scale(&self, x: &dyn Buffer, s: f32, n: usize) -> Result<()> {
        let mut v = x.as_f32_slice()?;
        for slot in v.iter_mut().take(n) {
            *slot *= s;
        }
        x.write_f32(&v)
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
        let mut yv = y.as_f32_slice()?;
        let xv = x.as_f32_slice()?;
        for i in 0..n {
            yv[i] += alpha * xv[i];
        }
        y.write_f32(&yv)
    }

    fn sync(&self) -> Result<()> {
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| HalError::Message(format!("wait idle: {e}")))?;
        }
        Ok(())
    }
}
