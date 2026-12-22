//! Vulkan compute for the lexer scan, token packing, and unification.
//!
//! The lexer builds a 256-state transition image of each 128-byte chunk, scans
//! those images with Hillis–Steele, then replays the chunk to recover one mode
//! per byte. A second scan packs token starts. Unification is a
//! bulk-synchronous union-find: link current roots, compress, install the
//! minimum constructor id, then decompose the others. Rounds and the occurs
//! check share one command buffer. The optimizer command buffer runs one fused
//! workgroup dispatch per phase: sparse conditional constant propagation,
//! peephole folding, dominators, phi hoisting, global value numbering,
//! liveness, and a linear pack.
//! The type pool stays on the device and only its append-only suffix is
//! uploaded. The host zonks when the occurs walk is deeper than the shader
//! allows, and on the CPU path.

use std::sync::{Mutex, OnceLock};

use crate::error::{Error, Span};
use crate::lexer::{self, cpu_modes};
use crate::token::Token;
use crate::ty::{self, Pool, Subst, UnifyFail};

const CHUNK: u32 = 128;
const STATES: u32 = 256;
const WORKGROUP: u32 = 256;

pub struct GpuSolve {
    pub subst: Subst,
    pub rounds: u32,
}

#[derive(Clone, Debug)]
pub enum GpuFail {
    Unify(UnifyFail),
    Device(String),
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    max_storage: u64,
    max_buffer: u64,
    lock: Mutex<()>,
    lex_layout: wgpu::BindGroupLayout,
    lex_image: wgpu::ComputePipeline,
    lex_scan: wgpu::ComputePipeline,
    lex_replay: wgpu::ComputePipeline,
    tok_layout: wgpu::BindGroupLayout,
    tok_mark: wgpu::ComputePipeline,
    tok_scan: wgpu::ComputePipeline,
    tok_emit: wgpu::ComputePipeline,
    tok_count: wgpu::ComputePipeline,
    unify_layout: wgpu::BindGroupLayout,
    unify_compress: wgpu::ComputePipeline,
    unify_hook: wgpu::ComputePipeline,
    unify_clear: wgpu::ComputePipeline,
    unify_install: wgpu::ComputePipeline,
    unify_decompose: wgpu::ComputePipeline,
    unify_reset: wgpu::ComputePipeline,
    unify_begin: wgpu::ComputePipeline,
    unify_end: wgpu::ComputePipeline,
    unify_finish: wgpu::ComputePipeline,
    unify_occurs: wgpu::ComputePipeline,
    unify_cache: Mutex<Option<UnifyCache>>,
    free_layout: wgpu::BindGroupLayout,
    free_pipe: wgpu::ComputePipeline,
    peep_layout: wgpu::BindGroupLayout,
    peep_fused: wgpu::ComputePipeline,
    gvn_layout: wgpu::BindGroupLayout,
    gvn_prepare: wgpu::ComputePipeline,
    gvn_link: wgpu::ComputePipeline,
    rewrite_layout: wgpu::BindGroupLayout,
    rewrite_fused: wgpu::ComputePipeline,
    live_layout: wgpu::BindGroupLayout,
    live_fused: wgpu::ComputePipeline,
    scan_layout: wgpu::BindGroupLayout,
    scan_fused: wgpu::ComputePipeline,
    sccp_layout: wgpu::BindGroupLayout,
    sccp_fused: wgpu::ComputePipeline,
    dom_layout: wgpu::BindGroupLayout,
    dom_fused: wgpu::ComputePipeline,
    hoist_layout: wgpu::BindGroupLayout,
    hoist_fused: wgpu::ComputePipeline,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LexParams {
    n_bytes: u32,
    n_chunks: u32,
    chunk_size: u32,
    offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UnifyParams {
    n_nodes: u32,
    n_eq: u32,
    eq_cap: u32,
    n_children: u32,
}

fn gpu() -> Result<&'static Gpu, String> {
    static CELL: OnceLock<Result<Gpu, String>> = OnceLock::new();
    match CELL.get_or_init(Gpu::open) {
        Ok(gpu) => Ok(gpu),
        Err(err) => Err(err.clone()),
    }
}

pub fn adapter_name() -> Result<String, String> {
    Ok(gpu()?.name.clone())
}

impl Gpu {
    fn open() -> Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        let mut adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        adapters.sort_by_key(|adapter| match adapter.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        });
        let adapter = adapters
            .into_iter()
            .find(|adapter| {
                let info = adapter.get_info();
                info.device_type != wgpu::DeviceType::Cpu
                    && !info.name.to_ascii_lowercase().contains("llvmpipe")
            })
            .ok_or_else(|| {
                "no Vulkan GPU found (software adapters such as llvmpipe are refused)".to_string()
            })?;
        let info = adapter.get_info();
        let name = format!("{} ({:?}, {})", info.name, info.backend, info.driver);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu-compiler"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|err| err.to_string())?;

        let lex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lex"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/lex.wgsl").into()),
        });
        let unify_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unify"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/unify.wgsl").into()),
        });
        let lex_layout = bind_layout(
            &device,
            "lex",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        );
        let unify_layout = bind_layout(
            &device,
            "unify",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        );
        let lex_pipe = pipeline_layout(&device, "lex", &lex_layout);
        let unify_pipe = pipeline_layout(&device, "unify", &unify_layout);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let lex_image = compute_pipeline(&device, &lex_pipe, &lex_shader, "image_main");
        let lex_scan = compute_pipeline(&device, &lex_pipe, &lex_shader, "scan_main");
        let lex_replay = compute_pipeline(&device, &lex_pipe, &lex_shader, "replay_main");
        let unify_compress = compute_pipeline(&device, &unify_pipe, &unify_shader, "compress_main");
        let unify_hook = compute_pipeline(&device, &unify_pipe, &unify_shader, "hook_main");
        let unify_clear = compute_pipeline(&device, &unify_pipe, &unify_shader, "clear_main");
        let unify_install = compute_pipeline(&device, &unify_pipe, &unify_shader, "install_main");
        let unify_decompose =
            compute_pipeline(&device, &unify_pipe, &unify_shader, "decompose_main");
        let free_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("free"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/free.wgsl").into()),
        });
        let peep_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("peephole"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/peephole.wgsl").into()),
        });
        let gvn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gvn"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/gvn.wgsl").into()),
        });
        let rewrite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rewrite"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/rewrite.wgsl").into()),
        });
        let live_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("live"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/live.wgsl").into()),
        });
        let scan_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scan"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/scan.wgsl").into()),
        });
        let tok_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tok"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/tok.wgsl").into()),
        });
        let sccp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sccp"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/sccp.wgsl").into()),
        });
        let dom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dom"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/dom.wgsl").into()),
        });
        let hoist_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hoist"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/hoist.wgsl").into()),
        });
        let free_layout = bind_layout(
            &device,
            "free",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        );
        let peep_layout = bind_layout(
            &device,
            "peephole",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        );
        let gvn_layout = bind_layout(
            &device,
            "gvn",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, false),
                storage_entry(8, true),
            ],
        );
        let sccp_layout = bind_layout(
            &device,
            "sccp",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        );
        let dom_layout = bind_layout(
            &device,
            "dom",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        );
        let hoist_layout = bind_layout(
            &device,
            "hoist",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, true),
                storage_entry(8, false),
            ],
        );
        let rewrite_layout = bind_layout(
            &device,
            "rewrite",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        );
        let live_layout = bind_layout(
            &device,
            "live",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
            ],
        );
        let scan_layout = bind_layout(
            &device,
            "scan",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        );
        let tok_layout = bind_layout(
            &device,
            "tok",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        );
        let free_pipe_layout = pipeline_layout(&device, "free", &free_layout);
        let peep_pipe_layout = pipeline_layout(&device, "peephole", &peep_layout);
        let gvn_pipe_layout = pipeline_layout(&device, "gvn", &gvn_layout);
        let sccp_pipe_layout = pipeline_layout(&device, "sccp", &sccp_layout);
        let dom_pipe_layout = pipeline_layout(&device, "dom", &dom_layout);
        let hoist_pipe_layout = pipeline_layout(&device, "hoist", &hoist_layout);
        let rewrite_pipe_layout = pipeline_layout(&device, "rewrite", &rewrite_layout);
        let live_pipe_layout = pipeline_layout(&device, "live", &live_layout);
        let scan_pipe_layout = pipeline_layout(&device, "scan", &scan_layout);
        let tok_pipe_layout = pipeline_layout(&device, "tok", &tok_layout);
        let free_pipe = compute_pipeline(&device, &free_pipe_layout, &free_shader, "free_main");
        let peep_fused =
            compute_pipeline(&device, &peep_pipe_layout, &peep_shader, "peephole_fused");
        let gvn_prepare = compute_pipeline(&device, &gvn_pipe_layout, &gvn_shader, "prepare_main");
        let gvn_link = compute_pipeline(&device, &gvn_pipe_layout, &gvn_shader, "link_fused");
        let rewrite_fused = compute_pipeline(
            &device,
            &rewrite_pipe_layout,
            &rewrite_shader,
            "rewrite_fused",
        );
        let live_fused = compute_pipeline(&device, &live_pipe_layout, &live_shader, "live_fused");
        let scan_fused = compute_pipeline(&device, &scan_pipe_layout, &scan_shader, "scan_fused");
        let tok_mark = compute_pipeline(&device, &tok_pipe_layout, &tok_shader, "mark_main");
        let tok_scan = compute_pipeline(&device, &tok_pipe_layout, &tok_shader, "scan_main");
        let tok_emit = compute_pipeline(&device, &tok_pipe_layout, &tok_shader, "emit_main");
        let tok_count = compute_pipeline(&device, &tok_pipe_layout, &tok_shader, "count_main");
        let unify_reset = compute_pipeline(&device, &unify_pipe, &unify_shader, "reset_main");
        let unify_begin = compute_pipeline(&device, &unify_pipe, &unify_shader, "begin_main");
        let unify_end = compute_pipeline(&device, &unify_pipe, &unify_shader, "end_main");
        let unify_finish = compute_pipeline(&device, &unify_pipe, &unify_shader, "finish_main");
        let unify_occurs = compute_pipeline(&device, &unify_pipe, &unify_shader, "occurs_main");
        let sccp_fused = compute_pipeline(&device, &sccp_pipe_layout, &sccp_shader, "sccp_fused");
        let dom_fused = compute_pipeline(&device, &dom_pipe_layout, &dom_shader, "dom_fused");
        let hoist_fused =
            compute_pipeline(&device, &hoist_pipe_layout, &hoist_shader, "hoist_fused");
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| err.to_string())?;
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(err.to_string());
        }
        let limits = device.limits();
        Ok(Self {
            device,
            queue,
            name,
            max_storage: limits.max_storage_buffer_binding_size as u64,
            max_buffer: limits.max_buffer_size,
            lock: Mutex::new(()),
            lex_layout,
            lex_image,
            lex_scan,
            lex_replay,
            tok_layout,
            tok_mark,
            tok_scan,
            tok_emit,
            tok_count,
            unify_layout,
            unify_compress,
            unify_hook,
            unify_clear,
            unify_install,
            unify_decompose,
            unify_reset,
            unify_begin,
            unify_end,
            unify_finish,
            unify_occurs,
            unify_cache: Mutex::new(None),
            free_layout,
            free_pipe,
            peep_layout,
            peep_fused,
            gvn_layout,
            gvn_prepare,
            gvn_link,
            rewrite_layout,
            rewrite_fused,
            live_layout,
            live_fused,
            scan_layout,
            scan_fused,
            sccp_layout,
            sccp_fused,
            dom_layout,
            dom_fused,
            hoist_layout,
            hoist_fused,
        })
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    group: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(group)],
        immediate_size: 0,
    })
}

fn compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn storage_buffer(device: &wgpu::Device, label: &str, bytes: u64, copy_src: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(4),
        usage,
        mapped_at_creation: false,
    })
}

fn uniform_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn write_u32s(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[u32]) {
    if data.is_empty() {
        return;
    }
    queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
}

fn read_u32s(gpu: &Gpu, buffer: &wgpu::Buffer, len: usize) -> Result<Vec<u32>, String> {
    let mut out = read_many(gpu, &[(buffer, len)])?;
    Ok(out.pop().unwrap_or_default())
}

fn read_many(gpu: &Gpu, parts: &[(&wgpu::Buffer, usize)]) -> Result<Vec<Vec<u32>>, String> {
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback"),
        });
    let mut staged = Vec::with_capacity(parts.len());
    for (buffer, len) in parts {
        let bytes = (*len * 4) as u64;
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes.max(4));
        staged.push((staging, *len));
    }
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    for (staging, _) in &staged {
        let tx = tx.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
    }
    drop(tx);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|err| err.to_string())?;
    for _ in 0..staged.len() {
        rx.recv()
            .map_err(|err| err.to_string())?
            .map_err(|err| err.to_string())?;
    }
    let mut out = Vec::with_capacity(staged.len());
    for (staging, len) in &staged {
        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|err| err.to_string())?;
        let n = (*len).max(1);
        let mut words = vec![0u32; n];
        bytemuck::cast_slice_mut(&mut words).copy_from_slice(&view[..n * 4]);
        drop(view);
        staging.unmap();
        if *len == 0 {
            words.clear();
        }
        out.push(words);
    }
    Ok(out)
}

struct Pass<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    x: u32,
    y: u32,
}

fn encode_pass(encoder: &mut wgpu::CommandEncoder, pass: &Pass<'_>) {
    if pass.x == 0 || pass.y == 0 {
        return;
    }
    let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: None,
        timestamp_writes: None,
    });
    compute.set_pipeline(pass.pipeline);
    compute.set_bind_group(0, &pass.group, &[]);
    compute.dispatch_workgroups(pass.x, pass.y, 1);
}

fn submit_encoder(gpu: &Gpu, build: impl FnOnce(&mut wgpu::CommandEncoder)) -> Result<(), String> {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compute"),
        });
    build(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|err| err.to_string())?;
    Ok(())
}

fn submit(gpu: &Gpu, passes: &[Pass<'_>]) -> Result<(), String> {
    submit_encoder(gpu, |encoder| {
        for pass in passes {
            encode_pass(encoder, pass);
        }
    })
}

fn lex_group(
    gpu: &Gpu,
    params: &wgpu::Buffer,
    bytes: &wgpu::Buffer,
    images_in: &wgpu::Buffer,
    images_out: &wgpu::Buffer,
    modes: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lex"),
        layout: &gpu.lex_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bytes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: images_in.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: images_out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: modes.as_entire_binding(),
            },
        ],
    })
}

fn lex_uniform(gpu: &Gpu, n: u32, n_chunks: u32, offset: u32) -> wgpu::Buffer {
    let params = uniform_buffer(&gpu.device, "lex-params", 16);
    gpu.queue.write_buffer(
        &params,
        0,
        bytemuck::bytes_of(&LexParams {
            n_bytes: n,
            n_chunks,
            chunk_size: CHUNK,
            offset,
        }),
    );
    params
}

fn tok_uniform(gpu: &Gpu, n: u32, offset: u32) -> wgpu::Buffer {
    let params = uniform_buffer(&gpu.device, "tok-params", 16);
    gpu.queue.write_buffer(
        &params,
        0,
        bytemuck::bytes_of(&ScanParams {
            n_inst: n,
            offset,
            pad0: 0,
            pad1: 0,
        }),
    );
    params
}

fn tok_group(
    gpu: &Gpu,
    params: &wgpu::Buffer,
    bytes: &wgpu::Buffer,
    modes: &wgpu::Buffer,
    flags: &wgpu::Buffer,
    scan_in: &wgpu::Buffer,
    scan_out: &wgpu::Buffer,
    tokens: &wgpu::Buffer,
    counters: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tok"),
        layout: &gpu.tok_layout,
        entries: &[
            entry(0, params),
            entry(1, bytes),
            entry(2, modes),
            entry(3, flags),
            entry(4, scan_in),
            entry(5, scan_out),
            entry(6, tokens),
            entry(7, counters),
        ],
    })
}

/// One command buffer for the mode image, the Hillis–Steele steps, replay,
/// and (when `pack` is set) the token-start scan.
fn run_lex(gpu: &Gpu, src: &str, pack: bool) -> Result<(Vec<u32>, bool, Vec<u32>), String> {
    let n = src.len() as u32;
    let n_chunks = n.div_ceil(CHUNK);
    if n_chunks > 65535 {
        return Err("source is too large for one lexer dispatch".into());
    }
    let words: Vec<u32> = src.bytes().map(|b| b as u32).collect();
    let bytes = storage_buffer(&gpu.device, "lex-bytes", (words.len() * 4) as u64, false);
    let image_bytes = (n_chunks as u64) * (STATES as u64) * 4;
    let images_a = storage_buffer(&gpu.device, "lex-images-a", image_bytes, false);
    let images_b = storage_buffer(&gpu.device, "lex-images-b", image_bytes, false);
    let mode_bytes = ((n as u64) + 1) * 4;
    let modes = storage_buffer(&gpu.device, "lex-modes", mode_bytes, !pack);
    write_u32s(&gpu.queue, &bytes, &words);
    let mut uniforms = Vec::new();
    let mut passes = Vec::new();
    let base = lex_uniform(gpu, n, n_chunks, 0);
    // A writable binding cannot alias a readable one, so the unused image
    // slot in the image pass is the other image buffer.
    passes.push(Pass {
        pipeline: &gpu.lex_image,
        group: lex_group(gpu, &base, &bytes, &images_b, &images_a, &modes),
        x: 1,
        y: n_chunks,
    });
    let mut result_in_a = true;
    let mut offset = 1u32;
    while offset < n_chunks {
        let params = lex_uniform(gpu, n, n_chunks, offset);
        let (src_buf, dst_buf) = if result_in_a {
            (&images_a, &images_b)
        } else {
            (&images_b, &images_a)
        };
        passes.push(Pass {
            pipeline: &gpu.lex_scan,
            group: lex_group(gpu, &params, &bytes, src_buf, dst_buf, &modes),
            x: 1,
            y: n_chunks,
        });
        uniforms.push(params);
        result_in_a = !result_in_a;
        offset <<= 1;
    }
    let (scanned, spare) = if result_in_a {
        (&images_a, &images_b)
    } else {
        (&images_b, &images_a)
    };
    passes.push(Pass {
        pipeline: &gpu.lex_replay,
        group: lex_group(gpu, &base, &bytes, scanned, spare, &modes),
        x: n_chunks.div_ceil(WORKGROUP),
        y: 1,
    });
    uniforms.push(base);

    let token_bytes = if pack {
        (n as u64).saturating_mul(6 * 4)
    } else {
        4
    };
    let scan_bytes = if pack { (n as u64) * 4 } else { 4 };
    let counters = storage_buffer(&gpu.device, "tok-counters", 32, true);
    let flags = storage_buffer(&gpu.device, "tok-flags", scan_bytes, false);
    let scan_a = storage_buffer(&gpu.device, "tok-scan-a", scan_bytes, false);
    let scan_b = storage_buffer(&gpu.device, "tok-scan-b", scan_bytes, false);
    let token_buf = storage_buffer(&gpu.device, "tok-records", token_bytes, true);
    if pack {
        write_u32s(&gpu.queue, &counters, &[0; 8]);
        let base = tok_uniform(gpu, n, 0);
        passes.push(Pass {
            pipeline: &gpu.tok_mark,
            group: tok_group(
                gpu, &base, &bytes, &modes, &flags, &scan_b, &scan_a, &token_buf, &counters,
            ),
            x: groups_of(n),
            y: 1,
        });
        let mut scan_in_a = true;
        let mut step = 1u32;
        while step < n {
            let params = tok_uniform(gpu, n, step);
            let (src_buf, dst_buf) = if scan_in_a {
                (&scan_a, &scan_b)
            } else {
                (&scan_b, &scan_a)
            };
            passes.push(Pass {
                pipeline: &gpu.tok_scan,
                group: tok_group(
                    gpu, &params, &bytes, &modes, &flags, src_buf, dst_buf, &token_buf, &counters,
                ),
                x: groups_of(n),
                y: 1,
            });
            uniforms.push(params);
            scan_in_a = !scan_in_a;
            step <<= 1;
        }
        let (scanned, spare) = if scan_in_a {
            (&scan_a, &scan_b)
        } else {
            (&scan_b, &scan_a)
        };
        let emit = tok_group(
            gpu, &base, &bytes, &modes, &flags, scanned, spare, &token_buf, &counters,
        );
        passes.push(Pass {
            pipeline: &gpu.tok_emit,
            group: emit,
            x: groups_of(n),
            y: 1,
        });
        let count = tok_group(
            gpu, &base, &bytes, &modes, &flags, scanned, spare, &token_buf, &counters,
        );
        passes.push(Pass {
            pipeline: &gpu.tok_count,
            group: count,
            x: 1,
            y: 1,
        });
        uniforms.push(base);
    }
    submit(gpu, &passes)?;
    if !pack {
        let modes = read_u32s(gpu, &modes, (n as usize) + 1)?;
        return Ok((modes, false, Vec::new()));
    }
    let read = read_many(gpu, &[(&counters, 8)])?;
    let count = read[0][0] as usize;
    let erred = read[0][1] != 0;
    if erred {
        return Ok((Vec::new(), true, Vec::new()));
    }
    if count > n as usize {
        return Err(format!("gpu lexer reported {count} tokens in {n} bytes"));
    }
    let records = if count == 0 {
        Vec::new()
    } else {
        read_u32s(gpu, &token_buf, count * 6)?
    };
    Ok((Vec::new(), false, records))
}

pub fn lex_modes(src: &str) -> Result<Vec<u32>, String> {
    if src.len() > 32 * 1024 * 1024 {
        return Err("source is larger than 32MB".into());
    }
    let n = src.len() as u32;
    if n == 0 {
        return Ok(vec![0]);
    }
    let gpu = gpu()?;
    let _guard = gpu.lock.lock().unwrap_or_else(|err| err.into_inner());
    let (out, _, _) = run_lex(gpu, src, false)?;
    #[cfg(debug_assertions)]
    {
        let cpu = cpu_modes(src);
        if out != cpu {
            let mut at = out.len().min(cpu.len());
            for i in 0..out.len().min(cpu.len()) {
                if out[i] != cpu[i] {
                    at = i;
                    break;
                }
            }
            let gpu_state = out.get(at).copied().unwrap_or(u32::MAX);
            let cpu_state = cpu.get(at).copied().unwrap_or(u32::MAX);
            return Err(format!(
                "gpu lexer diverged from the cpu at byte {at}: gpu state {gpu_state} (mode {}, depth {}), cpu state {cpu_state} (mode {}, depth {})",
                lexer::mode_of(gpu_state),
                lexer::depth_of(gpu_state),
                lexer::mode_of(cpu_state),
                lexer::depth_of(cpu_state),
            ));
        }
    }
    Ok(out)
}

/// Modes and token records from one command buffer. A lexical error falls
/// back to the sequential lexer so the message and span stay the same.
pub fn lex_tokens(src: &str) -> Result<Vec<Token>, Error> {
    if src.len() > 32 * 1024 * 1024 {
        return Err(Error::new(Span::EMPTY, "source is larger than 32MB"));
    }
    if src.is_empty() {
        return Ok(vec![Token {
            kind: crate::token::TokenKind::Eof,
            span: Span::new(0, 0),
        }]);
    }
    let gpu = gpu().map_err(|err| Error::new(Span::EMPTY, err))?;
    let token_bytes = (src.len() as u64).saturating_mul(24);
    if token_bytes > gpu.max_storage || token_bytes > gpu.max_buffer {
        return lexer::lex_cpu(src);
    }
    let packed = {
        let _guard = gpu.lock.lock().unwrap_or_else(|err| err.into_inner());
        run_lex(gpu, src, true).map_err(|err| Error::new(Span::EMPTY, err))?
    };
    let (_, erred, records) = packed;
    if erred {
        let cpu = lexer::lex_cpu(src);
        #[cfg(debug_assertions)]
        if cpu.is_ok() {
            return Err(Error::new(
                Span::EMPTY,
                "gpu lexer reported an error the cpu accepted",
            ));
        }
        return cpu;
    }
    let tokens = lexer::assemble_gpu_tokens(src, &records)?;
    #[cfg(debug_assertions)]
    {
        let cpu = lexer::lex_cpu(src).map_err(|err| {
            Error::new(
                Span::EMPTY,
                format!(
                    "gpu lexer accepted source the cpu rejected: {}",
                    err.message
                ),
            )
        })?;
        if tokens != cpu {
            let at = tokens
                .iter()
                .zip(&cpu)
                .position(|(a, b)| a != b)
                .unwrap_or(tokens.len().min(cpu.len()));
            return Err(Error::new(
                Span::EMPTY,
                format!(
                    "gpu tokens diverged at {at}: {:?} vs {:?} (len {} vs {})",
                    tokens.get(at),
                    cpu.get(at),
                    tokens.len(),
                    cpu.len()
                ),
            ));
        }
    }
    Ok(tokens)
}

fn unify_group(
    gpu: &Gpu,
    params: &wgpu::Buffer,
    parent: &wgpu::Buffer,
    desc: &wgpu::Buffer,
    emitted: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    children: &wgpu::Buffer,
    eqs: &wgpu::Buffer,
    counters: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("unify"),
        layout: &gpu.unify_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: parent.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: desc.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: emitted.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: nodes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: children.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: eqs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: counters.as_entire_binding(),
            },
        ],
    })
}

struct UnifyCache {
    node_cap: usize,
    child_cap: usize,
    eq_cap: usize,
    parent: wgpu::Buffer,
    desc: wgpu::Buffer,
    emitted: wgpu::Buffer,
    nodes: wgpu::Buffer,
    children: wgpu::Buffer,
    eqs: wgpu::Buffer,
    counters: wgpu::Buffer,
    params: wgpu::Buffer,
    node_words: Vec<u32>,
    child_words: Vec<u32>,
    host_eqs: Vec<u32>,
}

struct UnifyOut {
    subst: Subst,
    rounds: u32,
    occurs: Option<Span>,
}

pub fn unify(pool: &Pool) -> Result<GpuSolve, GpuFail> {
    let gpu = gpu().map_err(GpuFail::Device)?;
    let _guard = gpu.lock.lock().unwrap_or_else(|err| err.into_inner());
    let solved = unify_locked(gpu, pool);
    #[cfg(debug_assertions)]
    {
        let viewed = match &solved {
            Ok(out) => Ok(GpuSolve {
                subst: out.subst.clone(),
                rounds: out.rounds,
            }),
            Err(err) => Err(err.clone()),
        };
        if let Err(err) = agree_with_cpu(pool, &viewed) {
            return Err(err);
        }
        if let Ok(out) = &solved {
            let host = (0..pool.nodes.len()).any(|i| {
                matches!(
                    ty::zonk(pool, &out.subst, i as u32),
                    Err(UnifyFail::Occurs { .. })
                )
            });
            if host != out.occurs.is_some() {
                return Err(GpuFail::Device(
                    "the GPU occurs check disagreed with host zonk".into(),
                ));
            }
        }
    }
    match solved {
        Ok(out) => {
            if let Some(span) = out.occurs {
                Err(GpuFail::Unify(UnifyFail::Occurs { span }))
            } else {
                Ok(GpuSolve {
                    subst: out.subst,
                    rounds: out.rounds,
                })
            }
        }
        Err(err) => Err(err),
    }
}

fn sync_suffix(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    cached: &mut Vec<u32>,
    new_words: &[u32],
) {
    if new_words.starts_with(cached) {
        if new_words.len() > cached.len() {
            let off = (cached.len() * 4) as u64;
            queue.write_buffer(
                buffer,
                off,
                bytemuck::cast_slice(&new_words[cached.len()..]),
            );
        }
    } else if !new_words.is_empty() {
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(new_words));
    }
    cached.clear();
    cached.extend_from_slice(new_words);
}

fn unify_locked(gpu: &Gpu, pool: &Pool) -> Result<UnifyOut, GpuFail> {
    let n = pool.nodes.len();
    if n == 0 {
        return Ok(UnifyOut {
            subst: Subst {
                parent: Vec::new(),
                desc: Vec::new(),
            },
            rounds: 0,
            occurs: None,
        });
    }
    if n > u32::MAX as usize {
        return Err(GpuFail::Device("type pool does not fit in a u32".into()));
    }
    for node in &pool.nodes {
        let end = node.child_start as usize + node.child_count as usize;
        if end > pool.children.len() {
            return Err(GpuFail::Device(
                "a type node points outside the child table".into(),
            ));
        }
    }
    for eq in &pool.eqs {
        if eq.lhs as usize >= n || eq.rhs as usize >= n {
            return Err(GpuFail::Device(
                "an equation names a missing type node".into(),
            ));
        }
    }
    let n_eq = pool.eqs.len();
    let eq_cap = n_eq.saturating_add(pool.children.len()).saturating_add(8);
    if eq_cap > (u32::MAX / 2) as usize {
        return Err(GpuFail::Device(
            "too many type equations for one solve".into(),
        ));
    }
    let n_u = n as u32;
    let mut node_words = Vec::with_capacity(n * 4);
    for node in &pool.nodes {
        node_words.extend_from_slice(&[node.kind, node.extra, node.child_start, node.child_count]);
    }
    let mut eq_words = Vec::with_capacity(n_eq * 2);
    for eq in &pool.eqs {
        eq_words.push(eq.lhs);
        eq_words.push(eq.rhs);
    }
    let child_need = pool.children.len().max(1);

    let mut cache_guard = gpu
        .unify_cache
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    if cache_guard.is_none()
        || cache_guard.as_ref().unwrap().node_cap < n
        || cache_guard.as_ref().unwrap().child_cap < child_need
        || cache_guard.as_ref().unwrap().eq_cap < eq_cap
    {
        let prev = cache_guard.take();
        let node_cap = n.max(prev.as_ref().map(|c| c.node_cap).unwrap_or(0));
        let child_cap = child_need.max(prev.as_ref().map(|c| c.child_cap).unwrap_or(0));
        let eq_cap_buf = eq_cap.max(prev.as_ref().map(|c| c.eq_cap).unwrap_or(0));
        // Every storage buffer is new, so the uploaded prefix starts empty.
        let params = match prev {
            Some(old) => old.params,
            None => uniform_buffer(&gpu.device, "unify-params", 16),
        };
        *cache_guard = Some(UnifyCache {
            node_cap,
            child_cap,
            eq_cap: eq_cap_buf,
            parent: storage_buffer(&gpu.device, "parent", (node_cap * 4) as u64, true),
            desc: storage_buffer(&gpu.device, "desc", (node_cap * 4) as u64, true),
            emitted: storage_buffer(&gpu.device, "emitted", (node_cap * 4) as u64, false),
            nodes: storage_buffer(&gpu.device, "nodes", (node_cap * 16) as u64, false),
            children: storage_buffer(&gpu.device, "children", (child_cap * 4) as u64, false),
            eqs: storage_buffer(&gpu.device, "eqs", (eq_cap_buf * 2 * 4) as u64, false),
            counters: storage_buffer(&gpu.device, "counters", 32, true),
            params,
            node_words: Vec::new(),
            child_words: Vec::new(),
            host_eqs: Vec::new(),
        });
    }
    let cache = cache_guard.as_mut().unwrap();
    sync_suffix(&gpu.queue, &cache.nodes, &mut cache.node_words, &node_words);
    sync_suffix(
        &gpu.queue,
        &cache.children,
        &mut cache.child_words,
        &pool.children,
    );
    sync_suffix(&gpu.queue, &cache.eqs, &mut cache.host_eqs, &eq_words);
    let counters0 = [n_eq as u32, 0, 0, 0, 0, 0, 0, 0];
    write_u32s(&gpu.queue, &cache.counters, &counters0);
    gpu.queue.write_buffer(
        &cache.params,
        0,
        bytemuck::bytes_of(&UnifyParams {
            n_nodes: n_u,
            // Capacity, not the live count. Hook reads the live count from counters[5].
            n_eq: cache.eq_cap as u32,
            eq_cap: cache.eq_cap as u32,
            n_children: pool.children.len() as u32,
        }),
    );

    let groups_x = n_u.div_ceil(WORKGROUP).max(1);
    let hook_x = (cache.eq_cap as u32).div_ceil(WORKGROUP).max(1);
    let cap_rounds = (n_u.saturating_mul(2).saturating_add(8)).max(4);
    let mut stages = Vec::with_capacity(cap_rounds as usize * 8 + 4);
    stages.push((&gpu.unify_reset, groups_x));
    for _ in 0..cap_rounds {
        stages.push((&gpu.unify_begin, 1));
        stages.push((&gpu.unify_compress, groups_x));
        stages.push((&gpu.unify_hook, hook_x));
        stages.push((&gpu.unify_compress, groups_x));
        stages.push((&gpu.unify_clear, groups_x));
        stages.push((&gpu.unify_install, groups_x));
        stages.push((&gpu.unify_decompose, groups_x));
        stages.push((&gpu.unify_end, 1));
    }
    stages.push((&gpu.unify_finish, 1));
    stages.push((&gpu.unify_occurs, groups_x));
    // All unification passes bind the same buffers for this solve.
    let group = unify_group(
        gpu,
        &cache.params,
        &cache.parent,
        &cache.desc,
        &cache.emitted,
        &cache.nodes,
        &cache.children,
        &cache.eqs,
        &cache.counters,
    );
    let passes: Vec<Pass> = stages
        .into_iter()
        .map(|(pipeline, x)| Pass {
            pipeline,
            group: group.clone(),
            x,
            y: 1,
        })
        .collect();
    submit(gpu, &passes).map_err(GpuFail::Device)?;
    drop(passes);
    let read = read_many(
        gpu,
        &[(&cache.parent, n), (&cache.desc, n), (&cache.counters, 8)],
    )
    .map_err(GpuFail::Device)?;
    let parent_back = read[0].clone();
    let desc_back = read[1].clone();
    let counters_back = &read[2];
    let rounds = counters_back[7];
    let error = counters_back[2];
    let subst = Subst {
        parent: parent_back,
        desc: desc_back,
    };
    let occurs_span = |node: u32| {
        pool.nodes
            .get(node as usize)
            .map(|node| node.span)
            .unwrap_or(Span::EMPTY)
    };
    match error {
        0 => Ok(UnifyOut {
            subst,
            rounds,
            occurs: None,
        }),
        1 => Err(GpuFail::Unify(UnifyFail::Mismatch {
            left: counters_back[3],
            right: counters_back[4],
            span: mismatch_span(pool, counters_back[3], counters_back[4]),
        })),
        2 => Err(GpuFail::Device(
            "the GPU unifier ran out of room for decomposed equations".into(),
        )),
        3 => Ok(UnifyOut {
            subst,
            rounds,
            occurs: Some(occurs_span(counters_back[3])),
        }),
        4 => Err(GpuFail::Device(format!(
            "unification did not converge after {cap_rounds} rounds"
        ))),
        5 => {
            let mut occurs = None;
            for i in 0..n {
                if let Err(UnifyFail::Occurs { span }) = ty::zonk(pool, &subst, i as u32) {
                    occurs = Some(span);
                    break;
                }
            }
            Ok(UnifyOut {
                subst,
                rounds,
                occurs,
            })
        }
        other => Err(GpuFail::Device(format!(
            "the GPU unifier returned error {other}"
        ))),
    }
}

fn mismatch_span(pool: &Pool, left: u32, right: u32) -> Span {
    for eq in &pool.eqs {
        if eq.lhs == left || eq.rhs == left || eq.lhs == right || eq.rhs == right {
            return eq.span;
        }
    }
    let left_span = pool
        .nodes
        .get(left as usize)
        .map(|n| n.span)
        .unwrap_or(Span::EMPTY);
    let right_span = pool
        .nodes
        .get(right as usize)
        .map(|n| n.span)
        .unwrap_or(Span::EMPTY);
    if left_span != Span::EMPTY {
        left_span
    } else {
        right_span
    }
}

#[cfg(debug_assertions)]
fn agree_with_cpu(pool: &Pool, gpu_solved: &Result<GpuSolve, GpuFail>) -> Result<(), GpuFail> {
    let cpu = ty::unify_cpu(pool);
    match (gpu_solved, cpu) {
        (Err(GpuFail::Device(msg)), _) => Err(GpuFail::Device(msg.clone())),
        (Err(GpuFail::Unify(_)), Err(_)) => Ok(()),
        (Err(GpuFail::Unify(err)), Ok(_)) => Err(GpuFail::Device(format!(
            "the GPU unifier rejected a system the CPU accepted: {err:?}"
        ))),
        (Ok(_), Err(err)) => Err(GpuFail::Device(format!(
            "the CPU unifier rejected a system the GPU accepted: {err:?}"
        ))),
        (Ok(solved), Ok(cpu_subst)) => {
            for i in 0..pool.nodes.len() {
                let gpu_ty = ty::zonk(pool, &solved.subst, i as u32);
                let cpu_ty = ty::zonk(pool, &cpu_subst, i as u32);
                match (&gpu_ty, &cpu_ty) {
                    (Ok(g), Ok(c)) if g == c => {}
                    (Err(UnifyFail::Occurs { .. }), Err(UnifyFail::Occurs { .. })) => {}
                    _ => {
                        return Err(GpuFail::Device(format!(
                            "GPU and CPU zonk disagree at node {i}: {gpu_ty:?} vs {cpu_ty:?}"
                        )));
                    }
                }
            }
            Ok(())
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FreeParams {
    n_nodes: u32,
    n_edges: u32,
    level: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PeepParams {
    n_inst: u32,
    n_temps: u32,
    n_aux: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GvnParams {
    n_inst: u32,
    n_temps: u32,
    n_blocks: u32,
    n_aux: u32,
    dom_words: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SccpParams {
    n_inst: u32,
    n_temps: u32,
    n_blocks: u32,
    n_aux: u32,
    true_id: u32,
    false_id: u32,
    edge_stride: u32,
    rounds: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DomParams {
    n_blocks: u32,
    words: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LiveParams {
    n_inst: u32,
    n_temps: u32,
    n_blocks: u32,
    words: u32,
    exit_block: u32,
    result_temp: u32,
    n_aux: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanParams {
    n_inst: u32,
    offset: u32,
    pad0: u32,
    pad1: u32,
}

pub struct CfgGpu {
    pub insts: Vec<u32>,
    pub aux: Vec<u32>,
    pub roots: Vec<u32>,
    pub folded: u32,
    pub cse: u32,
    pub dce: u32,
    pub live_rounds: u32,
    pub packed: Vec<u32>,
}

fn groups_of(n: u32) -> u32 {
    n.div_ceil(WORKGROUP).max(1)
}

fn bind(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    entries: &[wgpu::BindGroupEntry],
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("opt"),
        layout,
        entries,
    })
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn counter_buffer(gpu: &Gpu) -> wgpu::Buffer {
    let buffer = storage_buffer(&gpu.device, "counters", 32, true);
    write_u32s(&gpu.queue, &buffer, &[0; 8]);
    buffer
}

pub fn free_sets(
    nodes: &[u32],
    edges: &[u32],
    levels: &[u32],
    n_nodes: u32,
    max_level: u32,
) -> Result<Vec<u32>, String> {
    if n_nodes == 0 {
        return Ok(Vec::new());
    }
    let gpu = gpu()?;
    let _guard = gpu.lock.lock().unwrap_or_else(|err| err.into_inner());
    let params = uniform_buffer(&gpu.device, "free-params", 16);
    let node_buf = storage_buffer(
        &gpu.device,
        "free-nodes",
        (nodes.len().max(1) * 4) as u64,
        false,
    );
    let edge_buf = storage_buffer(
        &gpu.device,
        "free-edges",
        (edges.len().max(1) * 4) as u64,
        false,
    );
    let level_buf = storage_buffer(
        &gpu.device,
        "free-levels",
        (levels.len().max(1) * 4) as u64,
        false,
    );
    let free_buf = storage_buffer(&gpu.device, "free-sets", (n_nodes as u64) * 16 * 4, true);
    write_u32s(&gpu.queue, &node_buf, nodes);
    write_u32s(
        &gpu.queue,
        &edge_buf,
        if edges.is_empty() { &[0] } else { edges },
    );
    write_u32s(&gpu.queue, &level_buf, levels);
    // One uniform per level: a write before submit is visible to every pass.
    let mut level_params = Vec::new();
    let mut passes = Vec::new();
    for level in 0..=max_level {
        let params = uniform_buffer(&gpu.device, "free-params", 16);
        gpu.queue.write_buffer(
            &params,
            0,
            bytemuck::bytes_of(&FreeParams {
                n_nodes,
                n_edges: edges.len() as u32,
                level,
                pad: 0,
            }),
        );
        passes.push(Pass {
            pipeline: &gpu.free_pipe,
            group: bind(
                gpu,
                &gpu.free_layout,
                &[
                    entry(0, &params),
                    entry(1, &node_buf),
                    entry(2, &edge_buf),
                    entry(3, &level_buf),
                    entry(4, &free_buf),
                ],
            ),
            x: groups_of(n_nodes),
            y: 1,
        });
        level_params.push(params);
    }
    let _ = params;
    submit(gpu, &passes)?;
    drop(level_params);
    read_u32s(gpu, &free_buf, (n_nodes as usize) * 16)
}

fn edge_stride(blocks: &[u32], n_blocks: u32) -> u32 {
    let mut n = 1u32;
    for block in 0..n_blocks {
        let count = blocks.get(block as usize * 4 + 3).copied().unwrap_or(0);
        n = n.max(count);
    }
    n
}

pub fn optimize_cfg(
    insts: &[u32],
    aux: &[u32],
    defs: &[u32],
    blocks: &[u32],
    block_of: &[u32],
    n_temps: u32,
    n_blocks: u32,
    exit_block: u32,
    result_temp: u32,
    true_id: u32,
    false_id: u32,
) -> Result<CfgGpu, String> {
    let n_inst = (insts.len() / 8) as u32;
    if n_inst == 0 || n_blocks == 0 || n_temps == 0 {
        return Ok(CfgGpu {
            insts: insts.to_vec(),
            aux: aux.to_vec(),
            roots: (0..n_temps).collect(),
            folded: 0,
            cse: 0,
            dce: 0,
            live_rounds: 0,
            packed: Vec::new(),
        });
    }
    if n_temps > 1024 {
        return Err("a function has more than 1024 temporaries".into());
    }
    if n_blocks > 1024 {
        return Err("a function has more than 1024 blocks".into());
    }
    let gpu = gpu()?;
    let _guard = gpu.lock.lock().unwrap_or_else(|err| err.into_inner());
    let words = n_temps.div_ceil(32).max(1);
    let counters = counter_buffer(gpu);
    let buf_a = storage_buffer(&gpu.device, "inst-a", (insts.len() * 4) as u64, true);
    let buf_b = storage_buffer(&gpu.device, "inst-b", (insts.len() * 4) as u64, true);
    write_u32s(&gpu.queue, &buf_a, insts);
    let defs_buf = storage_buffer(&gpu.device, "defs", (defs.len().max(1) * 4) as u64, false);
    write_u32s(
        &gpu.queue,
        &defs_buf,
        if defs.is_empty() { &[0] } else { defs },
    );
    let blocks_buf = storage_buffer(
        &gpu.device,
        "blocks",
        (blocks.len().max(1) * 4) as u64,
        false,
    );
    let block_of_buf = storage_buffer(
        &gpu.device,
        "block-of",
        (block_of.len().max(1) * 4) as u64,
        false,
    );
    let aux_in = storage_buffer(&gpu.device, "aux-in", (aux.len().max(1) * 4) as u64, true);
    let aux_out = storage_buffer(&gpu.device, "aux-out", (aux.len().max(1) * 4) as u64, true);
    write_u32s(
        &gpu.queue,
        &blocks_buf,
        if blocks.is_empty() { &[0] } else { blocks },
    );
    write_u32s(
        &gpu.queue,
        &block_of_buf,
        if block_of.is_empty() { &[0] } else { block_of },
    );
    write_u32s(&gpu.queue, &aux_in, if aux.is_empty() { &[0] } else { aux });
    let identity: Vec<u32> = (0..n_temps).collect();
    let roots_a = storage_buffer(&gpu.device, "roots-a", (n_temps as u64) * 4, true);
    let roots_b = storage_buffer(&gpu.device, "roots-b", (n_temps as u64) * 4, true);
    write_u32s(&gpu.queue, &roots_a, &identity);
    write_u32s(&gpu.queue, &roots_b, &identity);
    let live_words = (n_blocks as usize) * (words as usize) * 2;
    let live_a = storage_buffer(&gpu.device, "live-a", (live_words.max(1) * 4) as u64, true);
    // Binding 5 is per-lane scratch: 256 lanes by 32 words. Not a second live set.
    let scratch_words = 256 * 32;
    let scratch = storage_buffer(
        &gpu.device,
        "live-scratch",
        (scratch_words * 4) as u64,
        false,
    );
    write_u32s(&gpu.queue, &live_a, &vec![0u32; live_words.max(1)]);
    let keep_buf = storage_buffer(&gpu.device, "keep", (n_inst as u64) * 4, true);
    let scan_a = storage_buffer(&gpu.device, "scan-a", (n_inst as u64) * 4, true);
    let scan_b = storage_buffer(&gpu.device, "scan-b", (n_inst as u64) * 4, true);
    let packed_buf = storage_buffer(&gpu.device, "packed", (n_inst as u64) * 8 * 4, true);
    let mut lat_init = vec![0u32; n_temps as usize * 4];
    for temp in 0..n_temps {
        let def = defs.get(temp as usize).copied().unwrap_or(u32::MAX);
        // No defining instruction: the temp is a parameter, already top.
        lat_init[temp as usize * 4] = if def == u32::MAX { 2 } else { 0 };
    }
    let lat_a = storage_buffer(&gpu.device, "lat-a", (n_temps as u64) * 16, false);
    let lat_b = storage_buffer(&gpu.device, "lat-b", (n_temps as u64) * 16, false);
    write_u32s(&gpu.queue, &lat_a, &lat_init);
    let edge_stride = edge_stride(blocks, n_blocks);
    let flow_words = 8 + n_blocks as usize * (edge_stride as usize * 2 + 1);
    let flow = storage_buffer(&gpu.device, "flow", (flow_words * 4) as u64, true);
    write_u32s(&gpu.queue, &flow, &vec![0u32; flow_words]);
    let dom_words = n_blocks.div_ceil(32).max(1);
    let dom_len = n_blocks as usize * dom_words as usize;
    let dom_a = storage_buffer(&gpu.device, "dom-a", (dom_len.max(1) * 4) as u64, false);
    let dom_b = storage_buffer(&gpu.device, "dom-b", (dom_len.max(1) * 4) as u64, false);
    let uses = storage_buffer(&gpu.device, "uses", (n_temps as u64) * 4, false);
    write_u32s(&gpu.queue, &uses, &vec![0u32; n_temps as usize]);
    // One forward pass writes dom_a. Successors have higher block ids.
    let dom_buf = &dom_a;

    let peep_rounds = n_inst.max(1);
    let link_rounds = n_inst.max(1);
    let sccp_rounds = n_inst
        .saturating_add(n_blocks)
        .saturating_mul(2)
        .saturating_add(8);
    let peep_params = uniform_buffer(&gpu.device, "peep-params", 16);
    gpu.queue.write_buffer(
        &peep_params,
        0,
        bytemuck::bytes_of(&PeepParams {
            n_inst,
            n_temps,
            n_aux: aux.len() as u32,
            pad: peep_rounds,
        }),
    );
    let gvn_params = uniform_buffer(&gpu.device, "gvn-params", 32);
    gpu.queue.write_buffer(
        &gvn_params,
        0,
        bytemuck::bytes_of(&GvnParams {
            n_inst,
            n_temps,
            n_blocks,
            n_aux: aux.len() as u32,
            dom_words,
            pad0: link_rounds,
            pad1: 0,
            pad2: 0,
        }),
    );
    let dom_params = uniform_buffer(&gpu.device, "dom-params", 16);
    gpu.queue.write_buffer(
        &dom_params,
        0,
        bytemuck::bytes_of(&DomParams {
            n_blocks,
            words: dom_words,
            pad0: 0,
            pad1: 0,
        }),
    );
    let rewrite_params = uniform_buffer(&gpu.device, "rewrite-params", 16);
    gpu.queue.write_buffer(
        &rewrite_params,
        0,
        bytemuck::bytes_of(&PeepParams {
            n_inst,
            n_temps,
            n_aux: aux.len().max(1) as u32,
            pad: 0,
        }),
    );
    let live_params = uniform_buffer(&gpu.device, "live-params", 32);
    gpu.queue.write_buffer(
        &live_params,
        0,
        bytemuck::bytes_of(&LiveParams {
            n_inst,
            n_temps,
            n_blocks,
            words,
            exit_block,
            result_temp,
            n_aux: aux.len() as u32,
            pad: 0,
        }),
    );
    let seed_params = uniform_buffer(&gpu.device, "scan-seed-params", 16);
    gpu.queue.write_buffer(
        &seed_params,
        0,
        bytemuck::bytes_of(&ScanParams {
            n_inst,
            offset: 1,
            pad0: 0,
            pad1: 0,
        }),
    );

    let cap = n_blocks.saturating_mul(2).saturating_add(4);
    // Peephole leaves the fixpoint in buf_b. Link leaves roots in roots_b.
    let inst_peep = &buf_b;
    let inst_other = &buf_a;
    let roots_buf = &roots_b;
    // The pack kernel writes the inclusive count into scan_a.
    let scan_buf = &scan_a;
    let inst_dce = inst_peep;

    let sccp_params = uniform_buffer(&gpu.device, "sccp-params", 32);
    gpu.queue.write_buffer(
        &sccp_params,
        0,
        bytemuck::bytes_of(&SccpParams {
            n_inst,
            n_temps,
            n_blocks,
            n_aux: aux.len() as u32,
            true_id,
            false_id,
            edge_stride,
            rounds: sccp_rounds,
        }),
    );
    let sccp_group = bind(
        gpu,
        &gpu.sccp_layout,
        &[
            entry(0, &sccp_params),
            entry(1, &buf_a),
            entry(2, &defs_buf),
            entry(3, &blocks_buf),
            entry(4, &aux_in),
            entry(5, &block_of_buf),
            entry(6, &lat_a),
            entry(7, &lat_b),
            entry(8, &flow),
        ],
    );
    let dom_group = bind(
        gpu,
        &gpu.dom_layout,
        &[
            entry(0, &dom_params),
            entry(1, &blocks_buf),
            entry(2, &dom_a),
            entry(3, &dom_b),
            entry(4, &counters),
        ],
    );
    let peep_group = bind(
        gpu,
        &gpu.peep_layout,
        &[
            entry(0, &peep_params),
            entry(1, &buf_a),
            entry(2, &buf_b),
            entry(3, &defs_buf),
            entry(4, &counters),
        ],
    );
    let gvn_group = bind(
        gpu,
        &gpu.gvn_layout,
        &[
            entry(0, &gvn_params),
            entry(1, inst_peep),
            entry(2, &roots_a),
            entry(3, &roots_b),
            entry(4, &blocks_buf),
            entry(5, &block_of_buf),
            entry(6, &aux_in),
            entry(7, &counters),
            entry(8, dom_buf),
        ],
    );
    let hoist_group = bind(
        gpu,
        &gpu.hoist_layout,
        &[
            entry(0, &gvn_params),
            entry(1, inst_peep),
            entry(2, &roots_b),
            entry(3, &blocks_buf),
            entry(4, &aux_in),
            entry(5, dom_buf),
            entry(6, &uses),
            entry(7, &defs_buf),
            entry(8, &counters),
        ],
    );
    let rewrite_group = bind(
        gpu,
        &gpu.rewrite_layout,
        &[
            entry(0, &rewrite_params),
            entry(1, inst_peep),
            entry(2, inst_other),
            entry(3, roots_buf),
            entry(4, &aux_in),
            entry(5, &aux_out),
            entry(6, &counters),
        ],
    );
    let live_group = bind(
        gpu,
        &gpu.live_layout,
        &[
            entry(0, &live_params),
            entry(1, inst_other),
            entry(2, inst_dce),
            entry(3, &blocks_buf),
            entry(4, &live_a),
            entry(5, &scratch),
            entry(6, roots_buf),
            entry(7, &aux_out),
            entry(8, &counters),
        ],
    );
    let scan_group = bind(
        gpu,
        &gpu.scan_layout,
        &[
            entry(0, &seed_params),
            entry(1, &keep_buf),
            entry(2, &scan_a),
            entry(3, &scan_b),
            entry(4, inst_dce),
            entry(5, &packed_buf),
        ],
    );

    let passes = [
        Pass {
            pipeline: &gpu.sccp_fused,
            group: sccp_group,
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.dom_fused,
            group: dom_group,
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.peep_fused,
            group: peep_group,
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.gvn_prepare,
            group: gvn_group.clone(),
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.hoist_fused,
            group: hoist_group,
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.gvn_link,
            group: gvn_group,
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.rewrite_fused,
            group: rewrite_group,
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.live_fused,
            group: live_group,
            x: 1,
            y: 1,
        },
        Pass {
            pipeline: &gpu.scan_fused,
            group: scan_group,
            x: 1,
            y: 1,
        },
    ];
    submit(gpu, &passes)?;

    let mut parts = vec![
        (inst_dce, insts.len()),
        (roots_buf, n_temps as usize),
        (&counters, 8usize),
        (scan_buf, n_inst as usize),
        (&packed_buf, (n_inst as usize) * 8),
    ];
    if !aux.is_empty() {
        parts.push((&aux_out, aux.len()));
    }
    parts.push((&flow, 8));
    let mut got = read_many(gpu, &parts)?;
    let flow_words = got.pop().unwrap();
    if flow_words.get(1).copied() != Some(1) {
        return Err("constant propagation did not converge".into());
    }
    let aux_words = if aux.is_empty() {
        Vec::new()
    } else {
        got.pop().unwrap()
    };
    let mut packed = got.pop().unwrap();
    let scan_words = got.pop().unwrap();
    let counter_words = got.pop().unwrap();
    let roots = got.pop().unwrap();
    let final_insts = got.pop().unwrap();
    if counter_words.len() < 8 || counter_words[6] != 1 {
        return Err("dominators did not converge".into());
    }
    if counter_words[7] != 1 || counter_words[5] > cap {
        return Err("liveness did not converge".into());
    }
    let count = scan_words.last().copied().unwrap_or(0);
    if count > n_inst {
        return Err("the packed instruction count exceeded the block".into());
    }
    if count == 0 {
        packed.clear();
    } else {
        let words = count as usize * 8;
        if packed.len() < words {
            return Err("the packed instruction buffer is short".into());
        }
        packed.truncate(words);
    }
    Ok(CfgGpu {
        insts: final_insts,
        aux: aux_words,
        roots,
        folded: counter_words[0],
        cse: counter_words[1],
        dce: counter_words[2],
        live_rounds: counter_words[5],
        packed,
    })
}
