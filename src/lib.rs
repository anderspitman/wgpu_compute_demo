use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::mpsc,
    thread,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use wgpu::util::DeviceExt;

const BYTES_PER_F32: u64 = std::mem::size_of::<f32>() as u64;
const MIB: u64 = 1024 * 1024;
const WORKGROUP_SIZE: u32 = 16;
const PARAMS_BYTES: u64 = std::mem::size_of::<Params>() as u64;

const MATMUL_WGSL: &str = r#"
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0)
var<storage, read> a: array<f32>;

@group(0) @binding(1)
var<storage, read> b: array<f32>;

@group(0) @binding(2)
var<storage, read_write> c: array<f32>;

@group(0) @binding(3)
var<uniform> params: Params;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    let n = params.n;

    if (row >= n || col >= n) {
        return;
    }

    var sum = 0.0;
    var k = 0u;
    loop {
        if (k >= n) {
            break;
        }
        sum = sum + a[row * n + k] * b[k * n + col];
        k = k + 1u;
    }

    c[row * n + col] = sum;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Params {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

unsafe impl bytemuck::Zeroable for Params {}
unsafe impl bytemuck::Pod for Params {}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum PowerPreferenceArg {
    None,
    Low,
    High,
}

impl From<PowerPreferenceArg> for wgpu::PowerPreference {
    fn from(value: PowerPreferenceArg) -> Self {
        match value {
            PowerPreferenceArg::None => wgpu::PowerPreference::None,
            PowerPreferenceArg::Low => wgpu::PowerPreference::LowPower,
            PowerPreferenceArg::High => wgpu::PowerPreference::HighPerformance,
        }
    }
}

#[derive(Clone, Debug, Parser)]
#[command(
    author,
    version,
    about = "wgpu compute load demo with controllable allocation size and run time"
)]
pub struct Args {
    /// GPU selection: default, all, or comma-separated short names from --list-gpus.
    #[arg(long = "gpu", alias = "gpus", default_value = "default")]
    pub gpu: String,

    /// Approximate GPU-visible allocation target per selected GPU, in MiB.
    /// Includes A/B/C matrices plus padding.
    #[arg(long, default_value_t = 256.0, value_parser = parse_nonnegative_f64)]
    pub vram_mib: f64,

    /// Timed compute duration. One warmup dispatch is run first by default.
    #[arg(long, default_value_t = 5.0, value_parser = parse_nonnegative_f64)]
    pub seconds: f64,

    /// Matrix dimension for C = A x B. Compute cost per dispatch is ~2*N^3 FLOPs.
    #[arg(long, default_value_t = 1024, value_parser = parse_positive_u32)]
    pub n: u32,

    /// Number of matmul dispatches submitted before waiting for the GPU.
    /// Larger values reduce CPU overhead but can overshoot --seconds by more.
    #[arg(long, default_value_t = 1, value_parser = parse_positive_u32)]
    pub submit_batch: u32,

    /// Warmup dispatches to run before the timed section.
    #[arg(long, default_value_t = 1, value_parser = parse_nonnegative_u32)]
    pub warmup_dispatches: u32,

    /// Verify the last GPU result against a CPU matmul. Use small N; this is O(N^3) on the CPU.
    #[arg(long)]
    pub verify: bool,

    /// Touch padding buffers with a GPU clear after allocation, making memory use more visible.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub touch_padding: bool,

    /// Maximum size of each padding buffer chunk, in MiB.
    #[arg(long, default_value_t = 256, value_parser = parse_positive_u64)]
    pub max_pad_chunk_mib: u64,

    /// Adapter power preference used for --gpu default.
    #[arg(long, value_enum, default_value = "high")]
    pub power_preference: PowerPreferenceArg,

    /// Request a fallback/software adapter for --gpu default.
    #[arg(long)]
    pub force_fallback_adapter: bool,

    /// Print available GPUs, their short names, and selection examples, then exit.
    #[arg(long = "list-gpus", alias = "list-adapters")]
    pub list_gpus: bool,
}

#[derive(Debug)]
pub struct RunStats {
    pub gpu_short_name: String,
    pub adapter_name: String,
    pub backend: wgpu::Backend,
    pub matrix_n: u32,
    pub target_bytes: u64,
    pub compute_bytes: u64,
    pub padding_bytes: u64,
    pub timed_dispatches: u64,
    pub elapsed_seconds: f64,
    pub approx_tflops: f64,
    pub verified: Option<bool>,
}

struct NamedAdapter {
    short_name: String,
    aliases: Vec<String>,
    adapter: wgpu::Adapter,
    info: wgpu::AdapterInfo,
}

pub async fn run(args: Args) -> Result<Vec<RunStats>> {
    let instance = wgpu::Instance::default();

    if args.list_gpus {
        list_gpus(&instance).await;
        return Ok(Vec::new());
    }

    let selection = args.gpu.trim().to_ascii_lowercase();
    if selection == "default" {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: args.power_preference.into(),
                force_fallback_adapter: args.force_fallback_adapter,
                compatible_surface: None,
            })
            .await
            .context("requesting a wgpu adapter")?;

        return run_on_adapter(args, "default".to_string(), String::new(), adapter)
            .await
            .map(|stats| vec![stats]);
    }

    let adapters = enumerate_named_adapters(&instance).await;
    let selected = select_adapters(&selection, adapters)?;

    if selected.is_empty() {
        bail!("no GPUs selected");
    }

    let mut handles = Vec::with_capacity(selected.len());
    for target in selected {
        let thread_args = args.clone();
        let short_name = target.short_name;
        let log_prefix = short_name.clone();
        let adapter = target.adapter;
        handles.push(thread::spawn(move || {
            pollster::block_on(run_on_adapter(thread_args, short_name, log_prefix, adapter))
        }));
    }

    let mut results = Vec::new();
    for handle in handles {
        match handle.join() {
            Ok(result) => results.push(result?),
            Err(_) => bail!("GPU worker thread panicked"),
        }
    }

    Ok(results)
}

async fn run_on_adapter(
    args: Args,
    gpu_short_name: String,
    log_prefix: String,
    adapter: wgpu::Adapter,
) -> Result<RunStats> {
    let target_bytes = mib_to_bytes(args.vram_mib)?;
    let matrix_bytes = matrix_byte_len(args.n)?;
    let compute_bytes = compute_byte_len(args.n)?;
    let workgroups = args.n.div_ceil(WORKGROUP_SIZE);

    let info = adapter.get_info();
    let adapter_limits = adapter.limits();

    validate_limits(args.n, matrix_bytes, workgroups, &adapter_limits)?;

    // Request the adapter's buffer-related maxima so large matrices/padding are allowed when
    // the backend supports them, while keeping the rest of the limits at portable defaults.
    let required_limits = wgpu::Limits {
        max_buffer_size: adapter_limits.max_buffer_size,
        max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
        max_compute_workgroups_per_dimension: adapter_limits.max_compute_workgroups_per_dimension,
        ..wgpu::Limits::default()
    };

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("wgpu compute demo device"),
            required_features: wgpu::Features::empty(),
            required_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        })
        .await
        .context("requesting a wgpu device")?;

    log_line(
        &log_prefix,
        format!(
            "Adapter: {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        ),
    );
    log_line(
        &log_prefix,
        format!(
            "Matrix: {} x {} f32 ({}) each",
            args.n,
            args.n,
            format_bytes(matrix_bytes)
        ),
    );

    let a_data = make_input(args.n, 17, 0.001);
    let b_data = make_input(args.n, 29, 0.002);

    let a_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("matrix A"),
        contents: bytemuck::cast_slice(&a_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("matrix B"),
        contents: bytemuck::cast_slice(&b_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let c_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("matrix C"),
        size: matrix_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params = Params {
        n: args.n,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let padding_target = target_bytes.saturating_sub(compute_bytes);
    let padding_buffers = allocate_padding_buffers(
        &device,
        padding_target,
        args.max_pad_chunk_mib.saturating_mul(MIB),
    )?;
    let padding_bytes: u64 = padding_buffers.iter().map(|(_, size)| *size).sum();

    log_line(
        &log_prefix,
        format!(
            "Allocation target: {}; compute buffers: {}; padding: {} in {} buffer(s); total: {}",
            format_bytes(target_bytes),
            format_bytes(compute_bytes),
            format_bytes(padding_bytes),
            padding_buffers.len(),
            format_bytes(compute_bytes + padding_bytes)
        ),
    );

    if args.touch_padding && !padding_buffers.is_empty() {
        let start = Instant::now();
        touch_padding_buffers(&device, &queue, &padding_buffers)?;
        log_line(
            &log_prefix,
            format!(
                "Touched padding buffers in {:.3}s",
                start.elapsed().as_secs_f64()
            ),
        );
    }

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("matmul bind group layout"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("matmul bind group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: a_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: c_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params_buffer.as_entire_binding(),
            },
        ],
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("naive f32 matmul shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(MATMUL_WGSL)),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("matmul pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("naive f32 matmul pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    if args.warmup_dispatches > 0 {
        submit_matmul_batch(
            &device,
            &queue,
            &pipeline,
            &bind_group,
            workgroups,
            args.warmup_dispatches,
        )?;
    }

    let timed_start = Instant::now();
    let mut timed_dispatches = 0u64;
    while timed_start.elapsed().as_secs_f64() < args.seconds {
        submit_matmul_batch(
            &device,
            &queue,
            &pipeline,
            &bind_group,
            workgroups,
            args.submit_batch,
        )?;
        timed_dispatches += args.submit_batch as u64;
    }
    let elapsed = timed_start.elapsed().as_secs_f64();

    let flops = 2.0 * (args.n as f64).powi(3) * timed_dispatches as f64;
    let approx_tflops = if elapsed > 0.0 {
        flops / elapsed / 1.0e12
    } else {
        0.0
    };

    log_line(&log_prefix, format!("Elapsed: {:.3}s", elapsed));
    log_line(&log_prefix, format!("Timed dispatches: {timed_dispatches}"));
    log_line(
        &log_prefix,
        format!("Approx throughput: {:.3} TFLOP/s", approx_tflops),
    );

    let verified = if args.verify {
        let ok = verify_result(
            &device,
            &queue,
            &c_buffer,
            matrix_bytes,
            args.n,
            &a_data,
            &b_data,
        )?;
        log_line(
            &log_prefix,
            format!("Verification: {}", if ok { "ok" } else { "FAILED" }),
        );
        Some(ok)
    } else {
        None
    };

    Ok(RunStats {
        gpu_short_name,
        adapter_name: info.name,
        backend: info.backend,
        matrix_n: args.n,
        target_bytes,
        compute_bytes,
        padding_bytes,
        timed_dispatches,
        elapsed_seconds: elapsed,
        approx_tflops,
        verified,
    })
}

async fn enumerate_named_adapters(instance: &wgpu::Instance) -> Vec<NamedAdapter> {
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
    let infos: Vec<_> = adapters.iter().map(wgpu::Adapter::get_info).collect();
    let base_aliases: Vec<_> = infos.iter().map(adapter_base_alias).collect();

    let mut counts: HashMap<String, usize> = HashMap::new();
    for alias in &base_aliases {
        if !alias.is_empty() {
            *counts.entry(alias.clone()).or_default() += 1;
        }
    }

    let mut seen: HashMap<String, usize> = HashMap::new();
    adapters
        .into_iter()
        .enumerate()
        .map(|(index, adapter)| {
            let short_name = format!("gpu{index}");
            let base_alias = &base_aliases[index];
            let mut aliases = Vec::new();
            if !base_alias.is_empty() {
                if counts.get(base_alias).copied().unwrap_or_default() == 1 {
                    aliases.push(base_alias.clone());
                } else {
                    let ordinal = seen.entry(base_alias.clone()).or_default();
                    aliases.push(format!("{base_alias}-{ordinal}"));
                    *ordinal += 1;
                }
            }

            NamedAdapter {
                short_name,
                aliases,
                adapter,
                info: infos[index].clone(),
            }
        })
        .collect()
}

async fn list_gpus(instance: &wgpu::Instance) {
    let adapters = enumerate_named_adapters(instance).await;
    if adapters.is_empty() {
        println!("No GPUs found");
        return;
    }

    println!("Available GPUs:");
    for adapter in &adapters {
        let aliases = if adapter.aliases.is_empty() {
            String::from("-")
        } else {
            adapter.aliases.join(", ")
        };
        println!(
            "  {:<5} aliases: {:<16} {} ({:?}, {:?}) driver={} {} max_buffer={} max_storage_binding={}",
            adapter.short_name,
            aliases,
            adapter.info.name,
            adapter.info.backend,
            adapter.info.device_type,
            adapter.info.driver,
            adapter.info.driver_info,
            format_bytes(adapter.info_limits_max_buffer_size()),
            format_bytes(adapter.info_limits_max_storage_buffer_binding_size()),
        );
    }

    println!();
    println!("GPU selection examples:");
    println!("  --gpu default       Use wgpu's default adapter selection (current behavior).");
    println!("  --gpu all           Run on all listed GPUs in parallel.");
    println!("  --gpu gpu1          Run on one listed GPU by short name.");
    println!("  --gpu gpu0,gpu1     Run on a selected subset in parallel.");
    println!("  --gpu rx6600        Aliases shown above can also be used when unique.");
    println!();
    println!("Note: --vram-mib is per selected GPU, not total across all GPUs.");
}

trait NamedAdapterLimitInfo {
    fn info_limits_max_buffer_size(&self) -> u64;
    fn info_limits_max_storage_buffer_binding_size(&self) -> u64;
}

impl NamedAdapterLimitInfo for NamedAdapter {
    fn info_limits_max_buffer_size(&self) -> u64 {
        self.adapter.limits().max_buffer_size
    }

    fn info_limits_max_storage_buffer_binding_size(&self) -> u64 {
        self.adapter.limits().max_storage_buffer_binding_size
    }
}

fn select_adapters(selection: &str, adapters: Vec<NamedAdapter>) -> Result<Vec<NamedAdapter>> {
    if selection == "all" {
        return Ok(adapters);
    }

    if selection == "default" {
        bail!("internal error: default GPU selection should not use enumerate path");
    }

    let mut name_to_index = HashMap::new();
    for (index, adapter) in adapters.iter().enumerate() {
        name_to_index.insert(adapter.short_name.to_ascii_lowercase(), index);
        for alias in &adapter.aliases {
            name_to_index.insert(alias.to_ascii_lowercase(), index);
        }
    }

    let mut selected_indices = Vec::new();
    let mut seen_indices = HashSet::new();
    for token in selection
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let key = token.to_ascii_lowercase();
        let Some(&index) = name_to_index.get(&key) else {
            bail!("unknown GPU short name '{token}'. Run --list-gpus to see valid names");
        };
        if seen_indices.insert(index) {
            selected_indices.push(index);
        }
    }

    let mut adapters: Vec<_> = adapters.into_iter().map(Some).collect();
    let mut selected = Vec::with_capacity(selected_indices.len());
    for index in selected_indices {
        selected.push(adapters[index].take().expect("selected adapter missing"));
    }

    Ok(selected)
}

fn adapter_base_alias(info: &wgpu::AdapterInfo) -> String {
    let tokens = alphanumeric_tokens(&info.name);

    for pair in tokens.windows(2) {
        let model_prefix = pair[0].as_str();
        let model_number = pair[1].as_str();
        if matches!(model_prefix, "rtx" | "gtx" | "rx" | "arc")
            && model_number.chars().any(|c| c.is_ascii_digit())
        {
            return format!("{model_prefix}{model_number}");
        }
    }

    for token in &tokens {
        if token.len() >= 4 && token.chars().any(|c| c.is_ascii_digit()) {
            return token.clone();
        }
    }

    format!("vendor{:04x}-device{:04x}", info.vendor, info.device)
}

fn alphanumeric_tokens(value: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }

    if !current.is_empty() {
        tokens.push(current);
    }

    tokens
}

fn log_line(prefix: &str, message: String) {
    if prefix.is_empty() {
        println!("{message}");
    } else {
        println!("[{prefix}] {message}");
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

fn submit_matmul_batch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: u32,
    dispatches: u32,
) -> Result<()> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("matmul batch encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("matmul batch"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        for _ in 0..dispatches {
            pass.dispatch_workgroups(workgroups, workgroups, 1);
        }
    }
    let submission = queue.submit(Some(encoder.finish()));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .context("waiting for matmul batch")?;
    Ok(())
}

fn allocate_padding_buffers(
    device: &wgpu::Device,
    padding_bytes: u64,
    requested_max_chunk_bytes: u64,
) -> Result<Vec<(wgpu::Buffer, u64)>> {
    let mut remaining = round_down_to_4(padding_bytes);
    if remaining == 0 {
        return Ok(Vec::new());
    }

    let max_buffer_size = round_down_to_4(device.limits().max_buffer_size);
    let requested_max_chunk_bytes = round_down_to_4(requested_max_chunk_bytes);
    let chunk_limit = max_buffer_size.min(requested_max_chunk_bytes);
    if chunk_limit == 0 {
        bail!("padding chunk limit is zero; increase --max-pad-chunk-mib");
    }

    let mut buffers = Vec::new();
    while remaining > 0 {
        let chunk_size = remaining.min(chunk_limit);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("padding buffer"),
            size: chunk_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        buffers.push((buffer, chunk_size));
        remaining -= chunk_size;
    }

    Ok(buffers)
}

fn touch_padding_buffers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffers: &[(wgpu::Buffer, u64)],
) -> Result<()> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("touch padding encoder"),
    });
    for (buffer, _) in buffers {
        encoder.clear_buffer(buffer, 0, None);
    }
    let submission = queue.submit(Some(encoder.finish()));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .context("waiting for padding clear")?;
    Ok(())
}

fn verify_result(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    c_buffer: &wgpu::Buffer,
    matrix_bytes: u64,
    n: u32,
    a_data: &[f32],
    b_data: &[f32],
) -> Result<bool> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("matrix C readback"),
        size: matrix_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("verify readback encoder"),
    });
    encoder.copy_buffer_to_buffer(c_buffer, 0, &readback, 0, matrix_bytes);
    let submission = queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });

    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .context("waiting for readback")?;
    rx.recv()
        .context("receiving readback map result")?
        .context("mapping readback buffer")?;

    let mapped = slice.get_mapped_range();
    let gpu_result: &[f32] = bytemuck::cast_slice(&mapped);
    let cpu_result = cpu_matmul(n, a_data, b_data);
    let max_abs_diff = gpu_result
        .iter()
        .zip(cpu_result.iter())
        .map(|(gpu, cpu)| (gpu - cpu).abs())
        .fold(0.0f32, f32::max);
    drop(mapped);
    readback.unmap();

    let tolerance = 1.0e-3f32.max(n as f32 * 1.0e-5);
    println!("Max abs diff: {max_abs_diff:.6} (tolerance {tolerance:.6})");
    Ok(max_abs_diff <= tolerance)
}

fn validate_limits(
    n: u32,
    matrix_bytes: u64,
    workgroups: u32,
    limits: &wgpu::Limits,
) -> Result<()> {
    if matrix_bytes > limits.max_buffer_size {
        bail!(
            "one matrix is {}, but this adapter's max_buffer_size is {}; lower --n",
            format_bytes(matrix_bytes),
            format_bytes(limits.max_buffer_size)
        );
    }
    if matrix_bytes > limits.max_storage_buffer_binding_size {
        bail!(
            "one matrix is {}, but this adapter's max_storage_buffer_binding_size is {}; lower --n",
            format_bytes(matrix_bytes),
            format_bytes(limits.max_storage_buffer_binding_size)
        );
    }
    if workgroups > limits.max_compute_workgroups_per_dimension {
        bail!(
            "N={n} needs {workgroups} workgroups per dimension, but adapter limit is {}; lower --n",
            limits.max_compute_workgroups_per_dimension
        );
    }
    Ok(())
}

fn matrix_byte_len(n: u32) -> Result<u64> {
    let n = n as u64;
    n.checked_mul(n)
        .and_then(|elements| elements.checked_mul(BYTES_PER_F32))
        .context("matrix byte size overflow")
}

fn compute_byte_len(n: u32) -> Result<u64> {
    matrix_byte_len(n)?
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_add(PARAMS_BYTES))
        .context("compute buffer byte size overflow")
}

fn mib_to_bytes(mib: f64) -> Result<u64> {
    if !mib.is_finite() || mib < 0.0 {
        bail!("MiB value must be finite and non-negative");
    }
    let bytes = mib * MIB as f64;
    if bytes > u64::MAX as f64 {
        bail!("MiB value is too large");
    }
    Ok(round_down_to_4(bytes as u64))
}

fn round_down_to_4(value: u64) -> u64 {
    value & !3
}

fn make_input(n: u32, multiplier: u32, scale: f32) -> Vec<f32> {
    let elements = n as usize * n as usize;
    (0..elements)
        .map(|i| (((i as u32).wrapping_mul(multiplier) % 997) as f32) * scale)
        .collect()
}

fn cpu_matmul(n: u32, a: &[f32], b: &[f32]) -> Vec<f32> {
    let n = n as usize;
    let mut c = vec![0.0f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let mut sum = 0.0f32;
            for k in 0..n {
                sum += a[row * n + k] * b[k * n + col];
            }
            c[row * n + col] = sum;
        }
    }
    c
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = (1024 * 1024 * 1024) as f64;
    const MIB_F: f64 = (1024 * 1024) as f64;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / MIB_F)
    } else {
        format!("{bytes} B")
    }
}

fn parse_nonnegative_f64(s: &str) -> std::result::Result<f64, String> {
    let value: f64 = s.parse().map_err(|_| "expected a number".to_string())?;
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err("expected a finite, non-negative number".to_string())
    }
}

fn parse_positive_u32(s: &str) -> std::result::Result<u32, String> {
    let value: u32 = s.parse().map_err(|_| "expected an integer".to_string())?;
    if value > 0 {
        Ok(value)
    } else {
        Err("expected a positive integer".to_string())
    }
}

fn parse_nonnegative_u32(s: &str) -> std::result::Result<u32, String> {
    s.parse().map_err(|_| "expected an integer".to_string())
}

fn parse_positive_u64(s: &str) -> std::result::Result<u64, String> {
    let value: u64 = s.parse().map_err(|_| "expected an integer".to_string())?;
    if value > 0 {
        Ok(value)
    } else {
        Err("expected a positive integer".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_calculations_are_expected() {
        assert_eq!(matrix_byte_len(1).unwrap(), 4);
        assert_eq!(matrix_byte_len(1024).unwrap(), 4 * 1024 * 1024);
        assert_eq!(compute_byte_len(1).unwrap(), 12 + PARAMS_BYTES);
        assert_eq!(mib_to_bytes(1.5).unwrap(), 1_572_864);
    }

    #[test]
    fn cpu_matmul_matches_hand_computed_result() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let c = cpu_matmul(2, &a, &b);
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn round_down_to_4_works() {
        assert_eq!(round_down_to_4(0), 0);
        assert_eq!(round_down_to_4(1), 0);
        assert_eq!(round_down_to_4(4), 4);
        assert_eq!(round_down_to_4(7), 4);
    }

    #[test]
    fn adapter_alias_finds_common_gpu_model_names() {
        let mut info = wgpu::AdapterInfo {
            name: "Virtio-GPU Venus (AMD Radeon RX 6600 (RADV NAVI23))".to_string(),
            vendor: 0x1002,
            device: 0x73ff,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
            device_pci_bus_id: String::new(),
            subgroup_min_size: 0,
            subgroup_max_size: 0,
            transient_saves_memory: false,
        };
        assert_eq!(adapter_base_alias(&info), "rx6600");

        info.name = "Virtio-GPU Venus (NVIDIA GeForce RTX 3060)".to_string();
        assert_eq!(adapter_base_alias(&info), "rtx3060");
    }
}
