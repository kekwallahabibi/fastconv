use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};

use fastconv_domain::{
    CpuInfo, DetectedGpuBackend, DomainError, GpuAdapterInfo, GpuBackend, GpuCapability, GpuVendor,
    HostHardware, SimdLevel,
};

use crate::{ProbeError, available_cpu_threads};

/// Probes the local host for CPU topology, SIMD level, GPU adapters, and native GPU media backends.
///
/// Never spawns `ffmpeg`, `ffprobe`, or any external subprocess.
///
/// # Errors
///
/// Returns [`ProbeError`] if OS CPU parallelism, `/proc` topology files, or domain
/// validation fail.
pub fn detect_host_hardware() -> Result<HostHardware, ProbeError> {
    let cpu = detect_cpu()?;
    let gpu_adapters = detect_gpu_adapters()?;
    let gpu_backends = detect_gpu_backends(&gpu_adapters)?;
    Ok(HostHardware::new(cpu, gpu_adapters, gpu_backends))
}

fn detect_cpu() -> Result<CpuInfo, ProbeError> {
    let logical_threads = available_cpu_threads()?;
    let simd_level = detect_simd_level();
    let architecture = std::env::consts::ARCH.to_owned();

    #[cfg(any(target_os = "linux", target_os = "android"))]
    let (model_name, physical_cores, total_memory_bytes) = {
        let cpuinfo_path = Path::new("/proc/cpuinfo");
        let cpuinfo = match fs::read_to_string(cpuinfo_path) {
            Ok(content) => content,
            Err(err) if is_optional_sysfs_error(&err) => String::new(),
            Err(source) => {
                return Err(ProbeError::Io {
                    path: cpuinfo_path.to_path_buf(),
                    source,
                });
            }
        };
        let (model_name, physical_cores) = parse_linux_cpuinfo(&cpuinfo, logical_threads);

        let meminfo_path = Path::new("/proc/meminfo");
        let meminfo = match fs::read_to_string(meminfo_path) {
            Ok(content) => content,
            Err(err) if is_optional_sysfs_error(&err) => String::new(),
            Err(source) => {
                return Err(ProbeError::Io {
                    path: meminfo_path.to_path_buf(),
                    source,
                });
            }
        };
        let total_memory_bytes = parse_linux_meminfo_bytes(&meminfo);
        (model_name, physical_cores, total_memory_bytes)
    };

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let (model_name, physical_cores, total_memory_bytes) = (
        format!("{architecture} CPU"),
        logical_threads,
        None::<NonZeroU64>,
    );

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "aarch64"
    ))]
    let performance_cores = classify_performance_cores(&read_cpu_core_values(), physical_cores);
    #[cfg(not(all(
        any(target_os = "linux", target_os = "android"),
        target_arch = "aarch64"
    )))]
    let performance_cores = None;

    Ok(CpuInfo::new(
        &model_name,
        &architecture,
        physical_cores,
        logical_threads,
        simd_level,
        total_memory_bytes,
    )?
    .with_performance_cores(performance_cores))
}

fn detect_simd_level() -> SimdLevel {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            SimdLevel::X86Avx512
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdLevel::X86Avx2Fma
        } else if std::arch::is_x86_feature_detected!("avx2") {
            SimdLevel::X86Avx2
        } else if std::arch::is_x86_feature_detected!("avx") {
            SimdLevel::X86Avx
        } else if std::arch::is_x86_feature_detected!("sse4.2") {
            SimdLevel::X86Sse42
        } else if std::arch::is_x86_feature_detected!("sse2") {
            SimdLevel::X86Sse2
        } else {
            SimdLevel::Scalar
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sve2") {
            SimdLevel::ArmSve2
        } else if std::arch::is_aarch64_feature_detected!("sve") {
            SimdLevel::ArmSve
        } else if std::arch::is_aarch64_feature_detected!("i8mm") {
            SimdLevel::ArmNeonI8mm
        } else if std::arch::is_aarch64_feature_detected!("dotprod") {
            SimdLevel::ArmNeonDotProd
        } else if std::arch::is_aarch64_feature_detected!("neon") {
            SimdLevel::ArmNeon
        } else {
            SimdLevel::Scalar
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdLevel::Scalar
    }
}

/// `/proc` and sysfs may be hidden by `SELinux` or absent on a minimal Android image.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn is_optional_sysfs_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
    )
}

// `cpu_capacity` is an ARM big.LITTLE signal. On x86 the only fallback is
// `cpuinfo_max_freq`, where SMT threads would be miscounted as physical cores.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn is_cpu_dir_name(name: &str) -> bool {
    name.strip_prefix("cpu")
        .is_some_and(|index| !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit()))
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn read_sysfs_u64(path: &Path) -> Option<u64> {
    // Capacity and frequency files are optional and may be restricted by `SELinux`.
    let Ok(content) = fs::read_to_string(path) else {
        return None;
    };
    content.trim().parse::<u64>().ok()
}

/// Reads one value per CPU from `cpu_capacity`, falling back to `cpuinfo_max_freq`.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn read_cpu_core_values() -> Vec<u64> {
    let cpu_root = Path::new("/sys/devices/system/cpu");
    let Ok(entries) = fs::read_dir(cpu_root) else {
        return Vec::new();
    };

    let mut capacities = Vec::new();
    let mut max_freqs = Vec::new();
    for entry_result in entries {
        // A partial CPU set can misclassify cores, so report unknown topology.
        let Ok(entry) = entry_result else {
            return Vec::new();
        };
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !is_cpu_dir_name(name) {
            continue;
        }
        let cpu_dir = entry.path();
        let capacity = read_sysfs_u64(&cpu_dir.join("cpu_capacity"));
        let max_freq = read_sysfs_u64(&cpu_dir.join("cpufreq/cpuinfo_max_freq"));
        if capacity.is_none() && max_freq.is_none() {
            return Vec::new();
        }
        if let Some(value) = capacity {
            capacities.push(value);
        }
        if let Some(value) = max_freq {
            max_freqs.push(value);
        }
    }
    resolve_cpu_core_values(&capacities, &max_freqs)
}

#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
fn resolve_cpu_core_values(capacities: &[u64], max_freqs: &[u64]) -> Vec<u64> {
    let capacities_differ = capacities.windows(2).any(|pair| pair[0] != pair[1]);
    if capacities.len() >= 2 && capacities.len() >= max_freqs.len() && capacities_differ {
        capacities.to_vec()
    } else if !max_freqs.is_empty() {
        max_freqs.to_vec()
    } else {
        capacities.to_vec()
    }
}

/// Counts cores above the lowest cluster. Homogeneous or partial hosts report `None`.
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
fn classify_performance_cores(
    values: &[u64],
    physical_cores: NonZeroUsize,
) -> Option<NonZeroUsize> {
    // A partial reading would compare the wrong set of CPUs.
    if values.len() < physical_cores.get() {
        return None;
    }
    let min_value = *values.iter().min()?;
    if values.len() < 2 || values.iter().all(|&value| value == min_value) {
        return None;
    }
    let performance = values.iter().filter(|&&value| value > min_value).count();
    NonZeroUsize::new(performance.clamp(1, physical_cores.get()))
}

fn parse_linux_cpuinfo(content: &str, logical_threads: NonZeroUsize) -> (String, NonZeroUsize) {
    let mut model_name: Option<String> = None;
    let mut hardware: Option<String> = None;
    let mut processor: Option<String> = None;
    let mut cpu_implementer: Option<String> = None;
    let mut cpu_part: Option<String> = None;
    let mut core_pairs = BTreeSet::new();
    let mut max_cpu_cores: Option<usize> = None;

    let mut current_physical_id: Option<u32> = None;
    let mut current_core_id: Option<u32> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            if let (Some(phys), Some(core)) = (current_physical_id, current_core_id) {
                core_pairs.insert((phys, core));
            }
            current_physical_id = None;
            current_core_id = None;
            continue;
        }

        let Some((raw_key, raw_value)) = line.split_once(':') else {
            continue;
        };
        let key = raw_key.trim();
        let value = raw_value.trim();

        match key {
            "processor" => {
                if let (Some(phys), Some(core)) = (current_physical_id, current_core_id) {
                    core_pairs.insert((phys, core));
                }
                current_physical_id = None;
                current_core_id = None;
            }
            // `Hardware` commonly trails the per-CPU blocks on ARM, so it is
            // ranked separately instead of overwriting an explicit model name.
            "model name" if model_name.is_none() && !value.is_empty() => {
                model_name = Some(value.to_owned());
            }
            "Hardware" if hardware.is_none() && !value.is_empty() => {
                hardware = Some(value.to_owned());
            }
            "Processor" if processor.is_none() && !value.is_empty() => {
                processor = Some(value.to_owned());
            }
            "CPU implementer" if cpu_implementer.is_none() && !value.is_empty() => {
                cpu_implementer = Some(value.to_owned());
            }
            "CPU part" if cpu_part.is_none() && !value.is_empty() => {
                cpu_part = Some(value.to_owned());
            }
            "physical id" => {
                if let Ok(id) = value.parse::<u32>() {
                    current_physical_id = Some(id);
                }
            }
            "core id" => {
                if let Ok(id) = value.parse::<u32>() {
                    current_core_id = Some(id);
                }
            }
            "cpu cores" => {
                if let Ok(count) = value.parse::<usize>()
                    && count > 0
                {
                    max_cpu_cores = Some(max_cpu_cores.map_or(count, |prev| prev.max(count)));
                }
            }
            _ => {}
        }
    }

    if let (Some(phys), Some(core)) = (current_physical_id, current_core_id) {
        core_pairs.insert((phys, core));
    }

    let raw_physical = if !core_pairs.is_empty() {
        core_pairs.len()
    } else if let Some(cores) = max_cpu_cores {
        cores
    } else {
        logical_threads.get()
    };

    // Clamp to logical_threads so cgroup/affinity limits never violate logical_threads >= physical_cores.
    let clamped = raw_physical.clamp(1, logical_threads.get());
    let physical_cores = NonZeroUsize::new(clamped).unwrap_or(logical_threads);
    let resolved_model = model_name
        .or(hardware)
        .or(processor)
        .or_else(|| synthesize_arm_cpu_name(cpu_implementer.as_deref(), cpu_part.as_deref()))
        .unwrap_or_else(|| format!("{} CPU", std::env::consts::ARCH));

    (resolved_model, physical_cores)
}

fn parse_hex_id(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u32::from_str_radix(hex, 16).ok()
}

fn synthesize_arm_cpu_name(implementer: Option<&str>, part: Option<&str>) -> Option<String> {
    let (implementer_raw, part_raw) = (implementer?, part?);
    let implementer_id = parse_hex_id(implementer_raw)?;
    let part_id = parse_hex_id(part_raw)?;
    let vendor = match implementer_id {
        0x51 => "Qualcomm",
        0x61 => "Apple",
        0x42 => "Broadcom",
        _ => "ARM",
    };
    let core = match (implementer_id, part_id) {
        (0x41, 0xd03) => "Cortex-A53",
        (0x41, 0xd05) => "Cortex-A55",
        (0x41, 0xd07) => "Cortex-A57",
        (0x41, 0xd08) => "Cortex-A72",
        (0x41, 0xd09) => "Cortex-A73",
        (0x41, 0xd0a) => "Cortex-A75",
        (0x41, 0xd0b) => "Cortex-A76",
        (0x41, 0xd0c) => "Neoverse-N1",
        (0x41, 0xd0d) => "Cortex-A77",
        (0x41, 0xd41) => "Cortex-A78",
        _ => return Some(format!("{vendor} CPU ({implementer_raw}:{part_raw})")),
    };
    Some(format!("{vendor} {core}"))
}

fn parse_linux_meminfo_bytes(content: &str) -> Option<NonZeroU64> {
    for line in content.lines() {
        let Some(rest) = line.strip_prefix("MemTotal:") else {
            continue;
        };
        let kb_token = rest.split_whitespace().next()?;
        let kb = kb_token.parse::<u64>().ok()?;
        return NonZeroU64::new(kb.checked_mul(1024)?);
    }
    None
}

#[cfg(any(target_os = "linux", target_os = "android"))]
struct NvidiaGpuInfo {
    slot: String,
    model: String,
    firmware: String,
}

/// Enumerates DRM card adapters once; vendor facts for backend classification reuse this scan.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn detect_gpu_adapters() -> Result<Vec<GpuAdapterInfo>, ProbeError> {
    let drm_dir = Path::new("/sys/class/drm");
    let entries = match fs::read_dir(drm_dir) {
        Ok(entries) => entries,
        Err(err) if is_optional_sysfs_error(&err) => return Ok(Vec::new()),
        Err(source) => {
            return Err(ProbeError::Io {
                path: drm_dir.to_path_buf(),
                source,
            });
        }
    };

    let nvidia_info = read_nvidia_gpu_information();
    let mut adapters = Vec::new();
    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(err) if is_optional_sysfs_error(&err) => continue,
            Err(source) => {
                return Err(ProbeError::Io {
                    path: drm_dir.to_path_buf(),
                    source,
                });
            }
        };
        let file_name = entry.file_name();
        let Some(card) = file_name.to_str() else {
            continue;
        };
        if !card.starts_with("card") || card.contains('-') {
            continue;
        }

        let device_dir = entry.path().join("device");
        let driver = read_kernel_driver(&device_dir.join("uevent"));
        let Some(vendor) = identify_gpu_vendor(read_pci_id(&device_dir.join("vendor")), &driver)
        else {
            continue;
        };
        let device_id = read_pci_id(&device_dir.join("device")).unwrap_or(0);
        let slot = device_dir.canonicalize().ok().and_then(|resolved| {
            resolved
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        });
        let (name, driver_info) = if vendor == GpuVendor::Nvidia {
            nvidia_adapter_details(&nvidia_info, slot.as_deref(), device_id)
        } else {
            (vendor_fallback_name(vendor, device_id), String::new())
        };

        adapters.push(GpuAdapterInfo::new(
            &name,
            vendor,
            device_id,
            &driver,
            &driver_info,
        )?);
    }

    Ok(adapters)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn detect_gpu_adapters() -> Result<Vec<GpuAdapterInfo>, ProbeError> {
    Ok(Vec::new())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_pci_id(path: &Path) -> Option<u32> {
    let content = fs::read_to_string(path).ok()?;
    let trimmed = content.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u32::from_str_radix(hex, 16).ok()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_kernel_driver(uevent_path: &Path) -> String {
    let Ok(content) = fs::read_to_string(uevent_path) else {
        return String::new();
    };
    for line in content.lines() {
        if let Some(driver) = line.strip_prefix("DRIVER=") {
            return driver.trim().to_owned();
        }
    }
    String::new()
}

/// Resolves a DRM adapter from its PCI vendor ID, falling back to the bound
/// driver when the vendor file is absent or unknown (common for `SoC` GPUs).
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn identify_gpu_vendor(vendor_id: Option<u32>, driver: &str) -> Option<GpuVendor> {
    match vendor_id.map(GpuVendor::from_pci_id) {
        Some(GpuVendor::Other(id)) => {
            Some(GpuVendor::from_kernel_driver(driver).unwrap_or(GpuVendor::Other(id)))
        }
        Some(known) => Some(known),
        None => GpuVendor::from_kernel_driver(driver),
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_nvidia_gpu_information() -> Vec<NvidiaGpuInfo> {
    let Ok(entries) = fs::read_dir(Path::new("/proc/driver/nvidia/gpus")) else {
        return Vec::new();
    };

    let mut result = Vec::new();
    for entry in entries.flatten() {
        let Ok(content) = fs::read_to_string(entry.path().join("information")) else {
            continue;
        };
        let mut slot = None;
        let mut model = None;
        let mut firmware = None;
        for line in content.lines() {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            match key.trim() {
                "Bus Location" => slot = Some(value.trim().to_owned()),
                "Model" => model = Some(value.trim().to_owned()),
                "GPU Firmware" | "Firmware Version" => firmware = Some(value.trim().to_owned()),
                _ => {}
            }
        }
        if let (Some(slot), Some(model)) = (slot, model) {
            result.push(NvidiaGpuInfo {
                slot,
                model,
                firmware: firmware.unwrap_or_default(),
            });
        }
    }
    result
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn nvidia_adapter_details(
    info: &[NvidiaGpuInfo],
    slot: Option<&str>,
    device_id: u32,
) -> (String, String) {
    let Some(slot) = slot else {
        return (
            vendor_fallback_name(GpuVendor::Nvidia, device_id),
            String::new(),
        );
    };
    match info
        .iter()
        .find(|entry| entry.slot.eq_ignore_ascii_case(slot))
    {
        Some(entry) => {
            let driver_info = if entry.firmware.is_empty() {
                format!("PCI 0x{device_id:04x}")
            } else {
                entry.firmware.clone()
            };
            (entry.model.clone(), driver_info)
        }
        None => (
            vendor_fallback_name(GpuVendor::Nvidia, device_id),
            String::new(),
        ),
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn vendor_fallback_name(vendor: GpuVendor, device_id: u32) -> String {
    let label = match vendor {
        GpuVendor::Nvidia => "NVIDIA GPU",
        GpuVendor::Amd => "AMD GPU",
        GpuVendor::Intel => "Intel GPU",
        GpuVendor::Apple => "Apple GPU",
        GpuVendor::Qualcomm => "Qualcomm GPU",
        GpuVendor::Arm => "Arm GPU",
        GpuVendor::Broadcom => "Broadcom GPU",
        GpuVendor::ImgTec => "Imagination GPU",
        GpuVendor::Other(_) => "GPU",
    };
    format!("{label} (PCI 0x{device_id:04x})")
}

#[cfg(target_os = "linux")]
fn detect_gpu_backends(adapters: &[GpuAdapterInfo]) -> Result<Vec<DetectedGpuBackend>, ProbeError> {
    let facts = gather_linux_probe_facts(adapters)?;
    Ok(classify_linux_gpu_backends(&facts, adapters)?)
}

// Android exposes MediaCodec via `libmediandk.so` rather than DRM sysfs, so it
// has its own, read-only probe facts. No Android/Kotlin project is involved.
#[cfg(target_os = "android")]
fn detect_gpu_backends(
    _adapters: &[GpuAdapterInfo],
) -> Result<Vec<DetectedGpuBackend>, ProbeError> {
    let facts = gather_android_probe_facts()?;
    Ok(classify_android_gpu_backends(&facts)?)
}

// Off Linux/Android there is no sysfs or NDK library to inspect, so no backend
// can be confirmed without guessing.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn detect_gpu_backends(
    _adapters: &[GpuAdapterInfo],
) -> Result<Vec<DetectedGpuBackend>, ProbeError> {
    Ok(Vec::new())
}

#[cfg(any(target_os = "linux", test))]
#[derive(Debug, Default)]
struct LinuxProbeFacts {
    drm_vendors: Vec<GpuVendor>,
    has_render_node: bool,
    has_nvidia_ctl: bool,
    nvenc_lib: Option<PathBuf>,
    nvcuvid_lib: Option<PathBuf>,
    vaapi_lib: Option<PathBuf>,
    vpl_or_mfx_lib: Option<PathBuf>,
    amf_lib: Option<PathBuf>,
    intel_vaapi_driver: Option<PathBuf>,
    amd_vaapi_driver: Option<PathBuf>,
    nvidia_vaapi_driver: Option<PathBuf>,
}

#[cfg(target_os = "linux")]
fn gather_linux_probe_facts(adapters: &[GpuAdapterInfo]) -> Result<LinuxProbeFacts, ProbeError> {
    let mut drm_vendors = Vec::new();
    for adapter in adapters {
        let vendor = adapter.vendor();
        if !drm_vendors.contains(&vendor) {
            drm_vendors.push(vendor);
        }
    }
    let has_render_node = has_drm_render_node(Path::new("/dev/dri"))?;
    let has_nvidia_ctl = Path::new("/dev/nvidiactl").exists();

    let lib_dirs = library_search_dirs();
    let dri_dirs = vaapi_driver_search_dirs();

    Ok(LinuxProbeFacts {
        drm_vendors,
        has_render_node,
        has_nvidia_ctl,
        nvenc_lib: find_first_file(&lib_dirs, &["libnvidia-encode.so.1", "libnvidia-encode.so"]),
        nvcuvid_lib: find_first_file(&lib_dirs, &["libnvcuvid.so.1", "libnvcuvid.so"]),
        vaapi_lib: find_first_file(&lib_dirs, &["libva.so.2", "libva.so"]),
        vpl_or_mfx_lib: find_first_file(&lib_dirs, &["libvpl.so.2", "libmfx.so.1"]),
        amf_lib: find_first_file(&lib_dirs, &["libamfrt64.so.1", "libamfrt64.so"]),
        intel_vaapi_driver: find_first_file(&dri_dirs, &["iHD_drv_video.so", "i965_drv_video.so"]),
        amd_vaapi_driver: find_first_file(&dri_dirs, &["radeonsi_drv_video.so"]),
        nvidia_vaapi_driver: find_first_file(&dri_dirs, &["nvidia_drv_video.so"]),
    })
}

#[cfg(target_os = "linux")]
fn has_drm_render_node(dri_dir: &Path) -> Result<bool, ProbeError> {
    let entries = match fs::read_dir(dri_dir) {
        Ok(entries) => entries,
        Err(err) if is_optional_sysfs_error(&err) => return Ok(false),
        Err(source) => {
            return Err(ProbeError::Io {
                path: dri_dir.to_path_buf(),
                source,
            });
        }
    };

    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(err) if is_optional_sysfs_error(&err) => continue,
            Err(source) => {
                return Err(ProbeError::Io {
                    path: dri_dir.to_path_buf(),
                    source,
                });
            }
        };
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("renderD"))
        {
            return Ok(true);
        }
    }

    Ok(false)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn library_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(ld_paths) = env::var_os("LD_LIBRARY_PATH") {
        dirs.extend(env::split_paths(&ld_paths));
    }
    dirs.extend(
        [
            "/usr/lib",
            "/usr/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/lib64",
            "/lib/x86_64-linux-gnu",
            "/run/opengl-driver/lib",
        ]
        .into_iter()
        .map(PathBuf::from),
    );
    dirs
}

#[cfg(target_os = "linux")]
fn vaapi_driver_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(env_paths) = env::var_os("LIBVA_DRIVERS_PATH") {
        dirs.extend(env::split_paths(&env_paths));
    }
    dirs.extend(
        [
            "/usr/lib/dri",
            "/usr/lib64/dri",
            "/usr/lib/x86_64-linux-gnu/dri",
            "/usr/lib/aarch64-linux-gnu/dri",
        ]
        .into_iter()
        .map(PathBuf::from),
    );
    dirs
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn find_first_file(dirs: &[PathBuf], candidates: &[&str]) -> Option<PathBuf> {
    for dir in dirs {
        for candidate in candidates {
            let full = dir.join(candidate);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn classify_linux_gpu_backends(
    facts: &LinuxProbeFacts,
    adapters: &[GpuAdapterInfo],
) -> Result<Vec<DetectedGpuBackend>, DomainError> {
    let has_vendor = |target: GpuVendor| {
        adapters.iter().any(|adapter| adapter.vendor() == target)
            || facts.drm_vendors.contains(&target)
    };

    let has_nvidia = has_vendor(GpuVendor::Nvidia) || facts.has_nvidia_ctl;
    let has_intel = has_vendor(GpuVendor::Intel);
    let has_amd = has_vendor(GpuVendor::Amd);

    let mut backends = Vec::new();

    if has_nvidia && let Some(nvenc_path) = &facts.nvenc_lib {
        let (capability, evidence) = match &facts.nvcuvid_lib {
            Some(cuvid_path) => (
                GpuCapability::VideoEncodeAndDecode,
                format!("{} + {}", nvenc_path.display(), cuvid_path.display()),
            ),
            None => (
                GpuCapability::VideoEncodeOnly,
                nvenc_path.display().to_string(),
            ),
        };
        backends.push(DetectedGpuBackend::new(
            GpuBackend::Nvenc,
            capability,
            &device_name_for(adapters, GpuVendor::Nvidia, "NVIDIA GPU"),
            &evidence,
        )?);
    }

    push_vaapi_backends(
        facts,
        adapters,
        has_intel,
        has_amd,
        has_nvidia,
        &mut backends,
    )?;

    if has_intel
        && facts.has_render_node
        && let Some(vpl_path) = &facts.vpl_or_mfx_lib
    {
        backends.push(DetectedGpuBackend::new(
            GpuBackend::Qsv,
            GpuCapability::VideoEncodeAndDecode,
            &device_name_for(adapters, GpuVendor::Intel, "Intel GPU"),
            &vpl_path.display().to_string(),
        )?);
    }

    if has_amd && let Some(amf_path) = &facts.amf_lib {
        backends.push(DetectedGpuBackend::new(
            GpuBackend::Amf,
            GpuCapability::VideoEncodeAndDecode,
            &device_name_for(adapters, GpuVendor::Amd, "AMD GPU"),
            &amf_path.display().to_string(),
        )?);
    }

    Ok(backends)
}

#[cfg(any(target_os = "linux", test))]
fn device_name_for(adapters: &[GpuAdapterInfo], target: GpuVendor, fallback: &str) -> String {
    adapters
        .iter()
        .find(|adapter| adapter.vendor() == target)
        .map_or_else(|| fallback.to_owned(), |adapter| adapter.name().to_owned())
}

#[cfg(any(target_os = "linux", test))]
fn push_vaapi_backends(
    facts: &LinuxProbeFacts,
    adapters: &[GpuAdapterInfo],
    has_intel: bool,
    has_amd: bool,
    has_nvidia: bool,
    backends: &mut Vec<DetectedGpuBackend>,
) -> Result<(), DomainError> {
    if !facts.has_render_node {
        return Ok(());
    }
    let Some(vaapi_path) = &facts.vaapi_lib else {
        return Ok(());
    };

    // libva-nvidia-driver wraps NVDEC for decode only and exposes no VAAPI encode entrypoints.
    let candidates = [
        (
            has_intel,
            GpuVendor::Intel,
            "Intel GPU",
            GpuCapability::VideoEncodeAndDecode,
            &facts.intel_vaapi_driver,
        ),
        (
            has_amd,
            GpuVendor::Amd,
            "AMD GPU",
            GpuCapability::VideoEncodeAndDecode,
            &facts.amd_vaapi_driver,
        ),
        (
            has_nvidia,
            GpuVendor::Nvidia,
            "NVIDIA GPU",
            GpuCapability::VideoDecodeOnly,
            &facts.nvidia_vaapi_driver,
        ),
    ];

    for (present, vendor, fallback, capability, driver_path_opt) in candidates {
        if present && let Some(driver_path) = driver_path_opt {
            backends.push(DetectedGpuBackend::new(
                GpuBackend::Vaapi,
                capability,
                &device_name_for(adapters, vendor, fallback),
                &format!("{} + {}", vaapi_path.display(), driver_path.display()),
            )?);
        }
    }

    Ok(())
}

/// Read-only facts about an Android `MediaCodec` installation. Kept as plain data
/// so classification is pure Rust and unit-testable on any host.
#[cfg(any(target_os = "android", test))]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct AndroidProbeFacts {
    mediandk_lib: Option<PathBuf>,
    api_level: Option<u32>,
    device_name: String,
    media_codecs_xml: Option<PathBuf>,
    /// Hardware encoder codecs (`h264`/`hevc`/`av1`) the platform codec
    /// registry lists with a non-software component name. Library presence
    /// alone never authorises a hardware encode plan.
    encode_codecs: Vec<&'static str>,
}

/// Parses `ro.build.version.sdk` from an Android `build.prop` body.
#[cfg(any(target_os = "android", test))]
fn parse_android_api_level(build_prop: &str) -> Option<u32> {
    android_build_prop_value(build_prop, "ro.build.version.sdk")?
        .parse::<u32>()
        .ok()
}

/// Parses the most specific human-readable device name from `build.prop`.
#[cfg(any(target_os = "android", test))]
fn parse_android_device_name(build_prop: &str) -> Option<String> {
    for key in ["ro.product.model", "ro.product.device"] {
        if let Some(value) = android_build_prop_value(build_prop, key)
            && !value.is_empty()
        {
            return Some(value.to_owned());
        }
    }
    None
}

#[cfg(any(target_os = "android", test))]
fn android_build_prop_value<'a>(build_prop: &'a str, key: &str) -> Option<&'a str> {
    for line in build_prop.lines() {
        if let Some((raw_key, value)) = line.split_once('=')
            && raw_key.trim() == key
        {
            return Some(value.trim());
        }
    }
    None
}

/// Removes `<!-- ... -->` blocks so a commented-out component is never treated
/// as a live encoder.
#[cfg(any(target_os = "android", test))]
fn strip_xml_comments(xml: &str) -> String {
    let mut clean = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        clean.push_str(&rest[..start]);
        if let Some(end) = rest[start + 4..].find("-->") {
            rest = &rest[start + 4 + end + 3..];
        } else {
            return clean;
        }
    }
    clean.push_str(rest);
    clean
}

/// One `name="..."` / `name='...'` attribute value inside an XML tag.
#[cfg(any(target_os = "android", test))]
fn xml_attribute(tag: &str, key: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pattern = format!("{key}={quote}");
        if let Some(start) = tag.find(&pattern)
            && let Some(end) = tag[start + pattern.len()..].find(quote)
        {
            return Some(tag[start + pattern.len()..start + pattern.len() + end].to_owned());
        }
    }
    None
}

/// Hardware encoder codecs listed under `<Encoders>` in `media_codecs.xml`,
/// skipping software components (`OMX.google.*`, `c2.android.*`, `android.*`,
/// case-insensitive). Every `<Encoders>` section is scanned because included
/// registries are concatenated into the same string.
#[cfg(any(target_os = "android", test))]
fn hardware_encode_codecs_from_xml(xml: &str) -> Vec<&'static str> {
    let clean = strip_xml_comments(xml);
    let mut found: Vec<&'static str> = Vec::new();
    let mut rest = clean.as_str();
    while let Some(start) = rest.find("<Encoders") {
        let Some(tag_end) = rest[start..].find('>') else {
            break;
        };
        let after_open = &rest[start + tag_end + 1..];
        let (section, tail) = match after_open.find("</Encoders>") {
            Some(end) => (&after_open[..end], &after_open[end + "</Encoders>".len()..]),
            None => (after_open, ""),
        };
        let mut section_rest = section;
        while let Some(codec_start) = section_rest.find("<MediaCodec") {
            let Some(codec_end) = section_rest[codec_start..].find('>') else {
                break;
            };
            let tag = &section_rest[codec_start..=codec_start + codec_end];
            let codec: Option<&'static str> = match xml_attribute(tag, "type").as_deref() {
                Some("video/avc") => Some("h264"),
                Some("video/hevc") => Some("hevc"),
                Some("video/av01") => Some("av1"),
                _ => None,
            };
            if let Some(codec) = codec
                && let Some(name) = xml_attribute(tag, "name")
            {
                let lowered = name.to_ascii_lowercase();
                let software = lowered.starts_with("omx.google.")
                    || lowered.starts_with("c2.android.")
                    || lowered.starts_with("android.");
                if !software && !found.contains(&codec) {
                    found.push(codec);
                }
            }
            section_rest = &section_rest[codec_start + codec_end + 1..];
        }
        rest = tail;
    }
    // Stable canonical order regardless of registry listing order.
    ["h264", "hevc", "av1"]
        .into_iter()
        .filter(|codec| found.contains(codec))
        .collect()
}

/// Names referenced by `<Include name="..."/>` in the root registry. Android
/// resolves these from the codec configuration directories.
#[cfg(any(target_os = "android", test))]
fn included_codec_files(xml: &str) -> Vec<String> {
    let mut names = Vec::new();
    let clean = strip_xml_comments(xml);
    let mut rest = clean.as_str();
    while let Some(start) = rest.find("<Include") {
        let Some(tag_end) = rest[start..].find('>') else {
            break;
        };
        let tag = &rest[start..=(start + tag_end)];
        for quote in ['"', '\''] {
            let pattern = format!("name={quote}");
            if let Some(name_start) = tag.find(&pattern)
                && let Some(name_end) = tag[name_start + pattern.len()..].find(quote)
            {
                names.push(
                    tag[name_start + pattern.len()..name_start + pattern.len() + name_end]
                        .to_owned(),
                );
                break;
            }
        }
        rest = &rest[start + tag_end + 1..];
    }
    names
}

/// Collects Android media facts without spawning any process or using FFI.
#[cfg(target_os = "android")]
fn gather_android_probe_facts() -> Result<AndroidProbeFacts, ProbeError> {
    let build_prop_path = Path::new("/system/build.prop");
    let build_prop = match fs::read_to_string(build_prop_path) {
        Ok(content) => content,
        Err(err) if is_optional_sysfs_error(&err) => String::new(),
        Err(source) => {
            return Err(ProbeError::Io {
                path: build_prop_path.to_path_buf(),
                source,
            });
        }
    };

    let mut lib_dirs = library_search_dirs();
    lib_dirs.push(PathBuf::from("/system/lib64"));
    lib_dirs.push(PathBuf::from("/system/lib"));
    let media_codecs = PathBuf::from("/vendor/etc/media_codecs.xml");
    // An unreadable registry means "encode not confirmed", never "encode confirmed".
    let root_xml = fs::read_to_string(&media_codecs).unwrap_or_default();
    let mut effective_xml = root_xml.clone();
    for include in included_codec_files(&root_xml) {
        for dir in ["/vendor/etc", "/system/etc", "/odm/etc", "/product/etc"] {
            let path = Path::new(dir).join(&include);
            if let Ok(content) = fs::read_to_string(&path) {
                effective_xml.push_str(&content);
            }
        }
    }
    // Hardware-component verification needs AMediaCodec_getName (API >= 28),
    // so encode is never claimed on older releases even if XML lists a codec.
    let api_level = parse_android_api_level(&build_prop);
    let encode_codecs = if api_level.is_some_and(|level| level >= 28) {
        hardware_encode_codecs_from_xml(&effective_xml)
    } else {
        Vec::new()
    };

    Ok(AndroidProbeFacts {
        mediandk_lib: find_first_file(&lib_dirs, &["libmediandk.so"]),
        api_level,
        device_name: parse_android_device_name(&build_prop)
            .unwrap_or_else(|| "Android device".to_owned()),
        media_codecs_xml: media_codecs.is_file().then_some(media_codecs),
        encode_codecs,
    })
}

/// Reports `MediaCodec` only when `libmediandk.so` is present and the API level
/// is `None` or at least 21. Surface zero-copy (API >= 26) is annotated in the
/// evidence; older devices get the buffer-only path. Hardware *encode* is only
/// claimed on API >= 28 (needed to verify the component) when the effective
/// platform codec registry actually lists a hardware encoder;
/// otherwise the backend is decode-only and the HEIC resolver rejects it
/// explicitly instead of approving an unavailable encoder.
///
/// # Errors
///
/// Returns [`DomainError::EmptyField`] if a validated backend cannot be built.
#[cfg(any(target_os = "android", test))]
fn classify_android_gpu_backends(
    facts: &AndroidProbeFacts,
) -> Result<Vec<DetectedGpuBackend>, DomainError> {
    let Some(lib) = &facts.mediandk_lib else {
        return Ok(Vec::new());
    };
    if facts.api_level.is_some_and(|level| level < 21) {
        return Ok(Vec::new());
    }

    let capability_note = match facts.api_level {
        Some(level) if level >= 26 => format!("API {level}, Surface zero-copy available"),
        Some(level) => format!("API {level}, buffer-only"),
        None => {
            "API level unknown, requiring at least API 21 (API 28 for verified hardware encode)"
                .to_owned()
        }
    };
    let codecs_note = facts
        .media_codecs_xml
        .as_ref()
        .map_or(String::new(), |codecs| format!(" + {}", codecs.display()));
    let has_hw_encode =
        facts.api_level.is_some_and(|level| level >= 28) && !facts.encode_codecs.is_empty();
    let encode_note = if has_hw_encode {
        format!(
            " + hardware encoders listed: {}",
            facts.encode_codecs.join(", ")
        )
    } else {
        " + HEVC encoder not confirmed".to_owned()
    };
    let evidence = format!(
        "{} ({capability_note}){codecs_note}{encode_note}",
        lib.display()
    );
    let device_name = if facts.device_name.is_empty() {
        "Android device"
    } else {
        &facts.device_name
    };
    let capability = if has_hw_encode {
        GpuCapability::VideoEncodeAndDecode
    } else {
        GpuCapability::VideoDecodeOnly
    };
    Ok(vec![
        DetectedGpuBackend::new(GpuBackend::MediaCodec, capability, device_name, &evidence)?
            .with_video_encode_codecs(if has_hw_encode {
                facts
                    .encode_codecs
                    .iter()
                    .filter_map(|name| match *name {
                        "h264" => Some(fastconv_domain::VideoCodec::H264),
                        "hevc" => Some(fastconv_domain::VideoCodec::Hevc),
                        "av1" => Some(fastconv_domain::VideoCodec::Av1),
                        _ => None,
                    })
                    .collect()
            } else {
                Vec::new()
            })?,
    ])
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::{
        LinuxProbeFacts, classify_linux_gpu_backends, classify_performance_cores,
        detect_host_hardware, identify_gpu_vendor, is_optional_sysfs_error, parse_linux_cpuinfo,
        parse_linux_meminfo_bytes, resolve_cpu_core_values,
    };
    use crate::ProbeError;
    use fastconv_domain::{DomainError, GpuAdapterInfo, GpuBackend, GpuCapability, GpuVendor};
    use std::io;
    use std::num::{NonZeroU64, NonZeroUsize};
    use std::path::PathBuf;

    #[test]
    fn detects_live_host_hardware() -> Result<(), ProbeError> {
        let host = detect_host_hardware()?;
        assert_ne!(host.cpu().model_name(), "");
        assert_ne!(host.cpu().architecture(), "");
        assert!(host.cpu().logical_threads() >= host.cpu().physical_cores());
        Ok(())
    }

    #[test]
    fn parses_linux_cpuinfo_physical_and_logical_cores() -> Result<(), DomainError> {
        let sample = "\
processor\t: 0
model name\t: Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz
physical id\t: 0
siblings\t: 8
core id\t\t: 0
cpu cores\t: 4

processor\t: 1
model name\t: Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz
physical id\t: 0
siblings\t: 8
core id\t\t: 1
cpu cores\t: 4

processor\t: 4
model name\t: Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz
physical id\t: 0
siblings\t: 8
core id\t\t: 0
cpu cores\t: 4
";
        let logical = NonZeroUsize::new(8).ok_or(DomainError::EmptyField("test"))?;
        let (model, physical) = parse_linux_cpuinfo(sample, logical);
        assert_eq!(model, "Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz");
        assert_eq!(physical.get(), 2);
        Ok(())
    }

    #[test]
    fn parses_linux_meminfo() -> Result<(), DomainError> {
        let sample = "\
MemTotal:       32791816 kB
MemFree:          840080 kB
";
        let expected = NonZeroU64::new(32_791_816 * 1024).ok_or(DomainError::EmptyField("test"))?;
        assert_eq!(parse_linux_meminfo_bytes(sample), Some(expected));
        assert_eq!(parse_linux_meminfo_bytes("MemFree: 100 kB"), None);
        Ok(())
    }

    #[test]
    fn classifies_nvidia_system_without_qsv_false_positive() -> Result<(), DomainError> {
        let adapter = GpuAdapterInfo::new(
            "NVIDIA GeForce RTX 2060",
            GpuVendor::Nvidia,
            0x1e89,
            "nvidia",
            "590.48.01",
        )?;

        let facts = LinuxProbeFacts {
            drm_vendors: vec![GpuVendor::Nvidia],
            has_render_node: true,
            has_nvidia_ctl: true,
            nvenc_lib: Some(PathBuf::from("/usr/lib/libnvidia-encode.so.1")),
            nvcuvid_lib: Some(PathBuf::from("/usr/lib/libnvcuvid.so.1")),
            vaapi_lib: Some(PathBuf::from("/usr/lib/libva.so.2")),
            vpl_or_mfx_lib: Some(PathBuf::from("/usr/lib/libvpl.so.2")),
            amf_lib: None,
            intel_vaapi_driver: None,
            amd_vaapi_driver: None,
            nvidia_vaapi_driver: Some(PathBuf::from("/usr/lib/dri/nvidia_drv_video.so")),
        };

        let backends = classify_linux_gpu_backends(&facts, &[adapter])?;
        assert!(backends.iter().any(|b| {
            b.backend() == GpuBackend::Nvenc
                && b.capability() == GpuCapability::VideoEncodeAndDecode
                && b.device_name() == "NVIDIA GeForce RTX 2060"
        }));
        assert!(!backends.iter().any(|b| b.backend() == GpuBackend::Vulkan));
        assert!(backends.iter().any(|b| {
            b.backend() == GpuBackend::Vaapi && b.capability() == GpuCapability::VideoDecodeOnly
        }));
        assert!(!backends.iter().any(|b| b.backend() == GpuBackend::Qsv));
        assert!(!backends.iter().any(|b| b.backend() == GpuBackend::Amf));
        Ok(())
    }

    #[test]
    fn classifies_intel_and_amd_backends() -> Result<(), DomainError> {
        let intel_facts = LinuxProbeFacts {
            drm_vendors: vec![GpuVendor::Intel],
            has_render_node: true,
            vaapi_lib: Some(PathBuf::from("/usr/lib/libva.so.2")),
            vpl_or_mfx_lib: Some(PathBuf::from("/usr/lib/libvpl.so.2")),
            intel_vaapi_driver: Some(PathBuf::from("/usr/lib/dri/iHD_drv_video.so")),
            ..LinuxProbeFacts::default()
        };
        let intel_backends = classify_linux_gpu_backends(&intel_facts, &[])?;
        assert!(intel_backends.iter().any(|b| {
            b.backend() == GpuBackend::Qsv && b.capability() == GpuCapability::VideoEncodeAndDecode
        }));
        assert!(intel_backends.iter().any(|b| {
            b.backend() == GpuBackend::Vaapi
                && b.capability() == GpuCapability::VideoEncodeAndDecode
        }));

        let amd_facts = LinuxProbeFacts {
            drm_vendors: vec![GpuVendor::Amd],
            has_render_node: true,
            vaapi_lib: Some(PathBuf::from("/usr/lib/libva.so.2")),
            amf_lib: Some(PathBuf::from("/usr/lib/libamfrt64.so.1")),
            amd_vaapi_driver: Some(PathBuf::from("/usr/lib/dri/radeonsi_drv_video.so")),
            ..LinuxProbeFacts::default()
        };
        let amd_backends = classify_linux_gpu_backends(&amd_facts, &[])?;
        assert!(amd_backends.iter().any(|b| {
            b.backend() == GpuBackend::Amf && b.capability() == GpuCapability::VideoEncodeAndDecode
        }));
        assert!(amd_backends.iter().any(|b| {
            b.backend() == GpuBackend::Vaapi
                && b.capability() == GpuCapability::VideoEncodeAndDecode
        }));
        Ok(())
    }

    #[test]
    fn clamps_physical_cores_to_logical_threads_and_handles_empty_cpuinfo()
    -> Result<(), DomainError> {
        let cgroup_limited = "\
processor\t: 0
physical id\t: 0
core id\t\t: 0

processor\t: 1
physical id\t: 0
core id\t\t: 1

processor\t: 2
physical id\t: 0
core id\t\t: 2

processor\t: 3
physical id\t: 0
core id\t\t: 3
";
        let two_threads = NonZeroUsize::new(2).ok_or(DomainError::EmptyField("test"))?;
        let (model, physical) = parse_linux_cpuinfo(cgroup_limited, two_threads);
        assert_eq!(model, format!("{} CPU", std::env::consts::ARCH));
        assert_eq!(physical.get(), 2);

        let four_threads = NonZeroUsize::new(4).ok_or(DomainError::EmptyField("test"))?;
        let (_, empty_physical) = parse_linux_cpuinfo("", four_threads);
        assert_eq!(empty_physical.get(), 4);
        Ok(())
    }

    #[test]
    fn classifies_hybrid_intel_and_nvidia_without_dropping_vaapi() -> Result<(), DomainError> {
        let facts = LinuxProbeFacts {
            drm_vendors: vec![GpuVendor::Intel, GpuVendor::Nvidia],
            has_render_node: true,
            has_nvidia_ctl: true,
            nvenc_lib: Some(PathBuf::from("/usr/lib/libnvidia-encode.so.1")),
            nvcuvid_lib: Some(PathBuf::from("/usr/lib/libnvcuvid.so.1")),
            vaapi_lib: Some(PathBuf::from("/usr/lib/libva.so.2")),
            vpl_or_mfx_lib: Some(PathBuf::from("/usr/lib/libvpl.so.2")),
            amf_lib: None,
            intel_vaapi_driver: Some(PathBuf::from("/usr/lib/dri/iHD_drv_video.so")),
            amd_vaapi_driver: None,
            nvidia_vaapi_driver: Some(PathBuf::from("/usr/lib/dri/nvidia_drv_video.so")),
        };

        let backends = classify_linux_gpu_backends(&facts, &[])?;
        assert!(backends.iter().any(|b| {
            b.backend() == GpuBackend::Vaapi
                && b.capability() == GpuCapability::VideoEncodeAndDecode
                && b.device_name() == "Intel GPU"
        }));
        assert!(backends.iter().any(|b| {
            b.backend() == GpuBackend::Vaapi
                && b.capability() == GpuCapability::VideoDecodeOnly
                && b.device_name() == "NVIDIA GPU"
        }));
        assert!(backends.iter().any(|b| b.backend() == GpuBackend::Qsv));
        assert!(backends.iter().any(|b| b.backend() == GpuBackend::Nvenc));
        Ok(())
    }

    #[test]
    fn classifies_nvenc_encode_only_without_nvcuvid() -> Result<(), DomainError> {
        let facts = LinuxProbeFacts {
            drm_vendors: vec![GpuVendor::Nvidia],
            nvenc_lib: Some(PathBuf::from("/usr/lib/libnvidia-encode.so.1")),
            nvcuvid_lib: None,
            ..LinuxProbeFacts::default()
        };

        let backends = classify_linux_gpu_backends(&facts, &[])?;
        assert!(backends.iter().any(|b| {
            b.backend() == GpuBackend::Nvenc && b.capability() == GpuCapability::VideoEncodeOnly
        }));
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn resolves_nvidia_adapter_details_by_pci_slot() {
        use super::{NvidiaGpuInfo, nvidia_adapter_details, vendor_fallback_name};

        let info = [NvidiaGpuInfo {
            slot: "0000:01:00.0".to_owned(),
            model: "NVIDIA GeForce RTX 2060".to_owned(),
            firmware: "90.15.117.0.9".to_owned(),
        }];
        let (name, firmware) = nvidia_adapter_details(&info, Some("0000:01:00.0"), 0x1e89);
        assert_eq!(name, "NVIDIA GeForce RTX 2060");
        assert_eq!(firmware, "90.15.117.0.9");

        let (fallback, firmware) = nvidia_adapter_details(&info, Some("0000:02:00.0"), 0x1e89);
        assert_eq!(fallback, vendor_fallback_name(GpuVendor::Nvidia, 0x1e89));
        assert_eq!(firmware, "");
        assert!(fallback.contains("0x1e89"));
    }

    #[test]
    fn parses_snapdragon_cpuinfo_without_overwriting_model_name() -> Result<(), DomainError> {
        let sample = "\
processor\t: 0
model name\t: Snapdragon 8 Gen 2
CPU implementer\t: 0x51
CPU part\t: 0x04d

processor\t: 7
CPU implementer\t: 0x51
CPU part\t: 0x04d

Hardware\t: Qualcomm SM8550-AB Snapdragon 8 Gen 2
";
        let threads = NonZeroUsize::new(8).ok_or(DomainError::EmptyField("test"))?;
        let (model, physical) = parse_linux_cpuinfo(sample, threads);
        assert_eq!(model, "Snapdragon 8 Gen 2");
        assert_eq!(physical, threads);
        Ok(())
    }

    #[test]
    fn parses_google_tensor_cpuinfo_preferring_hardware() -> Result<(), DomainError> {
        let sample = "\
processor\t: 0
model name\t: Google Tensor G3
Hardware\t: Google Tensor G3
CPU implementer\t: 0x41
CPU part\t: 0xd0e
";
        let threads = NonZeroUsize::new(8).ok_or(DomainError::EmptyField("test"))?;
        let (model, physical) = parse_linux_cpuinfo(sample, threads);
        assert_eq!(model, "Google Tensor G3");
        assert_eq!(physical, threads);
        Ok(())
    }

    #[test]
    fn parses_raspberry_pi_cpuinfo_preferring_hardware_over_processor() -> Result<(), DomainError> {
        let sample = "\
processor\t: 0
Hardware\t: BCM2835
Processor\t: ARMv7 Processor rev 4 (v7l)
CPU implementer\t: 0x41
CPU part\t: 0xd03
";
        let threads = NonZeroUsize::new(4).ok_or(DomainError::EmptyField("test"))?;
        let (model, physical) = parse_linux_cpuinfo(sample, threads);
        assert_eq!(model, "BCM2835");
        assert_eq!(physical, threads);
        Ok(())
    }

    #[test]
    fn synthesizes_arm_cpu_name_from_implementer_and_part() -> Result<(), DomainError> {
        let threads = NonZeroUsize::new(4).ok_or(DomainError::EmptyField("test"))?;
        let known = "\
processor\t: 0
CPU implementer\t: 0x41
CPU part\t: 0xd0b
";
        assert_eq!(parse_linux_cpuinfo(known, threads).0, "ARM Cortex-A76");

        let a78 = "\
processor\t: 0
CPU implementer\t: 0x41
CPU part\t: 0xd41
";
        assert_eq!(parse_linux_cpuinfo(a78, threads).0, "ARM Cortex-A78");

        let unknown = "\
processor\t: 0
CPU implementer\t: 0x66
CPU part\t: 0x123
";
        assert_eq!(
            parse_linux_cpuinfo(unknown, threads).0,
            "ARM CPU (0x66:0x123)"
        );
        Ok(())
    }

    #[test]
    fn classifies_big_little_capacity_clusters() -> Result<(), DomainError> {
        let eight = NonZeroUsize::new(8).ok_or(DomainError::EmptyField("test"))?;
        assert_eq!(classify_performance_cores(&[], eight), None);
        assert_eq!(classify_performance_cores(&[1024], eight), None);
        assert_eq!(classify_performance_cores(&[1024; 8], eight), None);

        let two_clusters = [1024, 1024, 1024, 1024, 2048, 2048, 2048, 2048];
        assert_eq!(
            classify_performance_cores(&two_clusters, eight),
            NonZeroUsize::new(4)
        );

        // 4 little + 3 big + 1 prime: the four above-minimum cores are the big ones.
        let three_clusters = [200, 200, 200, 200, 300, 300, 300, 400];
        assert_eq!(
            classify_performance_cores(&three_clusters, eight),
            NonZeroUsize::new(4)
        );

        let two = NonZeroUsize::new(2).ok_or(DomainError::EmptyField("test"))?;
        let clamped = [1, 1, 2, 2, 2, 2, 2, 2];
        assert_eq!(classify_performance_cores(&clamped, two), Some(two));
        Ok(())
    }

    #[test]
    fn falls_back_to_max_freq_when_capacity_is_missing_or_uniform() {
        assert_eq!(resolve_cpu_core_values(&[], &[100, 200]), vec![100, 200]);
        assert_eq!(
            resolve_cpu_core_values(&[10, 20], &[100, 200]),
            vec![10, 20]
        );
        assert_eq!(
            resolve_cpu_core_values(&[10, 10], &[100, 200]),
            vec![100, 200]
        );
        assert_eq!(resolve_cpu_core_values(&[], &[]), Vec::<u64>::new());
    }

    #[test]
    fn rejects_partial_cpu_topology_as_unknown() -> Result<(), DomainError> {
        let eight = NonZeroUsize::new(8).ok_or(DomainError::EmptyField("test"))?;
        let partial = [1024, 1024, 1024, 1024, 2048, 2048];
        assert_eq!(classify_performance_cores(&partial, eight), None);
        Ok(())
    }

    #[test]
    fn treats_permission_denied_as_optional_sysfs_error() {
        let missing = io::Error::new(io::ErrorKind::NotFound, "missing");
        let selinux = io::Error::new(io::ErrorKind::PermissionDenied, "selinux");
        let broken = io::Error::other("broken");
        assert!(is_optional_sysfs_error(&missing));
        assert!(is_optional_sysfs_error(&selinux));
        assert!(!is_optional_sysfs_error(&broken));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn identifies_gpu_vendor_from_driver_without_pci_vendor() {
        assert_eq!(identify_gpu_vendor(None, "panfrost"), Some(GpuVendor::Arm));
        assert_eq!(identify_gpu_vendor(None, "i915"), None);
        assert_eq!(
            identify_gpu_vendor(Some(0x10de), ""),
            Some(GpuVendor::Nvidia)
        );
        assert_eq!(
            identify_gpu_vendor(Some(0xffff), "msm"),
            Some(GpuVendor::Qualcomm)
        );
        assert_eq!(
            identify_gpu_vendor(Some(0xffff), ""),
            Some(GpuVendor::Other(0xffff))
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn names_new_arm_gpu_vendors() {
        use super::vendor_fallback_name;
        assert_eq!(
            vendor_fallback_name(GpuVendor::Qualcomm, 0x5143),
            "Qualcomm GPU (PCI 0x5143)"
        );
        assert_eq!(
            vendor_fallback_name(GpuVendor::Arm, 0x1234),
            "Arm GPU (PCI 0x1234)"
        );
        assert_eq!(
            vendor_fallback_name(GpuVendor::Broadcom, 0x1235),
            "Broadcom GPU (PCI 0x1235)"
        );
        assert_eq!(
            vendor_fallback_name(GpuVendor::ImgTec, 0x1236),
            "Imagination GPU (PCI 0x1236)"
        );
    }

    #[test]
    fn parses_android_build_prop_facts() {
        use super::{parse_android_api_level, parse_android_device_name};
        let prop = "\
ro.build.version.sdk=34
ro.product.model=Pixel 8
ro.product.device=shusky
";
        assert_eq!(parse_android_api_level(prop), Some(34));
        assert_eq!(parse_android_device_name(prop).as_deref(), Some("Pixel 8"));
        assert_eq!(parse_android_api_level("ro.build.version.sdk=old"), None);
        assert_eq!(
            parse_android_device_name("ro.product.device=generic"),
            Some("generic".to_owned())
        );
    }

    #[test]
    fn classifies_android_mediacodec_with_surface_evidence() -> Result<(), DomainError> {
        use super::{AndroidProbeFacts, classify_android_gpu_backends};
        let facts = AndroidProbeFacts {
            mediandk_lib: Some(PathBuf::from("/system/lib64/libmediandk.so")),
            api_level: Some(34),
            device_name: "Pixel 8".to_owned(),
            media_codecs_xml: Some(PathBuf::from("/vendor/etc/media_codecs.xml")),
            encode_codecs: vec!["h264", "hevc", "av1"],
        };
        let backends = classify_android_gpu_backends(&facts)?;
        assert_eq!(backends.len(), 1);
        assert_eq!(backends[0].backend(), GpuBackend::MediaCodec);
        assert_eq!(
            backends[0].capability(),
            GpuCapability::VideoEncodeAndDecode
        );
        assert_eq!(backends[0].device_name(), "Pixel 8");
        assert!(backends[0].evidence().contains("Surface zero-copy"));
        assert!(backends[0].evidence().contains("media_codecs.xml"));
        assert!(
            backends[0]
                .evidence()
                .contains("hardware encoders listed: h264, hevc, av1")
        );
        Ok(())
    }

    #[test]
    fn android_hevc_encoder_is_only_claimed_when_registered() -> Result<(), DomainError> {
        use super::{
            AndroidProbeFacts, classify_android_gpu_backends, hardware_encode_codecs_from_xml,
            included_codec_files,
        };
        let xml = r#"<MediaCodecs><Decoders><MediaCodec name="c2.qti.hevc.decoder" type="video/hevc"/></Decoders><Encoders><MediaCodec name="c2.qti.hevc.encoder" type="video/hevc"/></Encoders></MediaCodecs>"#;
        assert!(hardware_encode_codecs_from_xml(xml).contains(&"hevc"));
        let decoder_only = r#"<MediaCodecs><Encoders><MediaCodec name="c2.android.avc.encoder" type="video/avc"/></Encoders></MediaCodecs>"#;
        assert!(!hardware_encode_codecs_from_xml(decoder_only).contains(&"hevc"));
        assert!(!hardware_encode_codecs_from_xml("").contains(&"hevc"));
        // A commented-out entry is not a registered encoder.
        assert!(
            !hardware_encode_codecs_from_xml(
                "<Encoders><!-- <MediaCodec name=\"c2.fake.hevc\" type=\"video/hevc\"/> --></Encoders>"
            )
            .contains(&"hevc")
        );
        assert_eq!(
            included_codec_files(
                "<MediaCodecs><Include name=\"media_codecs_c2.xml\"/><!-- <Include name=\"old.xml\"/> --></MediaCodecs>"
            ),
            ["media_codecs_c2.xml".to_owned()]
        );

        let facts = AndroidProbeFacts {
            mediandk_lib: Some(PathBuf::from("/system/lib64/libmediandk.so")),
            api_level: Some(34),
            encode_codecs: Vec::new(),
            ..AndroidProbeFacts::default()
        };
        let backends = classify_android_gpu_backends(&facts)?;
        assert_eq!(backends[0].capability(), GpuCapability::VideoDecodeOnly);
        assert!(
            backends[0]
                .evidence()
                .contains("HEVC encoder not confirmed")
        );
        Ok(())
    }

    #[test]
    fn android_hardware_encode_codecs_skip_software_components() -> Result<(), DomainError> {
        use super::{
            AndroidProbeFacts, classify_android_gpu_backends, hardware_encode_codecs_from_xml,
        };

        let xml = concat!(
            "<MediaCodecs><Encoders>",
            "<MediaCodec name=\"OMX.google.h264.encoder\" type=\"video/avc\"/>",
            "<MediaCodec name=\"c2.qti.avc.encoder\" type=\"video/avc\"/>",
            "<MediaCodec name=\"c2.android.hevc.encoder\" type=\"video/hevc\"/>",
            "<MediaCodec name=\"OMX.qcom.hevc.encoder\" type=\"video/hevc\"/>",
            "<MediaCodec name=\"c2.vendor.av1.encoder\" type=\"video/av01\"/>",
            "<MediaCodec name=\"Android.sw.av1.encoder\" type=\"video/av01\"/>",
            "</Encoders>",
            "<Decoders><MediaCodec name=\"c2.qti.avc.decoder\" type=\"video/avc\"/></Decoders>",
            "</MediaCodecs>"
        );
        assert_eq!(
            hardware_encode_codecs_from_xml(xml),
            vec!["h264", "hevc", "av1"]
        );
        // Software-only registries confirm nothing.
        let software_only =
            "<Encoders><MediaCodec name=\"c2.android.avc.encoder\" type=\"video/avc\"/></Encoders>";
        assert_eq!(
            hardware_encode_codecs_from_xml(software_only),
            [] as [&'static str; 0]
        );
        assert_eq!(hardware_encode_codecs_from_xml(""), [] as [&'static str; 0]);

        // Below API 28 a listed encoder is never claimed as hardware-verified.
        let too_old = AndroidProbeFacts {
            mediandk_lib: Some(PathBuf::from("/system/lib64/libmediandk.so")),
            api_level: Some(27),
            encode_codecs: vec!["h264"],
            ..AndroidProbeFacts::default()
        };
        let backends = classify_android_gpu_backends(&too_old)?;
        assert_eq!(backends[0].capability(), GpuCapability::VideoDecodeOnly);
        Ok(())
    }

    #[test]
    fn classifies_android_mediacodec_buffer_only_and_unknown_api() -> Result<(), DomainError> {
        use super::{AndroidProbeFacts, classify_android_gpu_backends};
        let buffer_only = AndroidProbeFacts {
            mediandk_lib: Some(PathBuf::from("/system/lib/libmediandk.so")),
            api_level: Some(21),
            ..AndroidProbeFacts::default()
        };
        let backends = classify_android_gpu_backends(&buffer_only)?;
        assert_eq!(backends.len(), 1);
        assert!(backends[0].evidence().contains("buffer-only"));
        assert_eq!(backends[0].device_name(), "Android device");

        let unknown = AndroidProbeFacts {
            mediandk_lib: Some(PathBuf::from("/system/lib64/libmediandk.so")),
            api_level: None,
            device_name: "Unknown device".to_owned(),
            // An unknown API can never verify a hardware encoder (getName is
            // API 28+), so a listed codec must not claim encode support.
            encode_codecs: vec!["h264", "hevc"],
            ..AndroidProbeFacts::default()
        };
        let backends = classify_android_gpu_backends(&unknown)?;
        assert_eq!(backends.len(), 1);
        assert!(backends[0].evidence().contains("API level unknown"));
        assert_eq!(backends[0].capability(), GpuCapability::VideoDecodeOnly);
        Ok(())
    }

    #[test]
    fn rejects_android_mediacodec_without_library_or_with_old_api() -> Result<(), DomainError> {
        use super::{AndroidProbeFacts, classify_android_gpu_backends};
        assert_eq!(
            classify_android_gpu_backends(&AndroidProbeFacts::default())?,
            Vec::new()
        );
        let too_old = AndroidProbeFacts {
            mediandk_lib: Some(PathBuf::from("/system/lib64/libmediandk.so")),
            api_level: Some(20),
            ..AndroidProbeFacts::default()
        };
        assert_eq!(classify_android_gpu_backends(&too_old)?, Vec::new());
        Ok(())
    }
}
