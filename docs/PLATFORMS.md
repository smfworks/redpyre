# Platforms

RedPyre is developed against **AMD Strix Halo** (`gfx1151`) on Linux with Mesa
RADV. This document records how the same tree is built and probed on Linux,
macOS, and Windows. Kernel tuning constants (`KPAD`, tile sizes, Wave32 decode
pipelines) are unchanged in the portability work; they stay frozen until Strix
Halo hardware is available again.

Status labels used below:

- **Hardware-verified**: run on the named GPU with greedy/verify checks.
- **CI-built**: compiles, clippy, and `cargo test --workspace` on that OS in
  GitHub Actions. Vulkan device tests run only when a loader and ICD are present.
- **Awaiting hardware benchmarks**: no tok/s or roofline numbers are claimed.

## Linux (RADV / Strix Halo)

**Status:** hardware-verified on Strix Halo for the Phase 1 engine; CI uses
lavapipe when no discrete GPU is present.

### Build

```bash
cargo build --release
cargo test --workspace
```

Optional shader rebuild: `glslc` or `glslangValidator`. Checked-in SPIR-V is
used when those tools are absent.

### Vulkan loader / driver

- Loader: `libvulkan.so.1` (package `libvulkan1` on Debian/Ubuntu).
- ICD: Mesa RADV for AMD (`mesa-vulkan-drivers`), or the vendor ICD.
- Tools: `vulkaninfo`, `spirv-val` (`spirv-tools`).

`redpyre probe` reads `/proc/meminfo`, optional `ttm.pages_limit` from
`/proc/cmdline`, and AMD `mem_info_vram_total` / `mem_info_GTT_total` under
`/sys/class/drm/card*/device/` when those files exist.

### Memory (UMA / GTT)

Strix Halo is a unified-memory APU. Keep the BIOS UMA carve-out small and size
GTT so the GPU can allocate from system RAM. The bench roofline uses the
measured **210 GB/s** ceiling on that machine.

### Runtime notes

- Default subgroup size on RADV `gfx1151` is 64. Decode Q8 / `matvec_id` and
  cooperative-matrix pipelines request subgroup size 32 through
  `VK_EXT_subgroup_size_control`.
- Prefill uses `VK_KHR_cooperative_matrix` 16×16×16 FP16→FP32 when the device
  reports that shape. `REDPYRE_NO_COOPMAT=1` forces the tiled fallback.

## macOS (Apple Silicon / MoltenVK)

**Status:** CI-built / awaiting hardware benchmarks.

Apple GPUs do not expose a native Vulkan ICD. MoltenVK translates Vulkan to
Metal.

### Build

```bash
cargo build --release
cargo test --workspace
```

Install the LunarG Vulkan SDK or a MoltenVK build so the process can load
`libvulkan.1.dylib` or `libvulkan.dylib`.

### Vulkan loader / driver

RedPyre tries, in order: `libvulkan.1.dylib`, `libvulkan.dylib`,
`libMoltenVK.dylib`.

MoltenVK devices are enumerated only when the instance enables
`VK_KHR_portability_enumeration` and sets
`VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`. If the device advertises
`VK_KHR_portability_subset`, that extension is enabled at device creation.

If the loader is missing, `redpyre probe` prints an error that names those
libraries and still exits successfully after reporting the CPU backend.

### Memory

Apple Silicon uses unified memory. Linux DRM sysfs VRAM/GTT files are not
read. Host RAM is queried with `sysctl hw.memsize`.

### Known differences vs RADV Strix Halo

- Cooperative matrix is typically absent; the tiled non-coopmat kernels run.
- Subgroup size is commonly 32, so Wave32 size-control requests are unnecessary.
- Portability subset may hide features that desktop RADV exposes.
- No Strix Halo 210 GB/s roofline applies.

## Windows (AMD Adrenalin / NVIDIA / `vulkan-1.dll`)

**Status:** CI-built / awaiting hardware benchmarks.

### Build

```bat
cargo build --release
cargo test --workspace
```

Use a recent MSVC toolchain (`x86_64-pc-windows-msvc`). `glslc` /
`glslangValidator` are optional; vendored SPIR-V is sufficient.

### Vulkan loader / driver

The loader is `vulkan-1.dll`, installed by AMD Adrenalin, NVIDIA, or Intel Arc
drivers, or by the LunarG Vulkan SDK. If it is missing, `redpyre probe` reports
that `vulkan-1.dll` could not be loaded and names the driver packages to
install.

### Memory

Linux DRM sysfs is not used. Host RAM comes from `GlobalMemoryStatusEx`.
Adapter heaps are listed from the Vulkan memory properties of each device.

### Known differences vs RADV Strix Halo

- AMD Windows drivers may report Wave32 or Wave64 depending on the GPU.
  Devices whose default subgroup is wider than 32 require
  `VK_EXT_subgroup_size_control` to request 32; otherwise the Vulkan backend
  returns an explicit capability error instead of running a partial wave.
- NVIDIA devices typically report subgroup size 32.
- Cooperative matrix is enabled only after the same 16×16×16 FP16→FP32 probe
  used on Linux. `REDPYRE_NO_COOPMAT=1` forces the tiled fallback.
- No Windows hardware tok/s numbers are published yet.

## Cache directory

When a cache path is needed, RedPyre uses:

| OS | Directory |
| --- | --- |
| Linux | `$XDG_CACHE_HOME/redpyre`, else `$HOME/.cache/redpyre` |
| macOS | `$HOME/Library/Caches/redpyre` |
| Windows | `%LOCALAPPDATA%\redpyre` |

`REDPYRE_CACHE_DIR` overrides the platform default. `redpyre probe` prints the
resolved path.

## Headless CI

GitHub Actions builds `ubuntu-latest`, `macos-latest`, and `windows-latest`.
Ubuntu additionally installs Mesa lavapipe, runs `spirv-val` on every checked-in
`.spv` blob, and executes the tiny-fixture Vulkan verify. macOS and Windows CI
do not require a Vulkan ICD; CPU tests and `redpyre probe` still run.
