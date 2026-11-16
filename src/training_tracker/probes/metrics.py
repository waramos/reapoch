"""Display metadata shared by telemetry reports and the dashboard API."""

METRICS = {
    "cpu/util": ("CPU utilisation", "%"),
    "ram/used_mb": ("System RAM used", "MB"),
    "ram/total_mb": ("System RAM total", "MB"),
    "ram/limit_mb": ("Container memory limit", "MB"),
    "ram/cgroup_used_mb": ("Container memory used", "MB"),
    "cpu/usable_count": ("CPUs this process may use", "CPUs"),
    "proc/rss_mb": ("Process RAM", "MB"),
    "proc/vram_mb": ("Process GPU memory", "MB"),
    "proc/gpu_util": ("Process GPU utilisation", "%"),
    "gpu/util": ("GPU utilisation", "%"),
    "gpu/vram_used_mb": ("GPU memory used", "MB"),
    "gpu/vram_total_mb": ("GPU memory total", "MB"),
    "gpu/vram_shared_mb": ("GPU shared memory", "MB"),
    "gpu/torch_allocated_mb": ("Torch allocated memory", "MB"),
    "gpu/mps_driver_allocated_mb": ("MPS driver allocated memory", "MB"),
    "gpu/torch_reserved_mb": ("Torch reserved memory", "MB"),
    "gpu/torch_peak_mb": ("Torch peak memory", "MB"),
    "gpu/temp_c": ("GPU temperature", "°C"),
    "gpu/temp_hotspot_c": ("GPU hotspot temperature", "°C"),
    "gpu/temp_mem_c": ("GPU memory temperature", "°C"),
    "gpu/temp_vrvddc_c": ("GPU VDDC regulator temperature", "°C"),
    "gpu/temp_vrmvdd_c": ("GPU MVDD regulator temperature", "°C"),
    "gpu/temp_vrsoc_c": ("GPU SoC regulator temperature", "°C"),
    "gpu/temp_vrmvdd0_c": ("GPU MVDD0 regulator temperature", "°C"),
    "gpu/temp_vrmvdd1_c": ("GPU MVDD1 regulator temperature", "°C"),
    "gpu/power_w": ("GPU power", "W"),
    "gpu/fan_rpm": ("GPU fan speed", "RPM"),
    "gpu/fan_pct": ("GPU fan speed", "%"),
    "gpu/clock_mhz": ("GPU graphics clock", "MHz"),
    "gpu/mem_clock_mhz": ("GPU memory clock", "MHz"),
    "gpu/soc_voltage_mv": ("GPU SoC voltage", "mV"),
    "gpu/gfx_voltage_mv": ("GPU graphics voltage", "mV"),
    "gpu/mem_voltage_mv": ("GPU memory voltage", "mV"),
}


def metric_metadata(keys) -> dict[str, dict[str, str]]:
    return {
        key: {"label": METRICS.get(key, (key, ""))[0], "unit": METRICS.get(key, (key, ""))[1]}
        for key in keys
    }


def metric_unit(key: str) -> str:
    return METRICS.get(key, (key, ""))[1]
