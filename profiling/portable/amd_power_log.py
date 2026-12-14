"""Log AMD GPU socket power, energy counter and GFX/MEM clocks every 0.5 s through the amdsmi library
(the `amd-smi metric --csv` path reported power as N/A on the RunPod MI350X container).
    python amd_power_log.py <out.csv> [interval_s] [gpu_index]
Columns: unix_time, socket_power_w, energy_j (cumulative counter), gfx_mhz, mem_mhz.
Average power over a window = delta energy / delta time, which does not depend on the sampling rate.
"""
import sys, time
import amdsmi as A

out = sys.argv[1]; dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; gi = int(sys.argv[3]) if len(sys.argv) > 3 else 0
A.amdsmi_init()
h = A.amdsmi_get_processor_handles()[gi]


def val(x):
    if isinstance(x, dict):
        x = x.get("value", x)
    try:
        return float(x)
    except Exception:
        return ""


with open(out, "w", buffering=1) as fh:
    fh.write("unix_time,socket_power_w,energy_j,gfx_mhz,mem_mhz\n")
    while True:
        t = time.time()
        try:
            p = A.amdsmi_get_power_info(h)
            pw = val(p.get("socket_power", p.get("current_socket_power", "")))
        except Exception:
            pw = ""
        try:
            e = A.amdsmi_get_energy_count(h)
            ej = val(e.get("energy_accumulator", 0)) * val(e.get("counter_resolution", 1)) / 1e6 if "energy_accumulator" in e \
                else val(e.get("power", ""))
        except Exception:
            ej = ""
        try:
            g = val(A.amdsmi_get_clock_info(h, A.AmdSmiClkType.GFX).get("clk", ""))
        except Exception:
            g = ""
        try:
            m = val(A.amdsmi_get_clock_info(h, A.AmdSmiClkType.MEM).get("clk", ""))
        except Exception:
            m = ""
        fh.write(f"{t:.3f},{pw},{ej},{g},{m}\n")
        time.sleep(max(0.0, dt - (time.time() - t)))
