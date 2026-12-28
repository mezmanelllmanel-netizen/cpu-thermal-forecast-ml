"""
Etape 1 - Collecte systeme + temperature CPU (Windows).
Enregistre 1 ligne par seconde dans data/log_*.csv

Source de temperature (par ordre de priorite) :
  1) LibreHardwareMonitor (Remote Web Server, port 8085)  <- recommande
  2) WMI MSAcpi_ThermalZoneTemperature (fallback, moins precis)

Usage :
  python collector.py                # jusqu'a Ctrl+C
  python collector.py --minutes 30
  python collector.py --test         # 10 s de verification
"""
import argparse, csv, json, os, re, subprocess, time, urllib.request
from datetime import datetime
import psutil
try:
    import hwinfo_reader
except Exception:
    hwinfo_reader = None

LHM_URL = "http://localhost:8085/data.json"
PRIORITY = ["CPU Package", "Core (Tctl/Tdie)", "Tctl/Tdie", "Core Max", "CPU Total", "Core Average"]
NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def _walk(node, out):
    val = node.get("Value", "")
    if isinstance(val, str) and "°C" in val:
        m = NUM.search(val)
        if m:
            out[node.get("Text", "")] = float(m.group().replace(",", "."))
    for child in node.get("Children", []):
        _walk(child, out)


def temp_lhm():
    try:
        with urllib.request.urlopen(LHM_URL, timeout=1.0) as r:
            data = json.load(r)
    except Exception:
        return None
    temps = {}
    _walk(data, temps)
    for key in PRIORITY:
        if key in temps:
            return temps[key]
    cores = [v for k, v in temps.items()
             if k.startswith(("Core", "CPU Core")) and "Distance" not in k]
    return max(cores) if cores else None


def temp_wmi():
    cmd = ("(Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature "
           "| Select-Object -First 1).CurrentTemperature")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                             capture_output=True, text=True, timeout=3,
                             creationflags=0x08000000).stdout.strip()
        return round(float(out) / 10.0 - 273.15, 1) if out else None
    except Exception:
        return None


def read_temp():
    """Priorite : HWiNFO (memoire partagee) > LibreHardwareMonitor. (WMI retire : valeur figee sur ce PC)"""
    if hwinfo_reader:
        t = hwinfo_reader.cpu_temp()
        if t is not None:
            return t, "HWINFO"
    t = temp_lhm()
    return (t, "LHM") if t is not None else (None, "NONE")


def top_processes(n=3, ncpu=1):
    rows = []
    for p in psutil.process_iter(["name", "cpu_percent"]):
        try:
            name = p.info["name"] or ""
            if name in ("System Idle Process", "Idle"):
                continue
            rows.append((p.info["cpu_percent"] / ncpu, name))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    rows.sort(reverse=True)
    return rows[:n]


FIELDS = ["timestamp", "cpu_pct", "cpu_max_core", "cpu_freq_mhz", "ram_pct",
          "disk_read_mb_s", "disk_write_mb_s", "n_procs", "n_threads_top",
          "top1_name", "top1_cpu", "top2_name", "top2_cpu", "top3_name", "top3_cpu",
          "on_battery", "temp_c", "temp_src"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()

    os.makedirs("data", exist_ok=True)
    out = a.out or f"data/log_{datetime.now():%Y%m%d_%H%M%S}.csv"
    duration = 10 if a.test else a.minutes * 60
    ncpu = psutil.cpu_count()

    psutil.cpu_percent(None); psutil.cpu_percent(None, percpu=True)
    top_processes(3, ncpu)
    prev_io = psutil.disk_io_counters(); prev_t = time.time()
    missing = 0
    hw_f = hw_w = hw_cols = None
    start = time.time(); nxt = start + a.interval

    print(f"Collecte -> {out}  (Ctrl+C pour arreter)")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        try:
            while True:
                time.sleep(max(0, nxt - time.time())); nxt += a.interval
                now = time.time()
                per = psutil.cpu_percent(None, percpu=True)
                io = psutil.disk_io_counters(); dt = max(now - prev_t, 1e-6)
                rd = (io.read_bytes - prev_io.read_bytes) / dt / 1e6
                wr = (io.write_bytes - prev_io.write_bytes) / dt / 1e6
                prev_io, prev_t = io, now
                tops = top_processes(3, ncpu) + [(0.0, "")] * 3
                temp, src = read_temp()
                missing = missing + 1 if temp is None else 0
                bat = psutil.sensors_battery()
                freq = psutil.cpu_freq()
                row = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "cpu_pct": round(sum(per) / len(per), 1),
                    "cpu_max_core": max(per),
                    "cpu_freq_mhz": round(freq.current) if freq else "",
                    "ram_pct": psutil.virtual_memory().percent,
                    "disk_read_mb_s": round(rd, 2), "disk_write_mb_s": round(wr, 2),
                    "n_procs": len(psutil.pids()), "n_threads_top": "",
                    "top1_name": tops[0][1], "top1_cpu": round(tops[0][0], 1),
                    "top2_name": tops[1][1], "top2_cpu": round(tops[1][0], 1),
                    "top3_name": tops[2][1], "top3_cpu": round(tops[2][0], 1),
                    "on_battery": int(bool(bat and not bat.power_plugged)),
                    "temp_c": "" if temp is None else round(temp, 1), "temp_src": src,
                }
                w.writerow(row); f.flush()
                # capteurs HWiNFO supplementaires : puissance CPU, horloges, ventilateur
                items = hwinfo_reader.read_all((3, 5, 6)) if hwinfo_reader else None
                if items:
                    vals = {it["key"]: it["value"] for it in items}
                    if hw_w is None:
                        hw_cols = [it["key"] for it in items]
                        hw_path = out.replace("log_", "hw_")
                        hw_f = open(hw_path, "w", newline="", encoding="utf-8")
                        hw_w = csv.writer(hw_f); hw_w.writerow(["timestamp"] + hw_cols)
                        with open(hw_path.replace(".csv", ".json"), "w", encoding="utf-8") as jf:
                            json.dump({it["key"]: {"type": it["type"], "label": it["label"],
                                                   "unit": it["unit"]} for it in items},
                                      jf, ensure_ascii=False, indent=1)
                    hw_w.writerow([row["timestamp"]] + [vals.get(k, "") for k in hw_cols])
                    hw_f.flush()
                print(f"CPU {row['cpu_pct']:5.1f}%  RAM {row['ram_pct']:4.1f}%  "
                      f"T={row['temp_c']}°C [{src}]  top: {row['top1_name']}")
                if missing == 5:
                    print("\n!! Aucune temperature lue. Lancez HWiNFO (Sensors-only) et activez "
                          "'Shared Memory Support' (roue crantee > parametres).\n")
                if duration and now - start >= duration:
                    break
        except KeyboardInterrupt:
            pass
    print("Termine :", out)


if __name__ == "__main__":
    main()
