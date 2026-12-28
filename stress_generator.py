"""
Generateur de charges variees (pour obtenir un dataset riche et realiste).
Lancez-le PENDANT que collector.py tourne dans un autre terminal.

  python stress_generator.py --minutes 30
Alterne au hasard : repos / charge legere / moyenne / lourde + allocations RAM.
"""
import argparse, multiprocessing as mp, os, random, sys, time
try:
    import hwinfo_reader
except Exception:
    hwinfo_reader = None


def cpu_temp():
    return hwinfo_reader.cpu_temp() if hwinfo_reader else None


def worker(stop, duty):
    while not stop.is_set():
        t = time.perf_counter()
        while time.perf_counter() - t < 0.1 * duty:
            pass
        if duty < 1:
            time.sleep(0.1 * (1 - duty))


def run_phase(name, workers, duty, ram_mb, seconds, max_temp):
    print(f"[{time.strftime('%H:%M:%S')}] {name:7s} workers={workers} duty={duty} ram={ram_mb}MB {seconds}s")
    stop = mp.Event()
    procs = [mp.Process(target=worker, args=(stop, duty), daemon=True) for _ in range(workers)]
    for p in procs:
        p.start()
    blob = bytearray(ram_mb * 1024 * 1024) if ram_mb else None
    tripped = False
    end = time.time() + seconds
    while time.time() < end:
        t = cpu_temp()
        if t is None or t >= max_temp:
            print(f"   !! SECURITE : temperature {t} >= {max_temp} C -> arret de la charge")
            tripped = True
            break
        time.sleep(1)
    stop.set()
    for p in procs:
        p.join(timeout=2)
    del blob
    if tripped:   # refroidissement force (max 5 min) avant de continuer
        limit = time.time() + 300
        while time.time() < limit:
            t = cpu_temp()
            if t is not None and t <= max_temp - 15:
                break
            print(f"   refroidissement... {t} C")
            time.sleep(5)
    return tripped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--max-temp", type=float, default=80.0, help="arret de securite (C)")
    a = ap.parse_args()
    if cpu_temp() is None:
        print("Temperature illisible (HWiNFO + Shared Memory requis) : arret par securite.")
        sys.exit(1)
    n = os.cpu_count() or 4
    end = time.time() + a.minutes * 60
    phases = [("repos", 0, 0, 0), ("leger", max(1, n // 4), 0.4, 200),
              ("moyen", max(1, n // 2), 0.7, 600), ("lourd", n, 1.0, 1000),
              ("pic", n, 1.0, 0)]
    while time.time() < end:
        name, w, d, ram = random.choice(phases)
        sec = random.randint(15, 80) if name != "pic" else random.randint(8, 25)
        run_phase(name, w, d, ram, int(min(sec, max(1, end - time.time()))), a.max_temp)
    print("Fin du generateur.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
