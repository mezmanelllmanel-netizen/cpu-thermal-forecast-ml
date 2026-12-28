"""
Lecture de la temperature CPU via la memoire partagee de HWiNFO (Windows).
Prerequis : HWiNFO64 lance (Sensors-only) + option "Shared Memory Support" activee.
Test :  python hwinfo_reader.py          -> affiche tous les capteurs de temperature
"""
import ctypes, struct, sys

SM_NAME = "Global\\HWiNFO_SENS_SM2"
FILE_MAP_READ = 4
SENSOR_TYPE_TEMP = 1
# Libelles (FR/EN) a privilegier, dans l'ordre
PREFERRED = ["cpu entier", "cpu package", "cœur max", "coeur max", "core max",
             "cpu (tctl/tdie)", "core average"]

_k32 = ctypes.windll.kernel32 if sys.platform == "win32" else None
if _k32:
    _k32.OpenFileMappingW.restype = ctypes.c_void_p
    _k32.MapViewOfFile.restype = ctypes.c_void_p
    _k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                   ctypes.c_uint32, ctypes.c_size_t]
    _k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    _k32.CloseHandle.argtypes = [ctypes.c_void_p]


def _txt(raw):
    raw = raw.split(b"\x00")[0]
    for enc in ("utf-8", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def read_temps():
    """Retourne la liste [(label, valeur_C)] ou None si HWiNFO / memoire partagee indisponible."""
    if not _k32:
        return None
    h = _k32.OpenFileMappingW(FILE_MAP_READ, False, SM_NAME)
    if not h:
        return None
    ptr = _k32.MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0)
    if not ptr:
        _k32.CloseHandle(h)
        return None
    try:
        sig, ver, rev, _poll, _so, _ss, _sn, ro, rs, rn = struct.unpack(
            "<IIIqIIIIII", ctypes.string_at(ptr, 44))
        if sig == 0xDEAD0000 or rn == 0:   # memoire "inactive"
            return None
        out = []
        for i in range(rn):
            b = ctypes.string_at(ptr + ro + i * rs, rs)
            rtype = struct.unpack_from("<I", b, 0)[0]
            if rtype != SENSOR_TYPE_TEMP:
                continue
            label = _txt(b[12:140])
            value = struct.unpack_from("<d", b, 284)[0]
            out.append((label, value))
        return out
    finally:
        _k32.UnmapViewOfFile(ptr)
        _k32.CloseHandle(h)


TYPE_NAMES = {1: "TEMP", 2: "VOLT", 3: "FAN", 4: "CURRENT", 5: "POWER", 6: "CLOCK", 7: "USAGE", 8: "OTHER"}


def read_all(types=(3, 5, 6)):
    """Lectures numeriques generiques. Retourne [{key,type,label,unit,value}] ou None.
    key = hw<indexCapteur>_<idLecture> (nom de colonne sur, sans caracteres speciaux)."""
    if not _k32:
        return None
    h = _k32.OpenFileMappingW(FILE_MAP_READ, False, SM_NAME)
    if not h:
        return None
    ptr = _k32.MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0)
    if not ptr:
        _k32.CloseHandle(h)
        return None
    try:
        _sig, _v, _r, _p, _so, _ss, _sn, ro, rs, rn = struct.unpack(
            "<IIIqIIIIII", ctypes.string_at(ptr, 44))
        out = []
        for i in range(rn):
            b = ctypes.string_at(ptr + ro + i * rs, rs)
            rtype, sidx, rid = struct.unpack_from("<III", b, 0)
            if rtype not in types:
                continue
            out.append({"key": f"hw{sidx}_{rid}", "type": TYPE_NAMES.get(rtype, str(rtype)),
                        "label": _txt(b[12:140]), "unit": _txt(b[268:284]),
                        "value": struct.unpack_from("<d", b, 284)[0]})
        return out
    finally:
        _k32.UnmapViewOfFile(ptr)
        _k32.CloseHandle(h)


def cpu_temp():
    temps = read_temps()
    if not temps:
        return None
    for want in PREFERRED:
        for label, v in temps:
            if label.lower() == want and 0 < v < 125:
                return v
    return None


def diagnose():
    """Explique pourquoi la memoire partagee n'est pas lisible."""
    print("Python :", sys.version.split()[0], "| 64 bits :", sys.maxsize > 2**32)
    for name in ("Global\\HWiNFO_SENS_SM2", "Local\\HWiNFO_SENS_SM2", "HWiNFO_SENS_SM2"):
        h = _k32.OpenFileMappingW(FILE_MAP_READ, False, name)
        err = ctypes.get_last_error() if not h else 0
        err = ctypes.GetLastError() if not h else 0
        print(f"  {name:28s} -> handle={h} erreur={err}")
        if h:
            ptr = _k32.MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0)
            if ptr:
                head = ctypes.string_at(ptr, 44)
                sig, ver, rev, _p, _so, _ss, sn, ro, rs, rn = struct.unpack("<IIIqIIIIII", head)
                print(f"     signature={hex(sig)} version={ver} capteurs={sn} lectures={rn}")
                _k32.UnmapViewOfFile(ptr)
            _k32.CloseHandle(h)
            return
    print("  (erreur 2 = introuvable, 5 = acces refuse)")


if __name__ == "__main__":
    t = read_temps()
    if t is None:
        print("Memoire partagee introuvable ou vide. Diagnostic :")
        diagnose()
    else:
        for label, v in t:
            print(f"{v:7.1f} °C   {label}")
        print("\nTemperature CPU retenue :", cpu_temp())
