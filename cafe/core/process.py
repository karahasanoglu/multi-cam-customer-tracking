"""Windows'un penceresiz süreçleri yavaş çekirdeklere koymasını kapatır."""
import ctypes
import sys


def full_speed():
    """Windows penceresiz süreçleri arka plan işi sayıp yavaş çekirdeklere koyabiliyor (canlı işleme 4,8 yerine 3,1
    kare/sn). Dönüş: uygulandı mı."""
    if sys.platform != "win32":
        return False

    class Throttling(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    setting = Throttling(1, 1, 0)
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(setting), ctypes.sizeof(setting)))
