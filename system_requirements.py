"""
system_requirements.py
----------------------
Detecta las capacidades del equipo (SO, CPU, RAM, GPU, disco) y recomienda
qué modelo de Whisper usar para que la aplicación no se congele ni queje
por falta de recursos.

Todo se calcula localmente. No se envía información a ningún servidor.
"""

import os
import sys
import shutil
import platform


class SystemInfo:
    """Información del equipo donde corre la aplicación."""

    def __init__(self):
        self.so = platform.system()
        self.so_version = platform.version()
        self.arquitectura = platform.machine()
        self.procesador = platform.processor() or "desconocido"
        self.nucleos_cpu = os.cpu_count() or 1
        self.memoria_total_gb = self._memoria_total_gb()
        self.espacio_libre_gb = self._espacio_libre_gb()
        self.tiene_gpu_nvidia = self._detectar_gpu_nvidia()
        self.tiene_cuda = self._detectar_cuda()

    def _memoria_total_gb(self):
        """Intenta leer la RAM total en GB."""
        try:
            if self.so == "Windows":
                import ctypes
                kernel32 = ctypes.windll.kernel32
                c_kernel32 = ctypes.c_ulonglong
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", c_kernel32),
                        ("ullAvailPhys", c_kernel32),
                        ("ullTotalPageFile", c_kernel32),
                        ("ullAvailPageFile", c_kernel32),
                        ("ullTotalVirtual", c_kernel32),
                        ("ullAvailVirtual", c_kernel32),
                        ("ullAvailExtendedVirtual", c_kernel32),
                    ]
                mem = MEMORYSTATUSEX()
                mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
                return round(mem.ullTotalPhys / (1024 ** 3), 1)
            else:
                # Linux / macOS: leer /proc/meminfo
                with open("/proc/meminfo", "r", encoding="utf-8") as f:
                    for linea in f:
                        if linea.startswith("MemTotal"):
                            kb = int(linea.split()[1])
                            return round(kb / (1024 ** 2), 1)
        except Exception:  # noqa: BLE001
            pass
        return 0.0

    def _espacio_libre_gb(self):
        """Espacio libre en GB en la carpeta actual."""
        try:
            uso = shutil.disk_usage(os.getcwd())
            return round(uso.free / (1024 ** 3), 1)
        except Exception:  # noqa: BLE001
            return 0.0

    def _detectar_gpu_nvidia(self):
        """Intenta detectar si hay una GPU NVIDIA (nvidia-smi)."""
        try:
            import subprocess
            resultado = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True, text=True, timeout=5
            )
            return resultado.returncode == 0 and "GPU" in resultado.stdout
        except Exception:  # noqa: BLE001
            return False

    def _detectar_cuda(self):
        """Intenta detectar si PyTorch tiene CUDA disponible."""
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            return False

    def resumen(self):
        """Devuelve un resumen legible del equipo."""
        lineas = [
            f"Sistema operativo: {self.so} {self.so_version}",
            f"Arquitectura: {self.arquitectura}",
            f"Procesador: {self.procesador}",
            f"Núcleos CPU: {self.nucleos_cpu}",
            f"RAM: {self.memoria_total_gb} GB",
            f"Espacio libre en disco: {self.espacio_libre_gb} GB",
            f"GPU NVIDIA detectada: {'Sí' if self.tiene_gpu_nvidia else 'No'}",
            f"CUDA disponible: {'Sí' if self.tiene_cuda else 'No'}",
        ]
        return "\n".join(lineas)


def modelo_whisper_recomendado(info: SystemInfo):
    """Recomienda el modelo de Whisper más adecuado según el hardware.

    Devuelve tupla: (modelo_recomendado, razon, modelos_desaconsejados).
    """
    ram = info.memoria_total_gb
    tiene_gpu = info.tiene_cuda or info.tiene_gpu_nvidia

    if ram >= 16 and tiene_gpu:
        return "large", "Equipo potente con GPU y 16 GB+ de RAM.", []
    if ram >= 8 and tiene_gpu:
        return "medium", "Equipo con GPU y 8 GB+ de RAM.", ["large"]
    if ram >= 4 and tiene_gpu:
        return "small", "Equipo con GPU y 4 GB+ de RAM.", ["medium", "large"]
    if ram >= 8:
        return "small", "Equipo sin GPU pero con 8 GB+ de RAM.", ["medium", "large"]
    if ram >= 4:
        return "base", "Equipo con 4 GB+ de RAM sin GPU.", ["small", "medium", "large"]
    return "tiny", "Equipo con poca RAM (<4 GB) y sin GPU. Use solo el modelo tiny.", [
        "base", "small", "medium", "large"
    ]


def puede_ejecutar_whisperx(info: SystemInfo):
    """WhisperX necesita casi obligatoriamente GPU y buena RAM."""
    return info.tiene_cuda and info.memoria_total_gb >= 8


def espacio_suficiente_para_modelo(modelo: str, info: SystemInfo):
    """Verifica si hay espacio libre en disco para descargar el modelo."""
    tamanos_estimados_gb = {
        "tiny": 0.1,
        "base": 0.5,
        "small": 0.5,
        "medium": 1.5,
        "large": 3.0,
    }
    necesario = tamanos_estimados_gb.get(modelo, 1.0)
    return info.espacio_libre_gb >= necesario, necesario
