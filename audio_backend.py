"""
audio_backend.py
----------------
Abstracción de captura de audio para que el programa funcione en varios
sistemas operativos sin reescribir la ventana ni la lógica de grabación.

Por ahora solo hay implementación para Windows (pyaudiowpatch, con soporte
de loopback/WASAPI para capturar el audio del sistema). La interfaz está
lista para agregar después implementaciones de macOS y Linux sin tocar el
resto del programa.
"""

import sys
import threading

# pyaudiowpatch provee el módulo pyaudio con soporte de loopback en Windows.
import pyaudiowpatch as pyaudio


class AudioCapture:
    """Interfaz común para capturar audio de un dispositivo de entrada."""

    def list_input_devices(self):
        """Devuelve lista de tuplas (index, nombre, canales, sample_rate)."""
        raise NotImplementedError

    def start(self, device_index, callback, rate, channels, chunk=1024):
        """Inicia la captura. callback recibe (in_data, frame_count, time_info, status)."""
        raise NotImplementedError

    def stop(self):
        """Detiene y cierra el stream abierto."""
        raise NotImplementedError

    def pause(self):
        raise NotImplementedError

    def resume(self):
        raise NotImplementedError

    def is_paused(self):
        raise NotImplementedError

    def terminate(self):
        """Libera recursos de PyAudio."""
        raise NotImplementedError


class WindowsAudioCapture(AudioCapture):
    """Captura para Windows usando pyaudiowpatch (PyAudio con loopback WASAPI)."""

    def __init__(self):
        self._audio = pyaudio.PyAudio()
        self._stream = None
        self._paused = False
        self._callback = None

    def list_input_devices(self):
        devices = []
        try:
            count = self._audio.get_device_count()
            for i in range(count):
                info = self._audio.get_device_info_by_index(i)
                if int(info.get("maxInputChannels", 0)) <= 0:
                    continue
                devices.append({
                    "index": i,
                    "name": info.get("name", f"dispositivo {i}"),
                    "channels": int(info.get("maxInputChannels", 1)),
                    "rate": int(info.get("defaultSampleRate", 44100)),
                    "is_loopback": "[Loopback]" in info.get("name", ""),
                })
        except Exception as exc:  # noqa: BLE001
            print(f"[audio_backend] No se pudo listar dispositivos: {exc}")
        return devices

    def start(self, device_index, callback, rate, channels, chunk=1024):
        self.stop()
        self._callback = callback
        try:
            self._stream = self._audio.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=chunk,
                stream_callback=self._portaudio_callback,
            )
            self._stream.start_stream()
            self._paused = False
        except Exception as exc:  # noqa: BLE001
            print(f"[audio_backend] No se pudo abrir dispositivo {device_index}: {exc}")
            self._stream = None

    def _portaudio_callback(self, in_data, frame_count, time_info, status):
        if self._callback is not None:
            return self._callback(in_data, frame_count, time_info, status)
        return (in_data, pyaudio.paContinue)

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        self._paused = False
        self._callback = None

    def pause(self):
        if self._stream is not None and not self._paused:
            try:
                self._stream.stop_stream()
            except Exception:  # noqa: BLE001
                pass
            self._paused = True

    def resume(self):
        if self._stream is not None and self._paused:
            try:
                self._stream.start_stream()
            except Exception:  # noqa: BLE001
                pass
            self._paused = False

    def is_paused(self):
        return self._paused

    def terminate(self):
        self.stop()
        try:
            self._audio.terminate()
        except Exception:  # noqa: BLE001
            pass


def create_capture():
    """Factory: devuelve la implementación de captura según el SO."""
    if sys.platform.startswith("win"):
        return WindowsAudioCapture()
    # macOS y Linux se agregan aquí más adelante sin tocar el resto del programa.
    raise NotImplementedError(
        f"Sistema operativo no soportado aún: {sys.platform}. "
        f"Por ahora solo Windows."
    )
