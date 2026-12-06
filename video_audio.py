"""
video_audio.py
--------------
Extrae audio de archivos de video para poder transcribirlos con Whisper.

Requiere ffmpeg instalado en el sistema y disponible en el PATH.
"""

import os
import shutil
import subprocess


def ffmpeg_disponible():
    """Verifica si ffmpeg está instalado y disponible en el PATH."""
    return shutil.which("ffmpeg") is not None


def extraer_audio(ruta_video, ruta_audio_salida=None):
    """
    Extrae el audio de un archivo de video y lo guarda como WAV.

    Parametros:
        ruta_video: ruta al archivo de video (.mp4, .avi, .mov, .mkv, etc.)
        ruta_audio_salida: ruta donde guardar el audio extraído (.wav).
                           Si es None, se genera junto al video con sufijo _audio.

    Retorna:
        ruta del archivo WAV generado, o None si falla.
    """
    if not ffmpeg_disponible():
        raise RuntimeError(
            "ffmpeg no está instalado. Instálalo desde https://ffmpeg.org/download.html "
            "y asegúrate de que esté en el PATH del sistema."
        )

    if not os.path.exists(ruta_video):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_video}")

    if ruta_audio_salida is None:
        base = os.path.splitext(ruta_video)[0]
        ruta_audio_salida = base + "_audio.wav"

    try:
        resultado = subprocess.run(
            [
                "ffmpeg",
                "-y",  # sobrescribir si existe
                "-i", ruta_video,
                "-vn",  # sin video
                "-acodec", "pcm_s16le",  # WAV 16-bit
                "-ar", "44100",  # sample rate
                "-ac", "2",  # estéreo
                ruta_audio_salida,
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if resultado.returncode != 0:
            raise RuntimeError(f"ffmpeg falló: {resultado.stderr}")
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffmpeg tardó demasiado (más de 5 minutos).")

    return ruta_audio_salida


def formatos_video_soportados():
    """Devuelve una lista de extensiones de video comunes."""
    return [".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".m4v"]
