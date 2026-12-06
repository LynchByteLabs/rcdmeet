"""
whisper_transcriber.py
----------------------
Transcripción opcional de grabaciones con Whisper (modelo local de OpenAI).

La transcripción se ejecuta en un hilo aparte para no bloquear la interfaz.
El usuario elige qué archivo transcribir y dónde guardar el .txt resultante.
No se envía nada a ningún servidor externo: el modelo corre localmente.
"""

import os
import threading
import whisper


class WhisperTranscriber:
    """Envoltura alrededor de openai-whisper para transcribir archivos de audio."""

    def __init__(self, model_name="base"):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self._transcribing = False

    def _load_model(self):
        with self._lock:
            if self._model is None:
                self._model = whisper.load_model(self.model_name)
        return self._model

    def is_transcribing(self):
        return self._transcribing

    def transcribe(self, audio_path, output_txt_path, on_progress=None, on_done=None, on_error=None):
        """Transcribe audio_path y guarda el resultado en output_txt_path.

        on_progress(mensaje) se llama con mensajes de estado.
        on_done(texto, segmentos) se llama al terminar con el texto completo
        y una lista de segmentos con claves 'start', 'end', 'text'.
        on_error(excepcion) se llama si algo falla.
        """
        if self._transcribing:
            if on_error:
                on_error(Exception("Ya hay una transcripción en curso."))
            return

        def _run():
            self._transcribing = True
            try:
                if on_progress:
                    on_progress("Cargando modelo Whisper…")
                model = self._load_model()

                if on_progress:
                    on_progress("Transcribiendo…")

                result = model.transcribe(audio_path)
                texto = result.get("text", "")
                segmentos = result.get("segments", [])

                with open(output_txt_path, "w", encoding="utf-8") as f:
                    f.write(texto)

                if on_done:
                    on_done(texto, segmentos)
            except Exception as exc:  # noqa: BLE001
                if on_error:
                    on_error(exc)
            finally:
                self._transcribing = False

        hilo = threading.Thread(target=_run, daemon=True)
        hilo.start()
        return hilo


def list_available_models():
    """Devuelve los modelos de Whisper disponibles para descarga local."""
    return ["tiny", "base", "small", "medium", "large"]
