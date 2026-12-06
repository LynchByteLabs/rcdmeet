"""
grabadora_reuniones.py
----------------------
Programa de escritorio (Python + customtkinter) para grabar reuniones de Teams, Zoom, etc.
Graba SOLO voz:

  1. Audio del computadora (loopback/WASAPI) -> lo que suenan los demás.
  2. Audio del micrófono                     -> tu voz.

Puede guardar archivos por separado o un único archivo mezclado.

Requisitos (Windows):
  pip install pyaudiowpatch customtkinter
tkinter ya viene incluido con Python.

Uso:
  python grabadora_reuniones.py
"""

import os
import tkinter as tk

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import math
import struct
import threading
import time
import audioop

import customtkinter as ctk
from tkinter import filedialog, messagebox
from datetime import datetime

import pyaudiowpatch as pyaudio
import wave

from audio_backend import create_capture
from whisper_transcriber import WhisperTranscriber, list_available_models
from system_requirements import SystemInfo, modelo_whisper_recomendado, puede_ejecutar_whisperx, espacio_suficiente_para_modelo
from video_audio import ffmpeg_disponible, extraer_audio, formatos_video_soportados
from minuta_generator import (
    generar_minuta as _mg_generar_minuta,
    construir_prompt as _mg_construir_prompt,
    cargar_prompt as _mg_cargar_prompt,
    guardar_prompt as _mg_guardar_prompt,
    listar_versiones as _mg_listar_versiones,
    restaurar_prompt_por_defecto as _mg_restaurar_prompt_por_defecto,
    cargar_config_ollama as _mg_cargar_config_ollama,
    guardar_config_ollama as _mg_guardar_config_ollama,
    probar_conexion_ollama as _mg_probar_conexion_ollama,
)


FORMAT = pyaudio.paInt16
SAMPLE_WIDTH = 2
CHUNK = 1024


class AudioSource:
    """Graba una fuente de audio usando el backend de audio (AudioCapture)."""

    def __init__(self, device_index, label, output_path, rate, channels,
                 device_name):
        # Cada fuente tiene su propio backend de audio para grabar
        # simultáneamente (micrófono y sistema al mismo tiempo).
        self.capture = create_capture()
        self.device_index = device_index
        self.label = label
        self.output_path = output_path
        self.rate = int(rate)
        self.channels = int(channels)
        self.device_name = device_name

        self._start_time = None
        self._frames = []
        self._level = 0.0
        self._lock = threading.Lock()

    @property
    def level(self):
        with self._lock:
            return self._level

    def _callback(self, in_data, frame_count, time_info, status):
        with self._lock:
            self._frames.append(in_data)
            self._level = min(self._rms(in_data) / 4000.0, 1.0)
        return (in_data, pyaudio.paContinue)

    @staticmethod
    def _rms(data):
        count = len(data) // 2
        if count == 0:
            return 0.0
        samples = struct.unpack(f"{count}h", data)
        mean_square = sum(s * s for s in samples) / len(samples)
        return math.sqrt(mean_square)

    def start(self):
        self._frames = []
        self._level = 0.0
        self._start_time = time.time()
        try:
            self.capture.start(
                self.device_index,
                self._callback,
                self.rate,
                self.channels,
                CHUNK,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[{self.label}] No se pudo abrir el dispositivo: {exc}")

    def stop(self):
        self.capture.stop()
        return self._save()

    def pause(self):
        self.capture.pause()

    def resume(self):
        self.capture.resume()

    def is_paused(self):
        return self.capture.is_paused()

    @property
    def is_grabando(self):
        return self.capture._stream is not None

    def _save(self):
        if not self._frames:
            return None
        folder = os.path.dirname(self.output_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with wave.open(self.output_path, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(self.rate)
            wf.writeframes(b"".join(self._frames))
        return self.output_path

    def duration(self):
        if not self._start_time:
            return 0.0
        if self.capture._stream is not None:
            return time.time() - self._start_time
        return 0.0


class AudioPlayer:
    """Reproduce un archivo WAV usando la misma instancia de PyAudio.
    Solo puede haber una reproducción a la vez."""

    def __init__(self, audio):
        self.audio = audio
        self._stream = None
        self._wave_file = None
        self._data = b""
        self._pos = 0
        self._playing = False
        self._rate = 0
        self._channels = 0
        self._width = 0
        self._duration = 0.0
        self.loaded_file = False

    def load(self, path):
        self.stop()
        try:
            self._wave_file = wave.open(path, "rb")
        except Exception as exc:  # noqa: BLE001
            print(f"[player] No se pudo abrir {path}: {exc}")
            return False
        self._data = self._wave_file.readframes(self._wave_file.getnframes())
        self._rate = self._wave_file.getframerate()
        self._channels = self._wave_file.getnchannels()
        self._width = self._wave_file.getsampwidth()
        frames = self._wave_file.getnframes()
        self._duration = frames / self._rate if self._rate else 0.0
        self._pos = 0
        self.loaded_file = True
        return True

    def play(self):
        if not self._data or self._playing:
            return
        if self._stream is not None:
            self.stop()
        try:
            self._stream = self.audio.open(
                format=self.audio.get_format_from_width(self._width),
                channels=self._channels,
                rate=self._rate,
                output=True,
                frames_per_buffer=CHUNK,
                stream_callback=self._callback,
            )
            self._stream.start_stream()
            self._playing = True
        except Exception as exc:  # noqa: BLE001
            print(f"[player] No se pudo reproducir: {exc}")
            self._stream = None

    def _callback(self, in_data, frame_count, time_info, status):
        bytes_per_frame = self._channels * self._width
        end = self._pos + frame_count * bytes_per_frame
        chunk = self._data[self._pos:end]
        self._pos = end
        if len(chunk) < frame_count * bytes_per_frame:
            return (chunk, pyaudio.paComplete)
        return (chunk, pyaudio.paContinue)

    def stop(self):
        self._playing = False
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        if self._wave_file is not None:
            try:
                self._wave_file.close()
            except Exception:  # noqa: BLE001
                pass
            self._wave_file = None
        self._data = b""
        self._pos = 0
        self.loaded_file = False

    @property
    def playing(self):
        return self._playing and self._stream is not None

    @property
    def position(self):
        if self._rate and self._channels and self._width:
            return self._pos / (self._rate * self._channels * self._width)
        return 0.0

    @property
    def duration_sec(self):
        return self._duration

    def set_position(self, seconds: float) -> None:
        """Salta a un tiempo específico (segundos) dentro del audio cargado."""
        if self._rate and self._channels and self._width and self._data:
            bytes_per_frame = self._rate * self._channels * self._width
            pos = int(seconds * bytes_per_frame)
            self._pos = max(0, min(pos, len(self._data)))


class MeetingRecorderApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Grabadora de Reuniones - Voz")
        self.geometry("700x480")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # -------------------- audio --------------------
        self.audio = pyaudio.PyAudio()  # solo para salida (reproducción)
        self.player = AudioPlayer(self.audio)
        self.transcriber = WhisperTranscriber(model_name="base")
        self.system_info = SystemInfo()
        self.sources = {}
        self.recording = False
        self.paused = False
        self.transcript_text = ""

        self.folder_var = ctk.StringVar(value=os.path.join(BASE_DIR, "grabaciones"))
        self.prefix_var = ctk.StringVar(value="reunion")
        self.salida_var = ctk.BooleanVar(value=False)
        self.rec_file_var = ctk.StringVar(value="")
        self.video_file_var = ctk.StringVar(value="")
        recomendado, _, _ = modelo_whisper_recomendado(self.system_info)
        self.whisper_model_var = ctk.StringVar(value=recomendado)

        # -------------------- modo de uso --------------------
        # "lite": solo graba y transcribe (sin Ollama/minuta).
        # "completo": graba, transcribe y genera minuta con Ollama.
        self.modo_var = ctk.StringVar(value="completo")

        # -------------------- transcripción / minuta --------------------
        self.chk_transcribir_var = ctk.BooleanVar(value=True)
        self.chk_minuta_var = ctk.BooleanVar(value=False)
        self.prompt_minuta_actual = self._cargar_prompt_minuta()
        self.prompt_resumen_actual = self._cargar_prompt_resumen()
        self.tipo_salida_var = ctk.StringVar(value="minuta")  # "minuta" o "resumen"
        self._cancelar_transcripcion = False
        self.proceso_activo = None  # None | "grabacion" | "reproduccion" | "transcripcion"

        # Configuración de Ollama (servidor local o remoto)
        config_ollama = _mg_cargar_config_ollama()
        self.ollama_url_var = ctk.StringVar(value=config_ollama.get("url_ollama", "http://localhost:11434/api/generate"))
        self.ollama_modelo_var = ctk.StringVar(value=config_ollama.get("modelo", "qwen3.5:4b"))

        # Backend de audio (debe estar antes de _refresh_devices)
        self.capture = create_capture()

        # Registro de eventos oculto (se muestra solo desde Archivo > Ver registro)
        self.txt_log = ctk.CTkTextbox(self, font=ctk.CTkFont(family="Consolas", size=11))
        self.txt_log.grid_remove()

        # Área de texto de transcripción oculta (se guarda pero no se muestra en pantalla principal)
        self.txt_transcript = ctk.CTkTextbox(self, font=ctk.CTkFont(family="Consolas", size=11))
        self.txt_transcript.grid_remove()

        self._build_ui()
        self._refresh_devices()
        self._refresh_recordings()
        self._poll_ui()
        self._poll_player()
        self._poll_transcripcion()
        self._establecer_estado_proceso(None)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # -------------------- menú (después de que todos los atributos existan) --------------------
        self.menu_bar = tk.Menu(self)
        self.config(menu=self.menu_bar)

        archivo_menu = tk.Menu(self.menu_bar, tearoff=0)
        archivo_menu.add_command(label="Nueva grabación", command=self._nueva_grabacion)
        archivo_menu.add_command(label="Abrir grabación…", command=self._abrir_grabacion)
        archivo_menu.add_separator()
        archivo_menu.add_command(label="Ver registro de eventos…", command=self._ver_registro)
        archivo_menu.add_separator()
        archivo_menu.add_command(label="Salir", command=self._on_close)
        self.menu_bar.add_cascade(label="Grabación", menu=archivo_menu)

        herramientas_menu = tk.Menu(self.menu_bar, tearoff=0)
        herramientas_menu.add_command(label="IA para Minuta/Resumen…", command=self._abrir_config_ollama)
        herramientas_menu.add_command(label="Editor de prompt de minuta…", command=self._abrir_editor_prompt)
        herramientas_menu.add_separator()
        herramientas_menu.add_command(label="Restablecer registro y opciones", command=self._restablecer_registro)
        self.menu_bar.add_cascade(label="Herramientas", menu=herramientas_menu)

        ayuda_menu = tk.Menu(self.menu_bar, tearoff=0)
        ayuda_menu.add_command(label="Ayuda", command=self._ayuda)
        ayuda_menu.add_command(label="Acerca de…", command=self._acerca_de)
        self.menu_bar.add_cascade(label="Ayuda", menu=ayuda_menu)

    # -------------------- interfaz --------------------
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Pestañas
        self.tabs = ctk.CTkTabview(self)
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self.tabs.add("Grabar")
        self.tabs.add("Reproducir")
        self.tabs.add("Transcripci\u00f3n")

        # Helper: crear pestaña con scroll
        def _tab_scroll(nombre):
            frame = self.tabs.tab(nombre)
            scroll = ctk.CTkScrollableFrame(frame, fg_color="transparent")
            scroll.pack(fill="both", expand=True, padx=4, pady=4)
            return scroll

        # ===== PESTAÑA 1: GRABAR =====
        tab1 = _tab_scroll("Grabar")
        tab1.grid_columnconfigure(0, weight=1)

        # Header
        header = ctk.CTkFrame(tab1, fg_color="transparent")
        header.grid(row=0, column=0, sticky="w", padx=12, pady=(12, 6))
        ctk.CTkLabel(
            header, text="Grabadora de Reuniones",
            font=ctk.CTkFont(size=18, weight="bold")
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header, text="Audio del sistema + micrófono  •  Solo voz, sin video",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        # Selector de modo de uso
        modo = ctk.CTkFrame(tab1, fg_color="transparent")
        modo.grid(row=1, column=0, sticky="w", padx=12, pady=(0, 8))
        ctk.CTkLabel(modo, text="Modo de uso:", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.opt_modo = ctk.CTkOptionMenu(
            modo, values=["Lite", "Completo"],
            variable=self.modo_var, width=120,
            command=self._cambiar_modo
        )
        self.opt_modo.grid(row=0, column=1, sticky="w")

        # Configuración
        cfg = ctk.CTkFrame(tab1)
        cfg.grid(row=2, column=0, sticky="w", padx=12, pady=(0, 6))

        # Carpeta
        ctk.CTkLabel(cfg, text="Carpeta de salida:").grid(row=0, column=0, sticky="w", padx=12, pady=8)
        self.ent_folder = ctk.CTkEntry(cfg, textvariable=self.folder_var, width=280)
        self.ent_folder.grid(row=0, column=1, sticky="w", padx=(8, 8), pady=8)
        self.btn_folder = ctk.CTkButton(cfg, text="Examinar…", width=90, command=self._choose_folder)
        self.btn_folder.grid(row=0, column=2, padx=(0, 12), pady=8)

        # Prefijo y modo salida
        ctk.CTkLabel(cfg, text="Prefíjo:").grid(row=1, column=0, sticky="w", padx=12, pady=8)
        self.ent_prefix = ctk.CTkEntry(cfg, textvariable=self.prefix_var, width=140)
        self.ent_prefix.grid(row=1, column=1, sticky="w", padx=(8, 8), pady=8)
        self.chk_mezclar = ctk.CTkCheckBox(
            cfg, text="Mezclar en un solo archivo",
            variable=self.salida_var,
        )
        self.chk_mezclar.grid(row=1, column=2, sticky="w", padx=(20, 12), pady=8)

        # Dispositivos
        dev = ctk.CTkFrame(tab1)
        dev.grid(row=3, column=0, sticky="w", padx=12, pady=6)

        ctk.CTkLabel(dev, text="Micrófono (tu voz):").grid(row=0, column=0, sticky="w", padx=12, pady=8)
        self.cmb_mic = ctk.CTkComboBox(dev, values=[], state="readonly", width=280)
        self.cmb_mic.grid(row=0, column=1, sticky="w", padx=(8, 8), pady=8)

        ctk.CTkLabel(dev, text="Sistema / loopback (demás):").grid(row=1, column=0, sticky="w", padx=12, pady=8)
        self.cmb_sys = ctk.CTkComboBox(dev, values=[], state="readonly", width=280)
        self.cmb_sys.grid(row=1, column=1, sticky="w", padx=(8, 8), pady=8)

        self.btn_actualizar = ctk.CTkButton(dev, text="Actualizar lista", width=110,
                                            command=self._refresh_devices)
        self.btn_actualizar.grid(row=2, column=0, sticky="w", padx=12, pady=(0, 10))
        self.btn_reset = ctk.CTkButton(dev, text="Restablecer registro", width=130,
                                       fg_color="transparent", border_width=1,
                                       command=self._restablecer_registro)
        self.btn_reset.grid(row=2, column=1, sticky="w", padx=(8, 8), pady=(0, 10))

        # Acciones (botones principales)
        act = ctk.CTkFrame(tab1, fg_color="transparent")
        act.grid(row=4, column=0, sticky="w", padx=12, pady=6)

        self.btn_start = ctk.CTkButton(act, text="Iniciar grabación", width=140,
                                       fg_color="#2ecc71", hover_color="#27ae60",
                                       command=self._start)
        self.btn_start.grid(row=0, column=0, padx=8, pady=8)

        self.btn_pause = ctk.CTkButton(act, text="Pausar", width=100,
                                       fg_color="#f39c12", hover_color="#e67e22",
                                       state="disabled", command=self._pause)
        self.btn_pause.grid(row=0, column=1, padx=8, pady=8)

        self.btn_stop = ctk.CTkButton(act, text="Detener", width=100,
                                      fg_color="#e74c3c", hover_color="#c0392b",
                                      state="disabled", command=self._stop)
        self.btn_stop.grid(row=0, column=2, padx=8, pady=8)

        self.lbl_status = ctk.CTkLabel(act, text="Listo", font=ctk.CTkFont(size=12, weight="bold"),
                                       text_color="gray")
        self.lbl_status.grid(row=0, column=3, padx=(16, 8), pady=8)

        # Checks de post-grabación
        checks = ctk.CTkFrame(act, fg_color="transparent")
        checks.grid(row=1, column=0, columnspan=4, sticky="w", padx=8, pady=(0, 8))
        self.chk_transcribir = ctk.CTkCheckBox(
            checks, text="Transcribir al finalizar",
            variable=self.chk_transcribir_var,
        )
        self.chk_transcribir.grid(row=0, column=0, padx=(0, 16), pady=4)
        self.chk_minuta = ctk.CTkCheckBox(
            checks, text="Generar minuta al finalizar",
            variable=self.chk_minuta_var,
        )
        self.chk_minuta.grid(row=0, column=1, padx=(0, 16), pady=4)

        # Monitoreo (niveles + cronómetros)
        mon = ctk.CTkFrame(tab1)
        mon.grid(row=5, column=0, sticky="w", padx=12, pady=6)

        self.meter_vars = {}
        self.time_vars = {}
        self.meter_bars = {}
        for i, (key, texto) in enumerate((("sistema", "Sistema"), ("microfono", "Micrófono"))):
            row = i
            ctk.CTkLabel(mon, text=texto + ":", font=ctk.CTkFont(weight="bold")).grid(
                row=row, column=0, sticky="w", padx=12, pady=6
            )
            var = ctk.DoubleVar(value=0.0)
            pb = ctk.CTkProgressBar(mon, variable=var, width=260)
            pb.grid(row=row, column=1, sticky="w", padx=(8, 12), pady=6)
            pb.set(0)
            tvar = ctk.StringVar(value="00:00:00")
            ctk.CTkLabel(mon, textvariable=tvar, width=90,
                         font=ctk.CTkFont(family="Consolas", size=12)).grid(
                row=row, column=2, sticky="w", padx=(0, 12), pady=6
            )
            self.meter_vars[key] = var
            self.time_vars[key] = tvar
            self.meter_bars[key] = pb

        # ===== PESTAÑA 2: REPRODUCIR =====
        tab2 = _tab_scroll("Reproducir")

        # Carpeta de reproducción
        carpeta = ctk.CTkFrame(tab2, fg_color="transparent")
        carpeta.grid(row=0, column=0, sticky="w", padx=12, pady=8)
        ctk.CTkLabel(carpeta, text="Carpeta de reproducción:").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.ent_folder_play = ctk.CTkEntry(carpeta, textvariable=self.folder_var, width=280)
        self.ent_folder_play.grid(row=0, column=1, sticky="w", padx=(0, 8))
        ctk.CTkButton(carpeta, text="Examinar…", width=90,
                      command=self._choose_folder_play).grid(
            row=0, column=2, padx=(0, 0)
        )

        # Lista de grabaciones
        lista = ctk.CTkFrame(tab2, fg_color="transparent")
        lista.grid(row=1, column=0, sticky="w", padx=12, pady=(12, 4))
        ctk.CTkLabel(lista, text="Grabaciones disponibles:", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.cmb_rec = ctk.CTkComboBox(lista, values=[], state="readonly", width=280,
                                       command=self._on_rec_selected)
        self.cmb_rec.grid(row=0, column=1, sticky="w", padx=(0, 8))
        ctk.CTkButton(lista, text="Refrescar", width=90,
                      command=self._refresh_recordings).grid(
            row=0, column=2, padx=(0, 0)
        )

        # Botones de acción
        act2 = ctk.CTkFrame(tab2, fg_color="transparent")
        act2.grid(row=2, column=0, sticky="w", padx=12, pady=8)
        self.btn_abrir = ctk.CTkButton(act2, text="Abrir grabación…", width=140,
                                       command=self._abrir_grabacion)
        self.btn_abrir.grid(row=0, column=0, padx=8, pady=8)
        self.btn_play = ctk.CTkButton(act2, text="Reproducir", width=100,
                                      fg_color="#2ecc71", hover_color="#27ae60",
                                      state="disabled", command=self._play_selected)
        self.btn_play.grid(row=0, column=1, padx=8, pady=8)
        self.btn_stop_play = ctk.CTkButton(act2, text="Detener", width=100,
                                            fg_color="#e74c3c", hover_color="#c0392b",
                                            state="disabled", command=self._stop_playback)
        self.btn_stop_play.grid(row=0, column=2, padx=8, pady=8)
        self.lbl_play_status = ctk.CTkLabel(act2, text="", font=ctk.CTkFont(size=11),
                                            text_color="gray")
        self.lbl_play_status.grid(row=0, column=3, padx=(12, 0), pady=8)

        # Barra de progreso
        pb_frame = ctk.CTkFrame(tab2, fg_color="transparent")
        pb_frame.grid(row=3, column=0, sticky="w", padx=12, pady=(0, 8))
        self.pb_play = ctk.CTkProgressBar(pb_frame, width=260)
        self.pb_play.grid(row=0, column=0, sticky="w")
        self.pb_play.set(0)
        self.pb_play.bind("<Button-1>", self._on_play_progress_click)

        # Tiempo e info del archivo
        info_frame = ctk.CTkFrame(tab2, fg_color="transparent")
        info_frame.grid(row=4, column=0, sticky="w", padx=12, pady=(0, 8))
        self.lbl_tiempo_play = ctk.CTkLabel(info_frame, text="00:00:00",
                                            font=ctk.CTkFont(family="Consolas", size=12),
                                            text_color="gray")
        self.lbl_tiempo_play.grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.lbl_archivo_info = ctk.CTkLabel(info_frame, text="",
                                             font=ctk.CTkFont(size=11), text_color="gray")
        self.lbl_archivo_info.grid(row=0, column=1, sticky="w")

        # ===== PESTAÑA 3: TRANSCRIPCIÓN =====
        tab3 = _tab_scroll("Transcripción")

        # Seleccionar archivo
        sel = ctk.CTkFrame(tab3, fg_color="transparent")
        sel.grid(row=0, column=0, sticky="w", padx=12, pady=8)
        ctk.CTkLabel(sel, text="Seleccionar archivo:", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.lbl_archivo_sel = ctk.CTkLabel(sel, text="Ninguno seleccionado",
                                            font=ctk.CTkFont(size=11), text_color="gray")
        self.lbl_archivo_sel.grid(row=0, column=1, sticky="w", padx=(0, 8))
        self.btn_seleccionar_archivo = ctk.CTkButton(
            sel, text="Seleccionar archivo (audio/video)…",
            width=180, command=self._seleccionar_archivo_transcribir
        )
        self.btn_seleccionar_archivo.grid(row=0, column=2, padx=(8, 0))

        # Modelo Whisper
        modelo = ctk.CTkFrame(tab3, fg_color="transparent")
        modelo.grid(row=1, column=0, sticky="w", padx=12, pady=8)
        ctk.CTkLabel(modelo, text="Modelo:").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.opt_whisper = ctk.CTkOptionMenu(
            modelo, values=self._modelos_con_recomendado(),
            variable=self.whisper_model_var, width=140
        )
        self.opt_whisper.grid(row=0, column=1, sticky="w", padx=(0, 8))
        self.btn_info_modelo = ctk.CTkButton(modelo, text="?", width=24,
                                             command=self._mostrar_info_modelo)
        self.btn_info_modelo.grid(row=0, column=2, sticky="w", padx=(8, 0))

        # Botones de acción
        act3 = ctk.CTkFrame(tab3, fg_color="transparent")
        act3.grid(row=2, column=0, sticky="w", padx=12, pady=8)
        self.btn_iniciar_transcripcion = ctk.CTkButton(
            act3, text="Iniciar transcripción", width=130,
            fg_color="#2ecc71", hover_color="#27ae60",
            command=self._iniciar_transcripcion
        )
        self.btn_iniciar_transcripcion.grid(row=0, column=0, padx=8, pady=8)
        self.btn_detener_transcripcion = ctk.CTkButton(
            act3, text="Detener", width=100,
            fg_color="#e74c3c", hover_color="#c0392b",
            state="disabled", command=self._detener_transcripcion
        )
        self.btn_detener_transcripcion.grid(row=0, column=1, padx=8, pady=8)
        self.btn_restablecer_transcripcion = ctk.CTkButton(
            act3, text="Restablecer", width=100,
            fg_color="#f39c12", hover_color="#e67e22",
            command=self._restablecer_transcripcion
        )
        self.btn_restablecer_transcripcion.grid(row=0, column=2, padx=8, pady=8)
        self.btn_generar_minuta = ctk.CTkButton(
            act3, text="Generar minuta", width=130,
            fg_color="#9b59b6", hover_color="#8e44ad",
            command=self._generar_minuta_desde_texto_actual,
        )
        self.btn_generar_minuta.grid(row=0, column=3, padx=8, pady=8)

        # Check minuta
        checks3 = ctk.CTkFrame(tab3, fg_color="transparent")
        checks3.grid(row=3, column=0, sticky="w", padx=12, pady=(0, 8))
        self.chk_minuta_trans = ctk.CTkCheckBox(
            checks3, text="Generar minuta al terminar la transcripción",
            variable=self.chk_minuta_var,
        )
        self.chk_minuta_trans.grid(row=0, column=0, padx=(0, 16))

        # Selector tipo de salida: Minuta o Resumen
        ctk.CTkLabel(checks3, text="Tipo:").grid(row=0, column=1, sticky="w", padx=(16, 4))
        self.opt_tipo_salida = ctk.CTkOptionMenu(
            checks3, values=["Minuta", "Resumen"],
            variable=self.tipo_salida_var, width=100
        )
        self.opt_tipo_salida.grid(row=0, column=2, sticky="w")

        # Botón guardar + estado + tiempo
        info3 = ctk.CTkFrame(tab3, fg_color="transparent")
        info3.grid(row=4, column=0, sticky="w", padx=12, pady=(0, 8))
        self.btn_save_txt = ctk.CTkButton(info3, text="Guardar transcripción…", width=140,
                                          command=self._guardar_transcripcion)
        self.btn_save_txt.grid(row=0, column=0, padx=(0, 12), pady=8)
        self.lbl_trans_status = ctk.CTkLabel(info3, text="", font=ctk.CTkFont(size=11),
                                             text_color="gray")
        self.lbl_trans_status.grid(row=0, column=1, padx=(0, 12), pady=8)
        self.lbl_tiempo_trans = ctk.CTkLabel(info3, text="00:00:00",
                                             font=ctk.CTkFont(family="Consolas", size=12),
                                             text_color="gray")
        self.lbl_tiempo_trans.grid(row=0, column=2, padx=(0, 0), pady=8)

    # -------------------- dispositivos --------------------
    def _refresh_devices(self):
        self.cmb_mic.set("")
        self.cmb_sys.set("")

        mics = []
        systems = []
        try:
            devices = self.capture.list_input_devices()
            for d in devices:
                entrada = f"{d['index']} - {d['name']}"
                if d["is_loopback"]:
                    systems.append(d)
                else:
                    mics.append(d)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Error", f"No se pudo listar dispositivos de audio:\n{exc}")
            return

        self.mics = mics
        self.systems = systems

        self.cmb_mic.configure(values=[f"{d['index']} - {d['name']}" for d in mics])
        self.cmb_sys.configure(values=[f"{d['index']} - {d['name']}" for d in systems])

        if mics:
            self.cmb_mic.set(f"{mics[0]['index']} - {mics[0]['name']}")
        if systems:
            self.cmb_sys.set(f"{systems[0]['index']} - {systems[0]['name']}")

        self._log(f"Dispositivos listos: {len(mics)} micrófono(s), {len(systems)} sistema/loopback.")
        if not systems:
            self._log("AVISO: no se detectó dispositivo de loopback. El audio del sistema no se grabará.",
                      warn=True)

    # -------------------- acciones --------------------
    def _choose_folder(self):
        carpeta = filedialog.askdirectory(initialdir=self.folder_var.get())
        if carpeta:
            self.folder_var.set(carpeta)

    def _index_from_combobox(self, combobox, pairs):
        texto = combobox.get()
        for idx, d in enumerate(pairs):
            entrada = f"{d['index']} - {d['name']}"
            if entrada == texto:
                return idx
        return None

    def _timestamp(self):
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _cambiar_modo(self, valor):
        """Cambia el modo de uso (Lite / Completo) y aplica los controles."""
        self._aplicar_modo_lite_completo()

    def _establecer_estado_proceso(self, proceso=None):
        """Bloquea/desbloquea controles según el proceso activo.

        Reglas de prioridad (solo un proceso a la vez):
        - Grabando: solo se permite Detener (y Pausar/Reanudar).
        - Reproduciendo: solo se permite Detener reproducción.
        - Transcribiendo: solo se permite Detener y Restablecer transcripción.
        - Ninguno: todo disponible según el modo (Lite/Completo).

        Args:
            proceso: None, "grabacion", "reproduccion" o "transcripcion".
        """
        self.proceso_activo = proceso
        estado_normal = "normal"
        estado_bloqueado = "disabled"

        def _set(widget, estado):
            if widget is not None:
                try:
                    widget.configure(state=estado)
                except Exception:  # noqa: BLE001
                    pass

        # ---------- Pestaña Grabar ----------
        _set(self.opt_modo, estado_bloqueado if proceso else estado_normal)
        _set(self.ent_folder, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_folder, estado_bloqueado if proceso else estado_normal)
        _set(self.ent_prefix, estado_bloqueado if proceso else estado_normal)
        _set(self.chk_mezclar, estado_bloqueado if proceso else estado_normal)
        _set(self.cmb_mic, estado_bloqueado if proceso else estado_normal)
        _set(self.cmb_sys, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_actualizar, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_reset, estado_bloqueado if proceso else estado_normal)
        _set(self.chk_transcribir, estado_bloqueado if proceso else estado_normal)
        _set(self.chk_minuta, estado_bloqueado if proceso else estado_normal)

        if proceso == "grabacion":
            _set(self.btn_start, estado_bloqueado)
            _set(self.btn_pause, estado_normal if not self.paused else estado_normal)
            _set(self.btn_stop, estado_normal)
            self.lbl_status.configure(text="Grabando…", text_color="#2ecc71")
        else:
            _set(self.btn_start, estado_normal)
            _set(self.btn_pause, estado_bloqueado)
            _set(self.btn_stop, estado_bloqueado)
            if proceso is None:
                self.lbl_status.configure(text="Listo", text_color="gray")

        # ---------- Pestaña Reproducir ----------
        _set(self.ent_folder_play, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_abrir, estado_bloqueado if proceso else estado_normal)
        _set(self.cmb_rec, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_play, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_stop_play, estado_bloqueado if proceso else estado_normal)

        if proceso == "reproduccion":
            _set(self.btn_stop_play, estado_normal)
            self.lbl_play_status.configure(text="Reproduciendo…", text_color="#2ecc71")
        else:
            if proceso is None:
                # Habilitar Reproducir solo si hay algo seleccionado
                _set(self.btn_play, estado_normal if self.cmb_rec.get() else estado_bloqueado)
                _set(self.btn_stop_play, estado_bloqueado)
                self.lbl_play_status.configure(text="Detenido", text_color="gray")

        # ---------- Pestaña Transcripción ----------
        _set(self.btn_seleccionar_archivo, estado_bloqueado if proceso else estado_normal)
        _set(self.opt_whisper, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_info_modelo, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_iniciar_transcripcion, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_detener_transcripcion, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_restablecer_transcripcion, estado_bloqueado if proceso else estado_normal)
        _set(self.chk_minuta_trans, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_generar_minuta, estado_bloqueado if proceso else estado_normal)
        _set(self.btn_save_txt, estado_bloqueado if proceso else estado_normal)

        if proceso == "transcripcion":
            _set(self.btn_detener_transcripcion, estado_normal)
            _set(self.btn_restablecer_transcripcion, estado_normal)
            self.lbl_trans_status.configure(text="Transcribiendo…", text_color="#f39c12")
        else:
            if proceso is None:
                _set(self.btn_iniciar_transcripcion, estado_normal)
                _set(self.btn_detener_transcripcion, estado_bloqueado)
                _set(self.btn_restablecer_transcripcion, estado_normal)
                if not self.lbl_trans_status.cget("text"):
                    self.lbl_trans_status.configure(text="", text_color="gray")

        # ---------- Aplicar modo Lite/Completo cuando no hay proceso ----------
        if proceso is None:
            self._aplicar_modo_lite_completo()

    def _aplicar_modo_lite_completo(self):
        """Habilita o deshabilita controles de minuta según el modo seleccionado.

        Lite: solo grabar y transcribir (sin Ollama ni minuta).
        Completo: habilita generación de minuta con Ollama.
        """
        estado_normal = "normal"
        estado_bloqueado = "disabled"

        def _set(widget, estado):
            if widget is not None:
                try:
                    widget.configure(state=estado)
                except Exception:  # noqa: BLE001
                    pass

        completo = (self.modo_var.get().lower() == "completo")

        # Pestaña Grabar: check de minuta al finalizar
        _set(self.chk_minuta, estado_normal if completo else estado_bloqueado)
        if not completo:
            self.chk_minuta_var.set(False)

        # Pestaña Transcripción: check, botón de minuta y tipo de salida
        _set(self.chk_minuta_trans, estado_normal if completo else estado_bloqueado)
        _set(self.btn_generar_minuta, estado_normal if completo else estado_bloqueado)
        _set(self.opt_tipo_salida, estado_normal if completo else estado_bloqueado)
        if not completo:
            self.chk_minuta_var.set(False)

        # Etiqueta de estado
        if completo:
            self._log("Modo: Completo (con generación de minuta vía Ollama).")
        else:
            self._log("Modo: Lite (solo grabación y transcripción).")

    def _set_controles_grabacion(self, bloquear):
        """Mantiene retrocompatibilidad; delega en _establecer_estado_proceso."""
        if bloquear:
            self._establecer_estado_proceso("grabacion")
        else:
            self._establecer_estado_proceso(None)

    def _start(self):
        if self.recording:
            return
        # Reiniciar registro de eventos para cada nueva grabación
        self.txt_log.delete("1.0", "end")
        mic_idx = self._index_from_combobox(self.cmb_mic, self.mics)
        sys_idx = self._index_from_combobox(self.cmb_sys, self.systems)

        if mic_idx is None and sys_idx is None:
            messagebox.showwarning("Atención", "Selecciona al menos un dispositivo de audio.")
            return

        ts = self._timestamp()
        prefix = self.prefix_var.get().strip() or "reunion"
        folder = self.folder_var.get()

        self.sources = {}
        if mic_idx is not None:
            d = self.mics[mic_idx]
            path = os.path.join(folder, f"{prefix}_{ts}_microfono.wav")
            self.sources["microfono"] = AudioSource(
                d["index"], "micrófono", path,
                d["rate"], d["channels"], d["name"],
            )
        if sys_idx is not None:
            d = self.systems[sys_idx]
            path = os.path.join(folder, f"{prefix}_{ts}_sistema.wav")
            self.sources["sistema"] = AudioSource(
                d["index"], "sistema", path,
                d["rate"], d["channels"], d["name"],
            )

        for key, src in self.sources.items():
            src.start()
            self._log(f"Grabando {key} desde '{src.device_name}' ({src.rate} Hz, {src.channels} ch) -> {os.path.basename(src.output_path)}")

        self.recording = True
        self.paused = False
        self._set_controles_grabacion(True)
        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal", text="Pausar")
        self.btn_stop.configure(state="normal")
        self.lbl_status.configure(text="Grabando…", text_color="#2ecc71")

    def _pause(self):
        if not self.recording:
            return
        self.paused = not self.paused
        for src in self.sources.values():
            if self.paused:
                src.pause()
            else:
                src.resume()
        if self.paused:
            self.btn_pause.configure(text="Reanudar")
            self.lbl_status.configure(text="Pausado", text_color="#f39c12")
            self._log("Grabación pausada.")
        else:
            self.btn_pause.configure(text="Pausar")
            self.lbl_status.configure(text="Grabando…", text_color="#2ecc71")
            self._log("Grabación reanudada.")

    def _stop(self):
        if not self.recording:
            return
        self.recording = False
        self.paused = False
        self.btn_stop.configure(state="disabled")
        self.btn_pause.configure(state="disabled", text="Pausar")
        self.lbl_status.configure(text="Guardando archivos…", text_color="#f39c12")
        self.update_idletasks()

        rutas = []
        for key in ("microfono", "sistema"):
            src = self.sources.get(key)
            if src is None:
                continue
            saved = src.stop()
            if saved:
                self._log(f"Guardado: {saved}")
                rutas.append(saved)
            else:
                self._log(f"{key}: no se capturó audio.", warn=True)

        self.sources = {}
        self._set_controles_grabacion(False)
        self.btn_start.configure(state="normal")
        self.lbl_status.configure(text="Listo", text_color="gray")
        self._log("Grabación detenida.")
        if rutas:
            self._mezclar_si_solicitado(rutas)
        self._refresh_recordings()
        self._preguntar_transcripcion_al_finalizar(rutas)

    def _preguntar_transcripcion_al_finalizar(self, rutas):
        """Muestra dónde se guardó la grabación y, si está activo, transcribe automáticamente."""
        archivo = None
        if self.salida_var.get():
            ts = self._timestamp()
            prefix = self.prefix_var.get().strip() or "reunion"
            folder = self.folder_var.get()
            candidato = os.path.join(folder, f"{prefix}_{ts}_mezclado.wav")
            if os.path.exists(candidato):
                archivo = candidato
        if archivo is None:
            for r in reversed(rutas):
                if os.path.exists(r):
                    archivo = r
                    break
        if archivo is None:
            return

        nombre = os.path.basename(archivo)
        self._log(f"Grabación guardada en: {archivo}")
        messagebox.showinfo(
            "Grabación guardada",
            f"El archivo se guardó en:\n{archivo}",
        )

        # Si está activo el check, transcribir automáticamente sin preguntar
        if self.chk_transcribir_var.get():
            self.tabs.set("Transcripción")
            self.cmb_rec.set(nombre)
            self.rec_file_var.set(archivo)
            self.video_file_var.set(archivo)
            self.lbl_archivo_sel.configure(text=nombre, text_color="#2ecc71")
            self._log(f"Transcripción automática iniciada para: {nombre}")
            self._iniciar_transcripcion()

    def _choose_folder_play(self):
        """Elige la carpeta de reproducción (usa la misma variable de salida)."""
        carpeta = filedialog.askdirectory(initialdir=self.folder_var.get())
        if carpeta:
            self.folder_var.set(carpeta)
            self._refresh_recordings()

    def _seleccionar_archivo_transcribir(self):
        """Selecciona un archivo de audio o video para transcribir."""
        formatos = formatos_video_soportados() + [".wav", ".mp3", ".flac", ".ogg"]
        filtros = [
            ("Audio/Video", "*" + " *".join(formatos)),
            ("Todos los archivos", "*.*")
        ]
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo de audio o video",
            filetypes=filtros
        )
        if not ruta:
            return
        nombre = os.path.basename(ruta)
        self.video_file_var.set(ruta)
        self.lbl_archivo_sel.configure(text=nombre, text_color="#2ecc71")
        self._log(f"Archivo seleccionado para transcripción: {nombre}")

    def _iniciar_transcripcion(self):
        """Inicia la transcripción del archivo seleccionado (audio o video)."""
        if self.transcriber.is_transcribing():
            messagebox.showwarning("Atención", "Ya hay una transcripción en curso.")
            return
        if self.proceso_activo == "grabacion":
            messagebox.showwarning("Atención", "No se puede transcribir mientras se está grabando.")
            return
        if self.proceso_activo == "reproduccion":
            messagebox.showwarning("Atención", "No se puede transcribir mientras se está reproduciendo.")
            return

        ruta_archivo = self.video_file_var.get().strip()
        if not ruta_archivo or not os.path.exists(ruta_archivo):
            messagebox.showwarning("Atención", "Selecciona un archivo de audio o video.")
            return

        # Si es video, extraer audio a la carpeta de grabaciones
        ext = os.path.splitext(ruta_archivo)[1].lower()
        formatos_video = formatos_video_soportados()

        if ext in formatos_video:
            if not ffmpeg_disponible():
                messagebox.showerror(
                    "ffmpeg no disponible",
                    "ffmpeg no está instalado. No se puede extraer audio de video."
                )
                return
            self.lbl_trans_status.configure(text="Extrayendo audio del video…",
                                            text_color="#f39c12")
            self.update_idletasks()
            try:
                ts = self._timestamp()
                prefix = self.prefix_var.get().strip() or "reunion"
                folder = self.folder_var.get()
                audio_salida = os.path.join(folder, f"{prefix}_{ts}_audio_extraido.wav")
                extraer_audio(ruta_archivo, audio_salida)
                ruta_archivo = audio_salida
                self._log(f"Audio extraído del video: {os.path.basename(audio_salida)}")
                self._refresh_recordings()
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error al extraer audio", str(exc))
                self._log(f"Error al extraer audio: {exc}", warn=True)
                return

        modelo = self._extraer_modelo_puro(self.whisper_model_var.get())
        self.transcript_text = ""
        self.txt_transcript.delete("1.0", "end")
        self._cancelar_transcripcion = False
        self._establecer_estado_proceso("transcripcion")
        self.btn_iniciar_transcripcion.configure(state="disabled")
        self.btn_detener_transcripcion.configure(state="normal")
        self.btn_restablecer_transcripcion.configure(state="disabled")
        self.lbl_trans_status.configure(text="Transcribiendo…", text_color="#f39c12")
        self._log(f"Iniciando transcripción de '{os.path.basename(ruta_archivo)}' con modelo '{modelo}'…")
        self.trans_start_time = time.time()

        def on_progreso(mensaje):
            self.lbl_trans_status.configure(text=mensaje)

        def _restaurar_botones():
            self._establecer_estado_proceso(None)
            self.btn_iniciar_transcripcion.configure(state="normal")
            self.btn_detener_transcripcion.configure(state="disabled")
            self.btn_restablecer_transcripcion.configure(state="normal")

        def on_hecho(texto):
            if self._cancelar_transcripcion:
                _restaurar_botones()
                self.lbl_trans_status.configure(text="Transcripción cancelada", text_color="#f39c12")
                self._log("Transcripción cancelada por el usuario.")
                return
            self.transcript_text = texto
            self.txt_transcript.delete("1.0", "end")
            self.txt_transcript.insert("1.0", texto)
            _restaurar_botones()
            self.lbl_trans_status.configure(text="Transcripción lista", text_color="#2ecc71")
            self._log(f"Transcripción terminada: {len(texto)} caracteres.")

            # Si está activo el check, generar minuta automáticamente
            if self.chk_minuta_var.get():
                self._generar_minuta_despues_de_transcripcion(texto, ruta_archivo)

        def on_error(exc):
            if self._cancelar_transcripcion:
                _restaurar_botones()
                self.lbl_trans_status.configure(text="Transcripción cancelada", text_color="#f39c12")
                self._log("Transcripción cancelada por el usuario.")
                return
            _restaurar_botones()
            self.lbl_trans_status.configure(text="Error al transcribir", text_color="#e74c3c")
            self._log(f"Error en transcripción: {exc}", warn=True)
            messagebox.showerror("Error al transcribir", str(exc))

        # Reutilizar el transcriber si ya está cargado con el mismo modelo
        # para no recargar el modelo de Whisper en cada transcripción.
        if self.transcriber is None or self.transcriber.model_name != modelo:
            self.transcriber = WhisperTranscriber(model_name=modelo)
        self.transcriber.transcribe(ruta_archivo, ruta_archivo + ".txt",
                                    on_progress=on_progreso,
                                    on_done=on_hecho,
                                    on_error=on_error)

    def _detener_transcripcion(self):
        """Solicita detener la transcripción en curso."""
        if not self.transcriber.is_transcribing():
            return
        self._cancelar_transcripcion = True
        self.btn_detener_transcripcion.configure(state="disabled")
        self.lbl_trans_status.configure(text="Deteniendo transcripción…", text_color="#f39c12")
        self._log("Solicitando detención de transcripción…")

    def _restablecer_transcripcion(self):
        """Limpia la transcripción actual y deja la pantalla lista para iniciar de nuevo."""
        if self.transcriber.is_transcribing() and not self._cancelar_transcripcion:
            if not messagebox.askyesno("Restablecer",
                                       "Hay una transcripción en curso. ¿Detenerla y restablecer?"):
                return
            self._cancelar_transcripcion = True
        self.transcript_text = ""
        self.txt_transcript.delete("1.0", "end")
        self.lbl_trans_status.configure(text="", text_color="gray")
        self.lbl_tiempo_trans.configure(text="00:00:00")
        self._establecer_estado_proceso(None)
        self.btn_iniciar_transcripcion.configure(state="normal")
        self.btn_detener_transcripcion.configure(state="disabled")
        self.btn_restablecer_transcripcion.configure(state="normal")
        self._cancelar_transcripcion = False
        self._log("Transcripción restablecida. Listo para iniciar de nuevo.")

    def _generar_minuta_despues_de_transcripcion(self, texto, ruta_audio):
        """Genera minuta o resumen después de una transcripción usando el prompt guardado."""
        if self.modo_var.get().lower() != "completo":
            return
        try:
            config = _mg_cargar_config_ollama()
            tipo = self.tipo_salida_var.get().lower()
            if tipo == "resumen":
                prompt_actual = self.prompt_resumen_actual
                sufijo = "_resumen.txt"
                nombre_tipo = "resumen"
            else:
                prompt_actual = self.prompt_minuta_actual
                sufijo = "_minuta.txt"
                nombre_tipo = "minuta"
            prompt_completo = _mg_construir_prompt(texto, prompt_actual)
            resultado = _mg_generar_minuta(
                texto,
                prompt_completo,
                modelo=config.get("modelo", "qwen3.5:4b"),
                url_ollama=config.get("url_ollama", "http://localhost:11434/api/generate"),
            )
            base = os.path.splitext(ruta_audio)[0]
            ruta_salida = base + sufijo
            with open(ruta_salida, "w", encoding="utf-8") as f:
                f.write(resultado)
            self._log(f"{nombre_tipo.capitalize()} generado y guardado en: {ruta_salida}")
            self.lbl_trans_status.configure(
                text=f"Transcripción lista + {nombre_tipo} generado", text_color="#2ecc71"
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"Error al generar {nombre_tipo}: {exc}", warn=True)
            self.lbl_trans_status.configure(
                text=f"Error al generar {nombre_tipo}", text_color="#e74c3c"
            )
            messagebox.showerror(f"Error al generar {nombre_tipo}", str(exc))

    def _generar_minuta_desde_texto_actual(self):
        """Genera minuta o resumen a partir del texto ya transcrito en pantalla."""
        if self.modo_var.get().lower() != "completo":
            messagebox.showwarning(
                "Modo Lite",
                "La generación de minuta/resumen solo está disponible en modo Completo."
            )
            return
        texto = self.transcript_text.strip()
        if not texto:
            messagebox.showwarning("Atención", "No hay texto transcrito para generar.")
            return

        try:
            config = _mg_cargar_config_ollama()
            tipo = self.tipo_salida_var.get().lower()
            if tipo == "resumen":
                prompt_actual = self.prompt_resumen_actual
                sufijo = "_resumen.txt"
                nombre_tipo = "resumen"
                mensaje_tipo = "Resumen generado"
            else:
                prompt_actual = self.prompt_minuta_actual
                sufijo = "_minuta.txt"
                nombre_tipo = "minuta"
                mensaje_tipo = "Minuta generada"
            prompt_completo = _mg_construir_prompt(texto, prompt_actual)
            resultado = _mg_generar_minuta(
                texto,
                prompt_completo,
                modelo=config.get("modelo", "qwen3.5:4b"),
                url_ollama=config.get("url_ollama", "http://localhost:11434/api/generate"),
            )
            ruta_salida = os.path.join(self.folder_var.get(), nombre_tipo + sufijo.replace("_", ""))
            with open(ruta_salida, "w", encoding="utf-8") as f:
                f.write(resultado)
            self._log(f"{nombre_tipo.capitalize()} generado desde texto actual y guardado en: {ruta_salida}")
            messagebox.showinfo(
                mensaje_tipo,
                f"El {nombre_tipo} se guardó en:\n{ruta_salida}",
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"Error al generar {nombre_tipo}: {exc}", warn=True)
            messagebox.showerror(f"Error al generar {nombre_tipo}", str(exc))

    def _mezclar_si_solicitado(self, rutas):
        if not self.salida_var.get() or len(rutas) < 2:
            return
        ts = self._timestamp()
        prefix = self.prefix_var.get().strip() or "reunion"
        folder = self.folder_var.get()
        salida = os.path.join(folder, f"{prefix}_{ts}_mezclado.wav")
        try:
            self._mezclar_archivos(rutas, salida)
            self._log(f"Mezclado generado: {os.path.basename(salida)}")
            for r in rutas:
                try:
                    os.remove(r)
                except OSError:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001
            self._log(f"Error al mezclar: {exc}", warn=True)
            messagebox.showerror("Error al mezclar", str(exc))

    def _mezclar_archivos(self, rutas, salida):
        datas = []
        rates = []
        channels = []
        width = SAMPLE_WIDTH
        for r in rutas:
            with wave.open(r, "rb") as w:
                datas.append(w.readframes(w.getnframes()))
                rates.append(w.getframerate())
                channels.append(w.getnchannels())

        rate_out = max(rates)
        channels_out = max(channels)

        procesadas = []
        for data, rate, ch in zip(datas, rates, channels):
            if rate != rate_out:
                data, _ = audioop.ratecv(data, width, ch, rate, rate_out, None)
            if ch == 1 and channels_out == 2:
                data = audioop.tostereo(data, width, 1.0, 1.0)
            elif ch == 2 and channels_out == 1:
                data = audioop.tomono(data, width, 0.5, 0.5)
            procesadas.append(data)

        min_len = min(len(d) for d in procesadas)
        procesadas = [d[:min_len] for d in procesadas]

        # Mezcla acumulativa: soporta 2 o más archivos de audio.
        mezclado = procesadas[0]
        for siguiente in procesadas[1:]:
            mezclado = audioop.add(mezclado, siguiente, width)
        # Atenuación suave para evitar recortes (clipping) al sumar fuentes.
        mezclado = audioop.mul(mezclado, width, 0.5)

        with wave.open(salida, "wb") as w:
            w.setnchannels(channels_out)
            w.setsampwidth(width)
            w.setframerate(rate_out)
            w.writeframes(mezclado)

    def _restablecer_registro(self):
        if not messagebox.askyesno("Restablecer registro",
                                   "¿Limpiar el registro de eventos y restablecer las opciones por defecto?"):
            return
        # Limpiar el registro de eventos (el textbox está disabled por defecto)
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

        # Restablecer opciones por defecto
        self.folder_var.set(os.path.join(BASE_DIR, "grabaciones"))
        self.prefix_var.set("reunion")
        self.salida_var.set(False)
        self.chk_transcribir_var.set(True)
        self.chk_minuta_var.set(False)

        # Restablecer modo a Lite y aplicar controles
        self.modo_var.set("Lite")
        self._aplicar_modo_lite_completo()

        # Restablecer estado de controles (ningún proceso activo)
        self._establecer_estado_proceso(None)

        self._log("Registro restablecido. Opciones por defecto aplicadas.")

    def _refresh_recordings(self):
        folder = self.folder_var.get()
        files = []
        if os.path.isdir(folder):
            for name in sorted(os.listdir(folder)):
                if name.lower().endswith(".wav"):
                    files.append(name)
        self.cmb_rec.configure(values=files)
        if files:
            self.cmb_rec.set(files[0])
            self.rec_file_var.set(files[0])
        else:
            self.cmb_rec.set("")
            self.rec_file_var.set("")

    def _on_rec_selected(self, choice):
        self.rec_file_var.set(choice)

    def _play_selected(self):
        if self.proceso_activo == "grabacion":
            messagebox.showwarning("Atención", "No se puede reproducir mientras se está grabando.")
            return
        if self.proceso_activo == "transcripcion":
            messagebox.showwarning("Atención", "No se puede reproducir mientras se está transcribiendo.")
            return
        if self.player.playing:
            self._stop_playback()
        choice = self.cmb_rec.get()
        if not choice:
            messagebox.showwarning("Atención", "Selecciona una grabación de la lista.")
            return
        path = os.path.join(self.folder_var.get(), choice)
        if not os.path.exists(path):
            messagebox.showerror("Error", f"No se encontró el archivo:\n{path}")
            return
        if not self.player.load(path):
            messagebox.showerror("Error", "No se pudo cargar el archivo de audio.")
            return
        self._establecer_estado_proceso("reproduccion")
        self.player.play()
        self.btn_play.configure(state="disabled")
        self.btn_stop_play.configure(state="normal")
        self.lbl_play_status.configure(text="Reproduciendo: " + choice, text_color="#2ecc71")
        self._log(f"Reproduciendo: {choice}")

        # Mostrar tamaño y duracion del archivo
        try:
            tamano_bytes = os.path.getsize(path)
            tamano_mb = tamano_bytes / (1024 * 1024)
            dur = self.player.duration_sec
            self.lbl_archivo_info.configure(
                text=f"{tamano_mb:.2f} MB  •  {self.formatear_tiempo(dur)}",
                text_color="gray"
            )
        except Exception:  # noqa: BLE001
            self.lbl_archivo_info.configure(text="", text_color="gray")

    def _stop_playback(self):
        self.player.stop()
        self._establecer_estado_proceso(None)
        self.btn_play.configure(state="normal")
        self.btn_stop_play.configure(state="disabled")
        self.lbl_play_status.configure(text="Detenido", text_color="gray")
        self.pb_play.set(0)
        self.lbl_archivo_info.configure(text="", text_color="gray")

    # -------------------- detección de hardware --------------------
    def _modelos_con_recomendado(self):
        """Devuelve la lista de modelos con el recomendado entre paréntesis."""
        info = self.system_info
        recomendado, razon, _ = modelo_whisper_recomendado(info)
        modelos = []
        for m in list_available_models():
            if m == recomendado:
                modelos.append(f"{m} (recomendado para tu equipo)")
            else:
                modelos.append(m)
        return modelos

    def _extraer_modelo_puro(self, valor_con_etiqueta):
        """Extrae el nombre puro del modelo quitando '(recomendado para tu equipo)'."""
        return valor_con_etiqueta.split(" (")[0]

    def _cargar_prompt_minuta(self):
        """Carga el prompt de minuta desde prompts/minuta_default.txt."""
        ruta = os.path.join(os.getcwd(), "prompts", "minuta_default.txt")
        if os.path.exists(ruta):
            try:
                with open(ruta, "r", encoding="utf-8") as f:
                    return f.read()
            except OSError:  # noqa: BLE001
                pass
        # Fallback: prompt embebido mínimo
        return (
            "Eres un asistente especializado en elaborar minutas profesionales "
            "de reuniones empresariales.\n\n"
            "TRANSCRIPCIÓN:\n{transcripcion}"
        )

    def _cargar_prompt_resumen(self):
        """Carga el prompt de resumen desde prompts/resumen_default.txt."""
        ruta = os.path.join(os.getcwd(), "prompts", "resumen_default.txt")
        if os.path.exists(ruta):
            try:
                with open(ruta, "r", encoding="utf-8") as f:
                    return f.read()
            except OSError:  # noqa: BLE001
                pass
        # Fallback: prompt embebido mínimo
        return (
            "Eres un asistente especializado en elaborar resúmenes claros "
            "y concisos de reuniones.\n\nTRANSCRIPCIÓN:\n{transcripcion}"
        )

    def _mostrar_info_modelo(self):
        """Muestra una ventana emergente con la recomendación de modelo para el equipo."""
        info = self.system_info
        recomendado, razon, desaconsejados = modelo_whisper_recomendado(info)
        suficiente, necesario = espacio_suficiente_para_modelo(recomendado, info)
        whisperx = "Sí" if puede_ejecutar_whisperx(info) else "No"

        mensaje = (
            f"Tu equipo:\n"
            f"  SO: {info.so} {info.so_version}\n"
            f"  CPU: {info.procesador} ({info.nucleos_cpu} núcleos)\n"
            f"  RAM: {info.memoria_total_gb} GB\n"
            f"  GPU NVIDIA: {'Sí' if info.tiene_gpu_nvidia else 'No'}\n"
            f"  CUDA: {'Sí' if info.tiene_cuda else 'No'}\n"
            f"  Espacio libre: {info.espacio_libre_gb} GB\n\n"
            f"Modelo recomendado: {recomendado}\n"
            f"Razón: {razon}\n"
            f"Espacio necesario para {recomendado}: {necesario} GB\n"
            f"WhisperX disponible: {whisperx}\n\n"
            "Puedes elegir cualquier modelo, pero los más pesados pueden"
            " ralentizar tu equipo."
        )
        messagebox.showinfo("Información del modelo Whisper", mensaje)

    # -------------------- transcripción --------------------
    def _seleccionar_video_para_transcribir(self):
        """Selecciona un archivo de video, extrae su audio y lo prepara para transcripción."""
        if not ffmpeg_disponible():
            messagebox.showerror(
                "ffmpeg no disponible",
                "ffmpeg no está instalado en tu sistema.\n\n"
                "Instálalo desde https://ffmpeg.org/download.html "
                "y asegúrate de que esté en el PATH.\n\n"
                "Sin ffmpeg no se puede extraer audio de videos."
            )
            return

        formatos = formatos_video_soportados()
        filtros = [("Video", "*" + " *".join(formatos)), ("Todos los archivos", "*.*")]
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo de video",
            filetypes=filtros
        )
        if not ruta:
            return

        nombre = os.path.basename(ruta)
        self.video_file_var.set(ruta)
        self.lbl_archivo_sel.configure(text=nombre, text_color="#2ecc71")
        self._log(f"Video seleccionado para extraer audio: {nombre}")

    def _guardar_transcripcion(self):
        if not self.transcript_text.strip():
            messagebox.showwarning("Atención", "No hay transcripción para guardar.")
            return
        predeterminado = os.path.join(self.folder_var.get(), "transcripcion.txt")
        ruta = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=predeterminado,
            filetypes=[("Texto", "*.txt"), ("Todos los archivos", "*.*")]
        )
        if ruta:
            try:
                with open(ruta, "w", encoding="utf-8") as f:
                    f.write(self.transcript_text)
                self._log(f"Transcripción guardada en: {ruta}")
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error", f"No se pudo guardar:\n{exc}")

    # -------------------- menú --------------------
    def _nueva_grabacion(self):
        """Restablece todo para iniciar una nueva grabación."""
        if self.recording:
            if not messagebox.askokcancel("Nueva grabación",
                                          "Hay una grabación en curso. ¿Detenerla y empezar una nueva?"):
                return
            self._stop()
        self.player.stop()
        self.transcript_text = ""
        self.txt_transcript.delete("1.0", "end")
        self.cmb_rec.set("")
        self.rec_file_var.set("")
        self.lbl_play_status.configure(text="", text_color="gray")
        self.pb_play.set(0)
        self.txt_log.delete("1.0", "end")
        self._log("Nueva grabación: todo restablecido.")

    def _abrir_grabacion(self):
        """Abre un archivo de audio o video. Si es video, extrae el audio y lo
        guarda en la carpeta de grabaciones antes de reproducir."""
        formatos = formatos_video_soportados() + [".wav", ".mp3", ".flac", ".ogg"]
        filtros = [
            ("Audio/Video", "*" + " *".join(formatos)),
            ("Todos los archivos", "*.*")
        ]
        ruta = filedialog.askopenfilename(
            title="Abrir grabación",
            filetypes=filtros
        )
        if not ruta:
            return

        ext = os.path.splitext(ruta)[1].lower()
        formatos_video = formatos_video_soportados()
        nombre = os.path.basename(ruta)

        # Si es video, extraer audio a la carpeta de grabaciones
        if ext in formatos_video:
            if not ffmpeg_disponible():
                messagebox.showerror(
                    "ffmpeg no disponible",
                    "ffmpeg no está instalado. No se puede abrir este video."
                )
                return
            self.lbl_play_status.configure(text="Extrayendo audio del video…",
                                           text_color="#f39c12")
            self.update_idletasks()
            try:
                ts = self._timestamp()
                prefix = self.prefix_var.get().strip() or "reunion"
                folder = self.folder_var.get()
                audio_salida = os.path.join(folder, f"{prefix}_{ts}_audio_extraido.wav")
                extraer_audio(ruta, audio_salida)
                ruta_audio = audio_salida
                self._log(f"Audio extraído del video: {os.path.basename(audio_salida)}")
                self._refresh_recordings()
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error al extraer audio", str(exc))
                self._log(f"Error al extraer audio: {exc}", warn=True)
                return
        else:
            ruta_audio = ruta

        # Cargar en el reproductor
        if not self.player.load(ruta_audio):
            messagebox.showerror("Error", "No se pudo cargar el archivo de audio.")
            return

        self.cmb_rec.set(nombre)
        self.rec_file_var.set(nombre)
        self.lbl_play_status.configure(text="Cargado: " + nombre, text_color="#2ecc71")
        self.pb_play.set(0)
        self.btn_play.configure(state="normal")
        self._log(f"Grabación abierta: {nombre}")

    def _ayuda(self):
        info = self.system_info
        recomendado, razon, _ = modelo_whisper_recomendado(info)
        mensaje = (
            "Grabadora de Reuniones - Voz\n\n"
            "1. Selecciona micrófono y dispositivo de sistema/loopback.\n"
            "2. Pulsa Iniciar grabación. Verás niveles y cronómetro en vivo.\n"
            "3. Usa Pausar / Reanudar para interrumpir y continuar.\n"
            "4. Pulsa Detener para guardar.\n"
            "5. En la sección inferior puedes reproducir, cortar y transcribir grabaciones.\n\n"
            "Los archivos se guardan en WAV. La transcripción usa Whisper localmente.\n\n"
            f"Tu equipo: {info.so} {info.so_version}, {info.nucleos_cpu} núcleos CPU, "
            f"{info.memoria_total_gb} GB RAM.\n"
            f"Modelo Whisper recomendado: {recomendado} ({razon})."
        )
        messagebox.showinfo("Ayuda", mensaje)

    def _acerca_de(self):
        info = self.system_info
        whisperx_disponible = "Sí" if puede_ejecutar_whisperx(info) else "No (necesita GPU + CUDA + 8 GB+ RAM)"
        mensaje = (
            "Grabadora de Reuniones - Voz\n"
            "Versión 1.0\n\n"
            "Programa de escritorio en Python para grabar reuniones de Teams, Zoom, etc.\n"
            "Solo audio, sin video.\n\n"
            "Whisper es local: el modelo se descarga una vez y todo el procesamiento ocurre en tu equipo.\n"
            f"WhisperX disponible: {whisperx_disponible}\n\n"
            "Desarrollado por: Lynch Byte\n\n"
            "Licencia MIT. Código abierto."
        )
        messagebox.showinfo("Acerca de…", mensaje)

    # -------------------- configuración (diálogo) --------------------

    def _abrir_configuracion(self):
        """Abre el diálogo de configuración: prompt de minuta y Ollama."""
        dlg = ctk.CTkToplevel(self)
        dlg.title("Configuración")
        dlg.geometry("700x650")
        dlg.transient(self)
        dlg.grab_set()

        dlg.grid_columnconfigure(0, weight=1)
        dlg.grid_rowconfigure(1, weight=1)

        # --- Prompt de minuta ---
        ctk.CTkLabel(dlg, text="Prompt de la minuta", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=12, pady=(12, 6)
        )
        ctk.CTkLabel(dlg, text="Edite el prompt que se usará para generar minutas. "
                               "Se guarda en prompts/minuta_default.txt.",
                     font=ctk.CTkFont(size=11), text_color="gray").grid(
            row=0, column=0, sticky="w", padx=12, pady=(30, 6)
        )

        txt_prompt = ctk.CTkTextbox(dlg, font=ctk.CTkFont(family="Consolas", size=12))
        txt_prompt.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 8))
        txt_prompt.insert("1.0", self.prompt_minuta_actual)

        # Botones del prompt
        btns_prompt = ctk.CTkFrame(dlg, fg_color="transparent")
        btns_prompt.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 12))

        def guardar_prompt():
            texto = txt_prompt.get("1.0", "end").strip()
            if not texto:
                messagebox.showwarning("Atención", "El prompt no puede estar vacío.", parent=dlg)
                return
            try:
                _mg_guardar_prompt(os.path.join(os.getcwd(), "prompts", "minuta_default.txt"), texto)
                self.prompt_minuta_actual = texto
                self._log("Prompt de minuta guardado.")
                messagebox.showinfo("Guardado", "Prompt guardado en prompts/minuta_default.txt", parent=dlg)
            except OSError as exc:
                messagebox.showerror("Error", f"No se pudo guardar el prompt:\n{exc}", parent=dlg)

        def restablecer_prompt():
            if not messagebox.askyesno("Restablecer",
                                       "¿Restaurar el prompt por defecto? Se perderán los cambios no guardados.",
                                       parent=dlg):
                return
            predeterminado = _mg_restaurar_prompt_por_defecto()
            txt_prompt.delete("1.0", "end")
            txt_prompt.insert("1.0", predeterminado)
            self.prompt_minuta_actual = predeterminado
            self._log("Prompt de minuta restablecido por defecto.")

        def guardar_version():
            texto = txt_prompt.get("1.0", "end").strip()
            if not texto:
                messagebox.showwarning("Atención", "El prompt no puede estar vacío.", parent=dlg)
                return
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ruta = os.path.join(os.getcwd(), "prompts", f"minuta_version_{ts}.txt")
            try:
                _mg_guardar_prompt(ruta, texto)
                self.prompt_minuta_actual = texto
                self._log(f"Versión de prompt guardada: {ruta}")
                _refrescar_versiones()
                messagebox.showinfo("Guardado", f"Versión guardada: {os.path.basename(ruta)}", parent=dlg)
            except OSError as exc:
                messagebox.showerror("Error", f"No se pudo guardar la versión:\n{exc}", parent=dlg)

        ctk.CTkButton(btns_prompt, text="Guardar prompt", width=130, command=guardar_prompt).grid(
            row=0, column=0, padx=6, pady=6)
        ctk.CTkButton(btns_prompt, text="Restablecer por defecto", width=140,
                      fg_color="#e74c3c", hover_color="#c0392b", command=restablecer_prompt).grid(
            row=0, column=1, padx=6, pady=6)
        ctk.CTkButton(btns_prompt, text="Guardar versión", width=130, command=guardar_version).grid(
            row=0, column=2, padx=6, pady=6)

        # --- Versiones ---
        ctk.CTkLabel(dlg, text="Versiones guardadas:", font=ctk.CTkFont(weight="bold")).grid(
            row=3, column=0, sticky="w", padx=12, pady=(12, 4)
        )
        cmb_versiones = ctk.CTkComboBox(dlg, values=[], state="readonly", width=340)
        cmb_versiones.grid(row=4, column=0, sticky="w", padx=12, pady=(0, 8))

        def _refrescar_versiones_dlg():
            versions_dir = os.path.join(os.getcwd(), "prompts")
            versiones = _mg_listar_versiones(versions_dir)
            versiones = [v for v in versiones if v.startswith("minuta_version_")]
            cmb_versiones.configure(values=versiones)
            if versiones:
                cmb_versiones.set(versiones[0])
            else:
                cmb_versiones.set("")

        def _cargar_version_dlg(nombre_archivo):
            if not nombre_archivo:
                return
            ruta = os.path.join(os.getcwd(), "prompts", nombre_archivo)
            try:
                texto = _mg_cargar_prompt(ruta)
                txt_prompt.delete("1.0", "end")
                txt_prompt.insert("1.0", texto)
                self.prompt_minuta_actual = texto
                self._log(f"Versión de prompt cargada: {nombre_archivo}")
            except OSError as exc:
                messagebox.showerror("Error", f"No se pudo cargar la versión:\n{exc}", parent=dlg)

        cmb_versiones.configure(command=_cargar_version_dlg)
        _refrescar_versiones_dlg()

        # --- Configuración de Ollama ---
        sep = ctk.CTkFrame(dlg, height=2, fg_color="gray")
        sep.grid(row=5, column=0, sticky="ew", padx=12, pady=(16, 8))

        ctk.CTkLabel(dlg, text="Servidor Ollama (local o remoto)", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=6, column=0, sticky="w", padx=12, pady=(6, 6)
        )
        ctk.CTkLabel(dlg, text="\u26a0\ufe0f Esta app NO levanta Ollama. Tú debes tenerlo ya corriendo en tu equipo "
                               "(o en otro host:puerto) y configurar aquí la URL y el modelo.",
                     font=ctk.CTkFont(size=11), text_color="#f39c12").grid(
            row=7, column=0, sticky="w", padx=12, pady=(0, 6)
        )

        ctk.CTkLabel(dlg, text="URL de Ollama:").grid(row=8, column=0, sticky="w", padx=12, pady=6)
        ent_ollama_url = ctk.CTkEntry(dlg, textvariable=self.ollama_url_var, width=340)
        ent_ollama_url.grid(row=8, column=0, sticky="ew", padx=(120, 12), pady=6)

        ctk.CTkLabel(dlg, text="Modelo:").grid(row=9, column=0, sticky="w", padx=12, pady=6)
        ent_ollama_modelo = ctk.CTkEntry(dlg, textvariable=self.ollama_modelo_var, width=200)
        ent_ollama_modelo.grid(row=9, column=0, sticky="ew", padx=(120, 12), pady=6)

        lbl_ollama_status = ctk.CTkLabel(dlg, text="", font=ctk.CTkFont(size=11), text_color="gray")
        lbl_ollama_status.grid(row=10, column=0, sticky="w", padx=12, pady=(2, 6))

        def probar_conexion():
            if self.modo_var.get().lower() != "completo":
                messagebox.showwarning(
                    "Modo Lite",
                    "La configuración de Ollama solo está disponible en modo Completo.\n"
                    "Cambia el modo a 'Completo' desde la pestaña Grabar.",
                    parent=dlg
                )
                return
            url = self.ollama_url_var.get().strip()
            modelo = self.ollama_modelo_var.get().strip()
            if not url or not modelo:
                messagebox.showwarning("Atención", "Ingresa la URL de Ollama y el modelo.", parent=dlg)
                return
            lbl_ollama_status.configure(text="Probando conexión…", text_color="#f39c12")
            dlg.update_idletasks()
            try:
                ok, mensaje = _mg_probar_conexion_ollama(url, modelo, timeout=10)
                if ok:
                    lbl_ollama_status.configure(text=mensaje, text_color="#2ecc71")
                    _guardar_config_ollama_dlg()
                else:
                    lbl_ollama_status.configure(text=mensaje, text_color="#e74c3c")
            except Exception as exc:  # noqa: BLE001
                lbl_ollama_status.configure(text=f"Error: {exc}", text_color="#e74c3c")

        def _guardar_config_ollama_dlg():
            if self.modo_var.get().lower() != "completo":
                messagebox.showwarning(
                    "Modo Lite",
                    "La configuración de Ollama solo está disponible en modo Completo.",
                    parent=dlg
                )
                return
            config = {
                "url_ollama": self.ollama_url_var.get().strip(),
                "modelo": self.ollama_modelo_var.get().strip(),
                "num_ctx": 64768,
                "num_gpu": 25,
            }
            try:
                _mg_guardar_config_ollama(config)
                self._log(f"Configuración de Ollama guardada: {config['url_ollama']} / {config['modelo']}")
            except OSError as exc:
                messagebox.showerror("Error", f"No se pudo guardar la configuración:\n{exc}", parent=dlg)

        ctk.CTkButton(dlg, text="Probar conexión", width=130, command=probar_conexion).grid(
            row=11, column=0, sticky="w", padx=(120, 12), pady=6)

        # --- Botones finales ---
        btns_final = ctk.CTkFrame(dlg, fg_color="transparent")
        btns_final.grid(row=12, column=0, sticky="e", padx=12, pady=(16, 12))
        ctk.CTkButton(btns_final, text="Guardar todo", width=120,
                      command=lambda: (guardar_prompt(), _guardar_config_ollama_dlg(),
                                       dlg.destroy())).grid(row=0, column=0, padx=6, pady=6)
        ctk.CTkButton(btns_final, text="Cerrar", width=100, command=dlg.destroy).grid(
            row=0, column=1, padx=6, pady=6)

    # -------------------- transcripción --------------------
    def _transcribir_archivo(self, ruta, inicio_offset=0, modelo="base", borrar_al_terminar=None):
        """Transcribe un archivo y muestra el resultado con timestamps por segmento."""
        def on_progreso(mensaje):
            self.lbl_trans_status.configure(text=mensaje)

        def formatear_tiempo(segundos):
            h = int(segundos // 3600)
            m = int((segundos % 3600) // 60)
            s = int(segundos % 60)
            return f"{h:02d}:{m:02d}:{s:02d}"

        def on_hecho(texto, segmentos):
            self.transcript_text = texto
            self.txt_transcript.delete("1.0", "end")

            if segmentos:
                lineas = []
                for seg in segmentos:
                    inicio = formatear_tiempo(seg.get("start", 0))
                    texto_seg = seg.get("text", "").strip()
                    if texto_seg:
                        lineas.append(f"[{inicio}] {texto_seg}")
                texto_formateado = "\n".join(lineas)
            else:
                texto_formateado = texto

            self.txt_transcript.insert("1.0", texto_formateado)
            self.btn_iniciar_transcripcion.configure(state="normal")
            self.lbl_trans_status.configure(text="Transcripción lista", text_color="#2ecc71")
            self._log(f"Transcripción terminada: {len(texto)} caracteres.")
            if borrar_al_terminar:
                try:
                    os.remove(borrar_al_terminar)
                except OSError:  # noqa: BLE001
                    pass

        def on_error(exc):
            self.btn_iniciar_transcripcion.configure(state="normal")
            self.lbl_trans_status.configure(text="Error al transcribir", text_color="#e74c3c")
            self._log(f"Error en transcripción: {exc}", warn=True)
            messagebox.showerror("Error al transcribir", str(exc))
            if borrar_al_terminar:
                try:
                    os.remove(borrar_al_terminar)
                except OSError:  # noqa: BLE001
                    pass

        # Reutilizar el transcriber si ya está cargado con el mismo modelo
        # para no recargar el modelo de Whisper en cada transcripción.
        if self.transcriber is None or self.transcriber.model_name != modelo:
            self.transcriber = WhisperTranscriber(model_name=modelo)
        self.btn_iniciar_transcripcion.configure(state="disabled")
        self.lbl_trans_status.configure(text="Transcribiendo…", text_color="#f39c12")
        self._log(f"Iniciando transcripción de '{os.path.basename(ruta)}' con modelo '{modelo}'…")

        # Nota: Whisper transcribe el archivo completo.
        self.transcriber.transcribe(ruta, ruta + ".txt",
                                    on_progress=on_progreso,
                                    on_done=on_hecho,
                                    on_error=on_error)

    # -------------------- UI polling --------------------
    def _poll_ui(self):
        for key, var in self.meter_vars.items():
            src = self.sources.get(key)
            nivel = src.level if src else 0.0
            var.set(nivel)

        for key, tvar in self.time_vars.items():
            src = self.sources.get(key)
            if src and src.is_grabando:
                seg = int(src.duration())
                h, resto = divmod(seg, 3600)
                m, s = divmod(resto, 60)
                tvar.set(f"{h:02d}:{m:02d}:{s:02d}")
            else:
                tvar.set("00:00:00")

        self.after(150, self._poll_ui)

    def formatear_tiempo(self, segundos):
        h = int(segundos // 3600)
        m = int((segundos % 3600) // 60)
        s = int(segundos % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _poll_player(self):
        if self.player.playing:
            pos = self.player.position
            dur = self.player.duration_sec
            if dur > 0:
                self.pb_play.set(min(pos / dur, 1.0))
            else:
                self.pb_play.set(0)
            self.lbl_tiempo_play.configure(text=self.formatear_tiempo(pos))
        else:
            if not self.btn_stop_play.cget("state") == "disabled":
                self.btn_stop_play.configure(state="disabled")
                self.btn_play.configure(state="normal")
                self.lbl_play_status.configure(text="Detenido", text_color="gray")
                self.pb_play.set(0)
            self.lbl_tiempo_play.configure(text="00:00:00")
        self.after(150, self._poll_player)

    def _on_play_progress_click(self, event):
        """Salta a la posición clickeada en la barra de progreso."""
        if not self.player.loaded_file:
            return
        try:
            ancho = self.pb_play.winfo_width()
            if ancho <= 0:
                return
            # Proporción del clic dentro de la barra (0.0 a 1.0)
            x = event.x
            if x < 0:
                x = 0
            elif x > ancho:
                x = ancho
            proporcion = x / ancho
            dur = self.player.duration_sec
            if dur > 0:
                nuevo_tiempo = proporcion * dur
                self.player.set_position(nuevo_tiempo)
                self.lbl_tiempo_play.configure(text=self.formatear_tiempo(nuevo_tiempo))
                self._log(f"Seek a {self.formatear_tiempo(nuevo_tiempo)}")
        except Exception:  # noqa: BLE001
            pass

    def _poll_transcripcion(self):
        if hasattr(self, 'trans_start_time') and self.transcriber.is_transcribing():
            pos = time.time() - self.trans_start_time
            self.lbl_tiempo_trans.configure(text=self.formatear_tiempo(pos))
        else:
            self.lbl_tiempo_trans.configure(text="00:00:00")
        self.after(150, self._poll_transcripcion)

    # -------------------- util --------------------
    def _log(self, texto, warn=False):
        if not hasattr(self, 'txt_log') or self.txt_log is None:
            return
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", f"{datetime.now().strftime('%H:%M:%S')}  {texto}\n")
        self.txt_log.configure(state="disabled")
        self.txt_log.see("end")

    def _on_close(self):
        if self.recording:
            if not messagebox.askokcancel("Salir", "Hay una grabación en curso. ¿Detenerla y salir?"):
                return
            self._stop()
        try:
            self.audio.terminate()
        except Exception:  # noqa: BLE001
            pass
        self.destroy()

    # -------------------- menú: configuración de IA --------------------
    def _abrir_config_ollama(self):
        """Diálogo solo de configuración de IA (URL y modelo)."""
        if self.modo_var.get().lower() != "completo":
            messagebox.showwarning(
                "Modo Lite",
                "La configuración de IA solo está disponible en modo Completo."
            )
            return
        dlg = ctk.CTkToplevel(self)
        dlg.title("Configuración de IA")
        dlg.geometry("500x220")
        dlg.transient(self)
        dlg.grab_set()
        dlg.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(dlg, text="URL de IA:").grid(
            row=0, column=0, sticky="w", padx=12, pady=(16, 6)
        )
        ent_url = ctk.CTkEntry(dlg, textvariable=self.ollama_url_var, width=340)
        ent_url.grid(row=0, column=1, sticky="ew", padx=(12, 12), pady=(16, 6))

        ctk.CTkLabel(dlg, text="Modelo:").grid(row=1, column=0, sticky="w", padx=12, pady=6)
        ent_modelo = ctk.CTkEntry(dlg, textvariable=self.ollama_modelo_var, width=200)
        ent_modelo.grid(row=1, column=1, sticky="ew", padx=(12, 12), pady=6)

        lbl_status = ctk.CTkLabel(dlg, text="", font=ctk.CTkFont(size=11), text_color="gray")
        lbl_status.grid(row=2, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 6))

        def probar():
            url = self.ollama_url_var.get().strip()
            modelo = self.ollama_modelo_var.get().strip()
            if not url or not modelo:
                messagebox.showwarning("Atención", "Ingresa URL y modelo.", parent=dlg)
                return
            lbl_status.configure(text="Probando conexión…", text_color="#f39c12")
            dlg.update_idletasks()
            try:
                ok, mensaje = _mg_probar_conexion_ollama(url, modelo, timeout=10)
                lbl_status.configure(text=mensaje, text_color="#2ecc71" if ok else "#e74c3c")
                if ok:
                    _mg_guardar_config_ollama({
                        "url_ollama": url,
                        "modelo": modelo,
                        "num_ctx": 64768,
                        "num_gpu": 25,
                    })
                    self._log(f"IA configurado: {url} / {modelo}")
            except Exception as exc:  # noqa: BLE001
                lbl_status.configure(text=f"Error: {exc}", text_color="#e74c3c")

        btns = ctk.CTkFrame(dlg, fg_color="transparent")
        btns.grid(row=3, column=0, columnspan=2, sticky="e", padx=12, pady=(16, 12))
        ctk.CTkButton(btns, text="Probar conexión", width=130, command=probar).grid(
            row=0, column=0, padx=6
        )
        ctk.CTkButton(btns, text="Cerrar", width=100, command=dlg.destroy).grid(
            row=0, column=1, padx=6
        )

    # -------------------- menú: editor de prompt --------------------
    def _abrir_editor_prompt(self):
        """Diálogo solo para editar el prompt de minuta."""
        dlg = ctk.CTkToplevel(self)
        dlg.title("Editor de prompt de minuta")
        dlg.geometry("600x450")
        dlg.transient(self)
        dlg.grab_set()
        dlg.grid_columnconfigure(0, weight=1)
        dlg.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(dlg, text="Prompt de la minuta", font=ctk.CTkFont(size=13, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=12, pady=(12, 6)
        )
        ctk.CTkLabel(dlg, text="Se guarda en prompts/minuta_default.txt",
                     font=ctk.CTkFont(size=10), text_color="gray").grid(
            row=0, column=0, sticky="w", padx=12, pady=(26, 0)
        )

        txt_prompt = ctk.CTkTextbox(dlg, font=ctk.CTkFont(family="Consolas", size=11))
        txt_prompt.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 8))
        txt_prompt.insert("1.0", self.prompt_minuta_actual)

        btns = ctk.CTkFrame(dlg, fg_color="transparent")
        btns.grid(row=2, column=0, sticky="e", padx=12, pady=(0, 12))

        def guardar():
            texto = txt_prompt.get("1.0", "end").strip()
            if not texto:
                messagebox.showwarning("Atención", "El prompt no puede estar vacío.", parent=dlg)
                return
            try:
                _mg_guardar_prompt(os.path.join(BASE_DIR, "prompts", "minuta_default.txt"), texto)
                self.prompt_minuta_actual = texto
                self._log("Prompt de minuta guardado.")
                messagebox.showinfo("Guardado", "Prompt guardado.", parent=dlg)
                dlg.destroy()
            except OSError as exc:
                messagebox.showerror("Error", f"No se pudo guardar:\n{exc}", parent=dlg)

        ctk.CTkButton(btns, text="Guardar prompt", width=130, command=guardar).grid(
            row=0, column=0, padx=6
        )
        ctk.CTkButton(btns, text="Cerrar", width=100, command=dlg.destroy).grid(
            row=0, column=1, padx=6
        )

    # -------------------- menú: ver registro --------------------
    def _ver_registro(self):
        """Ventana pequeña para ver el registro de eventos."""
        dlg = ctk.CTkToplevel(self)
        dlg.title("Registro de eventos")
        dlg.geometry("500x300")
        dlg.transient(self)
        dlg.grab_set()
        dlg.grid_columnconfigure(0, weight=1)
        dlg.grid_rowconfigure(0, weight=1)

        txt = ctk.CTkTextbox(dlg, font=ctk.CTkFont(family="Consolas", size=11))
        txt.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        txt.configure(state="normal")
        txt.insert("1.0", self.txt_log.get("1.0", "end"))
        txt.configure(state="disabled")

        ctk.CTkButton(dlg, text="Cerrar", width=100,
                      command=dlg.destroy).grid(row=1, column=0, padx=12, pady=(0, 12))



def main():
    app = MeetingRecorderApp()
    app.mainloop()


if __name__ == "__main__":
    main()
