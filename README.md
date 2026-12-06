# Grabadora de Reuniones - Voz

Programa de escritorio en Python para grabar reuniones de Teams, Zoom y otras plataformas.
Graba solo audio (sin video), por separado o mezclado en un solo archivo.

## Características

- Graba el **audio del computadora** (loopback/WASAPI en Windows): lo que suenan los demás participantes.
- Graba el **micrófono**: tu voz.
- Los dos canales se pueden guardar en **archivos separados** o en **un solo archivo mezclado**.
- Barras de nivel y cronómetro en vivo para saber si se está grabando.
- Botón de **pausa** y **reanudar** sin perder el archivo.
- Reproductor integrado para escuchar las grabaciones terminadas.
- Registro de eventos con opción de restablecerlo.

## Requisitos

- Python 3.10 o superior
- Windows (solo por ahora; macOS y Linux se agregan más adelante)

## Instalación

```bash
git clone https://github.com/tu-usuario/grabadora-reuniones.git
cd grabadora-reuniones
python -m pip install -r requirements.txt
python grabadora_reuniones.py
```

## Uso

1. Ejecuta `python grabadora_reuniones.py`.
2. Elige la carpeta de salida y un prefijo para los archivos.
3. Selecciona el micrófono y el dispositivo de sistema/loopback (por ejemplo: `Altavoces (Realtek) [Loopback]`).
4. Elige si quieres archivos separados o un solo archivo mezclado.
5. Pulsa **Iniciar grabación**. Verás los niveles de audio y el cronómetro moverse en vivo.
6. Puedes pulsar **Pausar** para detener momentáneamente y **Reanudar** para continuar.
7. Pulsa **Detener** para guardar. Si elegiste "un solo archivo", se genera únicamente el mezclado y se borran los archivos temporales.
8. En la sección inferior puedes seleccionar y reproducir cualquiera de las grabaciones guardadas (una a la vez).

### Reproductor (pestaña Reproducir)

- **Barra de progreso clickeable:** haz clic en cualquier punto para saltar a ese momento del audio.
- **Información del archivo:** al cargar una grabación se muestra su tamaño (MB) y duración total.

## Modos de uso

La aplicación tiene dos modos, que eliges con el selector **"Modo de uso"** en la pestaña Grabar:

### Modo Lite (solo grabar y transcribir)

Ideal si quieres algo simple y privado.

- Graba el audio del sistema y el micrófono (por separado o mezclado).
- Transcribe lo grabado con Whisper (todo local, nada se envía a internet).
- Te da el texto transcrito para que lo copies y uses con cualquier IA o herramienta que prefieras.
- **No usa Ollama ni genera minutas automáticamente.**

### Modo Completo (grabar, transcribir y crear minuta/resumen)

Incluye todo lo del modo Lite, más:

- Genera una **minuta** (estructurada) o un **resumen** (directo) automático de la reunión.
- Usa un **servicio de IA** para generar la minuta o resumen. Por defecto está preparado para **Ollama** (local en tu equipo o servidor remoto).
- Incluye prompts predeterminados que puedes editar para adaptar la minuta o resumen a tu estilo.
- Antes de usarlo, debes tener un servicio de IA configurado y indicar su URL y modelo en la app (Herramientas → IA para Minuta/Resumen).

**Sobre Ollama:** Ollama es un programa que instalas en tu computadora para correr modelos de IA localmente. La aplicación está probada con Ollama, pero puedes usar cualquier servicio compatible que acepte peticiones HTTP a una URL (local o cloud).

**Pasos para usar Ollama:**
1. Instala Ollama desde https://ollama.com
2. Descarga el modelo que quieras usar (por ejemplo: `qwen3.5:4b`, `llama3:8b`, etc.)
3. Configura la URL y el modelo en la app (Herramientas → IA para Minuta/Resumen)

Si no tienes Ollama corriendo, la generación de minutas/resúmenes fallará con error de conexión, pero todo lo demás (grabación y transcripción con Whisper local) seguirá funcionando normalmente.

**Recomendación:** empieza en modo Lite. Si necesitas minutas o resúmenes automáticos, pasa a modo Completo y configura tu servicio de IA.

## Estructura del proyecto

```
grabadora-reuniones/
├── grabadora_reuniones.py   # Ventana principal y lógica de grabación
├── audio_backend.py         # Abstracción de captura de audio (multiplataforma)
├── requirements.txt         # Dependencias de Python
├── LICENSE                  # Licencia MIT
├── .gitignore               # Archivos que no suben a Git
└── grabaciones/             # Carpeta donde se guardan los WAV (no se sube)
```

## Multiplataforma

La captura de audio está aislada en `audio_backend.py`. Por ahora solo hay implementación para Windows (`pyaudiowpatch` con loopback WASAPI). Para agregar macOS o Linux, solo hay que crear una nueva clase que herede de `AudioCapture` y agregarla en `create_capture()`, sin tocar el resto del programa.

## Transcripción y alcance

El proyecto tiene alcance limitado a **grabar y transcribir**:

- **Whisper es local**: el modelo se descarga una vez en tu computadora y todo el procesamiento ocurre ahí. No se envía audio ni texto a ningún servidor externo.
- La transcripción es opcional. El usuario decide qué hacer con el texto.
- En **modo Completo**, la aplicación puede enviar la transcripción a un servicio de IA para generar una minuta o resumen. Tú controlas la URL y el modelo del servicio.
- En **modo Lite**, no se usa ningún servicio de IA: solo grabas y transcribes.

**⚠️ Importante sobre la IA para minutas/resúmenes:** Esta aplicación **no levanta ni instala ningún servicio de IA**. Solo se conecta a un servicio que **debes tener ya corriendo** (localmente o en la nube). Tú eres responsable de:
1. Tener un servicio de IA disponible (por ejemplo Ollama local, o cualquier servicio cloud compatible).
2. Descargar el modelo que quieras usar en ese servicio.
3. Configurar la URL y el modelo en la app (Herramientas → IA para Minuta/Resumen).

La aplicación está **probada con Ollama** (https://ollama.com), que puedes instalar localmente en tu equipo. Si el servicio de IA no está corriendo, la generación de minutas/resúmenes fallará con error de conexión, pero todo lo demás (grabación y transcripción con Whisper local) seguirá funcionando normalmente.

**Aviso importante:** recuerda apagar las notificaciones de tu computadora antes de grabar, para que no queden capturadas en el audio.

## Requisitos de hardware y modelos Whisper

La aplicación detecta automáticamente las características de tu equipo (SO, CPU, RAM, GPU, espacio en disco) y te recomienda el modelo de Whisper más adecuado para que la aplicación no se congele:

| Modelo | RAM mínima | GPU recomendada | Espacio en disco |
|--------|------------|-----------------|------------------|
| tiny | 2 GB | No | ~100 MB |
| base | 4 GB | No | ~500 MB |
| small | 4 GB | Sí | ~500 MB |
| medium | 8 GB | Sí | ~1,5 GB |
| large | 16 GB | Sí | ~3 GB |

Si seleccionas un modelo demasiado pesado para tu equipo, la aplicación mostrará una advertencia en rojo. Puedes usarlo igual, pero el equipo podría volverse lento durante la transcripción.

**WhisperX:** requiere GPU NVIDIA con CUDA y 8 GB+ de RAM. Si tu equipo no cumple, no estará disponible. WhisperX permite saber quién habla cada segmento (diarización), pero es opcional y no está incluido en esta versión.

## Transcripción de videos

La aplicación puede extraer el audio de archivos de video (.mp4, .avi, .mov, .mkv, etc.) y transcribirlo:

- En la pestaña **Transcripción**, pulsa **"Seleccionar archivo (video/audio)…"**
- Elige un archivo de video
- La aplicación extraerá el audio automáticamente usando ffmpeg y luego lo transcribirá

**Requisito:** necesitas tener **ffmpeg** instalado en tu sistema y disponible en el PATH. Descárgalo desde https://ffmpeg.org/download.html

Sin ffmpeg no se puede extraer audio de videos, pero sí se puede transcribir grabaciones WAV hechas con la propia aplicación.

## Licencia

MIT. Puedes usarlo, modificarlo y regalarlo libremente.

## Autor

rbejerano
