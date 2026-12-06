# Política de Seguridad

## Versiones soportadas

| Versión | Soportada |
|---------|-----------|
| 1.0.x   | ✅        |

## Reportar una vulnerabilidad

Si descubres un problema de seguridad en este proyecto, por favor no lo publiques públicamente. Envía un reporte privado a rbejerano describiendo:

- Qué tipo de vulnerabilidad es.
- Cómo se puede reproducir (pasos detallados).
- Qué impacto tiene.
- Qué versión del proyecto afecta.

Te responderemos lo antes posible para coordinar la solución y el anuncio.

## Consideraciones de seguridad del proyecto

- **Whisper es local:** el modelo de transcripción se descarga y ejecuta en tu propio equipo. No se envía audio ni texto a servidores externos de OpenAI.
- **Ollama es local:** la generación de minutas se conecta a tu propia instancia de Ollama (por defecto `http://localhost:11434`). Puedes configurar una URL remota, pero es bajo tu responsabilidad.
- **ffmpeg:** se usa para extraer audio de video. Debe estar instalado en tu sistema y disponible en el PATH. El proyecto no incluye ni distribuye ffmpeg.
- **Audio del sistema (loopback):** solo disponible en Windows mediante `pyaudiowpatch`. macOS y Linux no están soportados aún para captura de audio del sistema.

## Archivos sensibles que no se suben al repositorio

El archivo `.gitignore` excluye del control de versiones:

- Carpeta `grabaciones/` (archivos de audio de prueba).
- Archivos `.wav` y `.txt` generados por la aplicación.
- Archivos de entorno `.env`.
- Logs `*.log`.
