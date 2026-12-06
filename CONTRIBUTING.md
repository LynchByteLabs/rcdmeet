# Contribuir a Grabadora de Reuniones - Voz

Gracias por tu interés en contribuir a este proyecto. Cualquier ayuda es bienvenida:
reportar errores, sugerir mejoras, traducir documentación o escribir código.

## Cómo empezar

1. Haz un fork del repositorio.
2. Crea una rama para tu cambio: `git checkout -b mi-mejora`.
3. Realiza tus cambios y haz commit: `git commit -m "Describe tu cambio"`.
4. Sube tu rama: `git push origin mi-mejora`.
5. Abre un Pull Request describiendo qué cambiaste y por qué.

## Estructura del proyecto

```
grabadora-reuniones/
├── grabadora_reuniones.py   # Ventana principal y lógica de grabación
├── audio_backend.py         # Abstracción de captura de audio
├── whisper_transcriber.py   # Transcripción local con Whisper
├── video_audio.py           # Extracción de audio de video (ffmpeg)
├── minuta_generator.py      # Generación de minutas con Ollama
├── system_requirements.py   # Detección de hardware y recomendación de modelo
├── tests/                   # Pruebas unitarias
├── prompts/                 # Prompts y configuración de Ollama
├── requirements.txt         # Dependencias de Python
├── LICENSE                  # Licencia MIT
└── README.md                # Documentación de usuario
```

## Reglas de estilo

- El código está en Python 3.10+.
- Los nombres de variables, funciones y comentarios están en español.
- Usa docstrings en cada función y clase.
- Envuelve excepciones con `# noqa: BLE001` solo cuando sea intencional capturar `Exception`.
- No envíes audio ni texto a servidores externos: todo el procesamiento debe ser local.

## Pruebas

Antes de enviar un Pull Request, ejecuta las pruebas existentes:

```bash
python -m unittest tests.test_minuta_generator -v
```

Si agregas funcionalidad nueva, incluye pruebas que la cubran.

## Problemas y sugerencias

Usa la pestaña "Issues" de GitHub para reportar errores o proponer mejoras. Sé lo más específico posible: qué esperabas, qué ocurrió, qué versión de Python y sistema operativo usas.

## Licencia

Este proyecto está bajo la licencia MIT. Al contribuir, aceptas que tus contribuciones se distribuyan bajo los mismos términos.
