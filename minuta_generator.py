"""
minuta_generator.py
-------------------
Generación de minutas a partir de una transcripción, usando el mismo prompt
del proyecto Minutas (Scripts/minuta.py) y una API local de Ollama.

Todas las funciones son puras o de red local; no se envía información a
servidores externos salvo la propia instancia local de Ollama.
"""

import json
import os
import urllib.request
import urllib.error
from pathlib import Path


# ============================================================
# PROMPT POR DEFECTO (mismo que Scripts/minuta.py del proyecto Minutas)
# ============================================================

DEFAULT_PROMPT_TEMPLATE = """Eres un asistente especializado en elaborar minutas profesionales
de reuniones empresariales.

A partir de la siguiente transcripción, genera una minuta clara,
precisa y profesional.

IMPORTANTE:

- No inventes información.
- Si un dato no aparece en la transcripción, no lo supongas.
- Mantén los nombres, sistemas, empresas y términos técnicos tal
  como aparecen o corrige únicamente errores evidentes de
  transcripción.
- Distingue entre temas discutidos, decisiones y pendientes.
- Identifica responsables solamente cuando la transcripción
  permita hacerlo.
- Si no existe una fecha límite explícita, no inventes una.
- El resultado debe ser en español.
- No incluyas comentarios sobre que eres una IA.
- No incluyas un análisis de la transcripción.
- Entrega directamente la minuta.

Utiliza esta estructura:

# MINUTA DE REUNIÓN

## 1. Objetivo de la reunión

## 2. Participantes

## 3. Temas tratados

## 4. Decisiones y acuerdos

## 5. Pendientes

| Pendiente | Responsable | Fecha límite |
|---|---|---|
| | | |

## 6. Próximos pasos

## 7. Observaciones

TRANSCRIPCIÓN:

{transcripcion}
"""


# ============================================================
# CONSTRUCCIÓN DEL PROMPT
# ============================================================

def construir_prompt(transcripcion: str, prompt_template: str = None) -> str:
    """Construye el prompt completo insertando la transcripción.

    Si el template contiene el marcador {transcripcion} se reemplaza;
    de lo contrario se agrega una sección TRANSCRIPCIÓN al final.

    Si prompt_template es None se usa DEFAULT_PROMPT_TEMPLATE.
    """
    if prompt_template is None:
        prompt_template = DEFAULT_PROMPT_TEMPLATE

    if "{transcripcion}" in prompt_template:
        return prompt_template.replace("{transcripcion}", transcripcion)

    return prompt_template.rstrip() + "\n\nTRANSCRIPCIÓN:\n" + transcripcion


# ============================================================
# GENERACIÓN DE MINUTA CON OLLAMA
# ============================================================

def generar_minuta(
    texto: str,
    prompt: str,
    modelo: str = "qwen3.5:4b",
    url_ollama: str = "http://localhost:11434/api/generate",
    num_ctx: int = 64768,
    num_gpu: int = 25,
    timeout: int = 3600,
) -> str:
    """Envía la transcripción a la API local de Ollama y devuelve la minuta.

    Argumentos:
        texto: el texto transcrito (ya insertado en el prompt por el llamador,
               o el prompt puede incluirlo directamente).
        prompt: el prompt completo (incluyendo la transcripción).
        modelo: nombre del modelo en Ollama.
        url_ollama: endpoint de la API de Ollama.
        num_ctx: ventana de contexto.
        num_gpu: capas en GPU.
        timeout: segundos de espera.

    Retorna:
        El texto de la minuta generada por Ollama.

    Lanza:
        RuntimeError si Ollama no devuelve contenido.
        urllib.error.URLError si no se puede conectar con Ollama.
    """
    payload = json.dumps({
        "model": modelo,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": num_ctx,
            "num_gpu": num_gpu,
        }
    }).encode("utf-8")

    solicitud = urllib.request.Request(
        url_ollama,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(solicitud, timeout=timeout) as respuesta:
        resultado_ollama = json.loads(respuesta.read().decode("utf-8"))

    minuta = resultado_ollama.get("response", "")

    if not minuta.strip():
        raise RuntimeError("Ollama no devolvió contenido.")

    return minuta.strip()


# ============================================================
# UTILIDADES DE PROMPT (cargar, guardar, versiones, restablecer)
# ============================================================

def cargar_prompt(ruta: str) -> str:
    """Carga el contenido de un archivo de prompt."""
    with open(ruta, "r", encoding="utf-8") as f:
        return f.read()


def guardar_prompt(ruta: str, texto: str) -> None:
    """Guarda el texto de un prompt en un archivo."""
    carpeta = os.path.dirname(ruta)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(texto)


def listar_versiones(directorio: str) -> list:
    """Lista los archivos de versión de prompt en un directorio."""
    p = Path(directorio)
    if not p.exists():
        return []
    return sorted([f.name for f in p.iterdir() if f.is_file()])


def restaurar_prompt_por_defecto() -> str:
    """Devuelve el prompt por defecto embebido en este módulo."""
    return DEFAULT_PROMPT_TEMPLATE


# ============================================================
# CONFIGURACIÓN DE OLLAMA (servidor local o remoto)
# ============================================================

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "config.json")

CONFIG_DEFAULTS = {
    "url_ollama": "http://localhost:11434/api/generate",
    "modelo": "qwen3.5:4b",
    "num_ctx": 64768,
    "num_gpu": 25,
}


def cargar_config_ollama() -> dict:
    """Carga la configuración de Ollama desde config.json."""
    if not os.path.exists(CONFIG_FILE):
        return dict(CONFIG_DEFAULTS)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
        # Asegurar claves por defecto
        resultado = dict(CONFIG_DEFAULTS)
        resultado.update(config)
        return resultado
    except (OSError, json.JSONDecodeError):  # noqa: BLE001
        return dict(CONFIG_DEFAULTS)


def guardar_config_ollama(config: dict) -> None:
    """Guarda la configuración de Ollama en config.json."""
    carpeta = os.path.dirname(CONFIG_FILE)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def _es_url_segura(url: str) -> bool:
    """Devuelve True si la URL apunta a localhost o una IP privada (IPv4/IPv6).

    Evita enviar peticiones a dominios públicos por error o configuración
    maliciosa del archivo config.json.
    """
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url)
    except Exception:  # noqa: BLE001
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = parsed.hostname or ""
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    # Rangos privados IPv4: 10.x.x.x, 172.16.x.x-172.31.x.x, 192.168.x.x
    partes = host.split(".")
    if len(partes) == 4 and all(p.isdigit() for p in partes):
        try:
            n0, n1 = int(partes[0]), int(partes[1])
        except ValueError:
            return False
        if n0 == 10:
            return True
        if n0 == 172 and 16 <= n1 <= 31:
            return True
        if n0 == 192 and n1 == 168:
            return True
    return False


def probar_conexion_ollama(url_ollama: str, modelo: str, timeout: int = 10) -> tuple:
    """Prueba si el servidor Ollama responde y tiene el modelo disponible.

    Retorna (ok: bool, mensaje: str).
    """
    import urllib.error

    if not _es_url_segura(url_ollama):
        return False, (
            f"URL de Ollama no segura: '{url_ollama}'. "
            "Solo se permiten direcciones localhost o IPs privadas (10.x, 172.16-31.x, 192.168.x)."
        )

    # Probar endpoint /api/tags para ver si el servidor responde
    url_base = url_ollama.rsplit("/api/generate", 1)[0] if "/api/generate" in url_ollama else url_ollama
    url_tags = url_base.rstrip("/") + "/api/tags"

    try:
        solicitud = urllib.request.Request(url_tags, method="GET")
        with urllib.request.urlopen(solicitud, timeout=timeout) as respuesta:
            datos = json.loads(respuesta.read().decode("utf-8"))
        modelos = [m.get("name", "") for m in datos.get("models", [])]
        if modelo in modelos or any(modelo in m for m in modelos):
            return True, f"Ollama responde. Modelo '{modelo}' disponible."
        else:
            lista = ", ".join(modelos) if modelos else "(ninguno)"
            return False, f"Ollama responde, pero el modelo '{modelo}' no está cargado. Modelos: {lista}"
    except urllib.error.URLError as exc:
        return False, f"No se pudo conectar con Ollama en {url_base}: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        return False, f"Error probando Ollama: {exc}"
