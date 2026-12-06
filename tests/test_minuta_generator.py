"""
tests/test_minuta_generator.py
-------------------------------
Pruebas para minuta_generator.py (patrón del proyecto Minutas).
"""
import json
import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from minuta_generator import (
    construir_prompt,
    generar_minuta,
    cargar_prompt,
    guardar_prompt,
    listar_versiones,
    restaurar_prompt_por_defecto,
    DEFAULT_PROMPT_TEMPLATE,
)


class TestConstruirPrompt(unittest.TestCase):

    def test_incluye_transcripcion(self):
        texto = "Hola, esto es una prueba de transcripción."
        resultado = construir_prompt(texto)
        self.assertIn(texto, resultado)
        self.assertIn("TRANSCRIPCIÓN:", resultado)

    def test_usa_prompt_por_defecto_si_no_se_proporciona(self):
        texto = "texto de prueba"
        resultado = construir_prompt(texto)
        # El resultado debe empezar con el inicio del template por defecto
        self.assertTrue(resultado.startswith(DEFAULT_PROMPT_TEMPLATE.split("{transcripcion}")[0]))
        # Y debe contener el texto insertado
        self.assertIn(texto, resultado)
        # Y no debe quedar el marcador sin reemplazar
        self.assertNotIn("{transcripcion}", resultado)

    def test_usa_prompt_personalizado_si_se_proporciona(self):
        texto = "texto de prueba"
        prompt_personalizado = "PROMPT PERSONALIZADO: {texto}"
        resultado = construir_prompt(texto, prompt_template=prompt_personalizado)
        self.assertIn("PROMPT PERSONALIZADO:", resultado)

    def test_reemplaza_marcador_transcripcion_si_existe(self):
        texto = "texto real de la reunión"
        template = "Cabecera del prompt.\n\n{transcripcion}\n\nPie de página."
        resultado = construir_prompt(texto, prompt_template=template)
        self.assertIn("Cabecera del prompt.", resultado)
        self.assertIn("texto real de la reunión", resultado)
        self.assertIn("Pie de página.", resultado)
        self.assertNotIn("{transcripcion}", resultado)

    def test_prompt_default_tiene_marcador_transcripcion(self):
        """El prompt por defecto debe contener {transcripcion} para ser reemplazado."""
        self.assertIn("{transcripcion}", DEFAULT_PROMPT_TEMPLATE)

    def test_construir_prompt_default_reemplaza_transcripcion(self):
        texto = "reunión de equipo del lunes"
        resultado = construir_prompt(texto)  # usa DEFAULT_PROMPT_TEMPLATE
        self.assertIn("reunión de equipo del lunes", resultado)
        self.assertNotIn("{transcripcion}", resultado)
        # No debe duplicar la sección TRANSCRIPCIÓN
        self.assertEqual(resultado.count("TRANSCRIPCIÓN:"), 1)


class TestGenerarMinuta(unittest.TestCase):

    @patch("minuta_generator.urllib.request.urlopen")
    def test_devuelve_minuta_de_ollama(self, mock_urlopen):
        mock_respuesta = MagicMock()
        mock_respuesta.read.return_value = json.dumps(
            {"response": "# MINUTA DE REUNIÓN\n\n## 1. Objetivo\n\nPrueba"}
        ).encode("utf-8")
        mock_urlopen.return_value.__enter__.return_value = mock_respuesta

        resultado = generar_minuta("texto de transcripción", "prompt de prueba")

        self.assertEqual(resultado, "# MINUTA DE REUNIÓN\n\n## 1. Objetivo\n\nPrueba")
        # Verificar que se llamó a urlopen con una Request POST
        self.assertTrue(mock_urlopen.called)
        args, _ = mock_urlopen.call_args
        solicitud = args[0]
        self.assertEqual(solicitud.method, "POST")
        self.assertIn("localhost:11434/api/generate", solicitud.full_url)

    @patch("minuta_generator.urllib.request.urlopen")
    def test_lanza_error_si_ollama_no_devuelve_contenido(self, mock_urlopen):
        mock_respuesta = MagicMock()
        mock_respuesta.read.return_value = json.dumps({"response": ""}).encode("utf-8")
        mock_urlopen.return_value.__enter__.return_value = mock_respuesta

        with self.assertRaises(RuntimeError):
            generar_minuta("texto", "prompt")


class TestUtilidadesPrompt(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.ruta_prompt = os.path.join(self.tmpdir, "minuta_default.txt")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_guardar_y_cargar_prompt(self):
        contenido = "Prompt de prueba para minuta."
        guardar_prompt(self.ruta_prompt, contenido)
        cargado = cargar_prompt(self.ruta_prompt)
        self.assertEqual(cargado, contenido)

    def test_listar_versiones_vacio_si_no_existe_directorio(self):
        versiones = listar_versiones(os.path.join(self.tmpdir, "no_existe"))
        self.assertEqual(versiones, [])

    def test_listar_versiones_retorna_archivos(self):
        # Crear algunos archivos de versión
        with open(os.path.join(self.tmpdir, "v1.txt"), "w") as f:
            f.write("version 1")
        with open(os.path.join(self.tmpdir, "v2.txt"), "w") as f:
            f.write("version 2")
        versiones = listar_versiones(self.tmpdir)
        self.assertEqual(len(versiones), 2)
        self.assertIn("v1.txt", versiones)
        self.assertIn("v2.txt", versiones)

    def test_restaurar_prompt_por_defecto_no_vacio(self):
        prompt = restaurar_prompt_por_defecto()
        self.assertIn("MINUTA DE REUNIÓN", prompt)
        self.assertIn("No inventes información", prompt)


class TestConfigOllama(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.config_ruta = os.path.join(self.tmpdir, "config.json")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_guardar_y_cargar_config(self):
        config = {"url_ollama": "http://servidor:11434/api/generate", "modelo": "llama3:8b"}
        # Parchear CONFIG_FILE para usar ruta temporal
        import minuta_generator as mg
        mg.CONFIG_FILE = self.config_ruta
        mg.guardar_config_ollama(config)
        cargado = mg.cargar_config_ollama()
        self.assertEqual(cargado["url_ollama"], config["url_ollama"])
        self.assertEqual(cargado["modelo"], config["modelo"])

    def test_cargar_config_devuelve_defaults_si_no_existe_archivo(self):
        import minuta_generator as mg
        mg.CONFIG_FILE = os.path.join(self.tmpdir, "no_existe.json")
        config = mg.cargar_config_ollama()
        self.assertEqual(config["url_ollama"], "http://localhost:11434/api/generate")
        self.assertEqual(config["modelo"], "qwen3.5:4b")


if __name__ == "__main__":
    unittest.main()
