from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, request, send_from_directory

# Importar carga los modelos una sola vez (el bucle de consola
# de chatbot_prueba.py está bajo __main__, así que no se ejecuta).
from chatbot_prueba import ask_bot

BASE = Path(__file__).parent
app = Flask(__name__, static_folder=None)

# El pipeline de transformers no es seguro para llamadas simultáneas:
# se atiende una pregunta a la vez.
candado = Lock()


@app.get("/")
def inicio():
    return send_from_directory(BASE, "index.html")


@app.post("/api/chat")
def chat():
    datos = request.get_json(silent=True) or {}
    pregunta = (datos.get("pregunta") or "").strip()
    if not pregunta:
        return jsonify(error="Escribe una pregunta."), 400

    try:
        with candado:
            respuesta, fuentes = ask_bot(pregunta)
    except Exception as e:
        app.logger.exception("Error al responder")
        return jsonify(error=f"No se pudo generar la respuesta: {e}"), 500

    return jsonify(respuesta=respuesta, fuentes=fuentes)


if __name__ == "__main__":
    # debug=False: el recargador de Flask cargaría los modelos dos veces.
    app.run(host="127.0.0.1", port=5000, debug=False)
