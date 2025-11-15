# --- Filename: app/main.py ---
# Unified Flask app for SLCI Chatbot (serves frontend + backend)

import os
import logging
from flask import Flask, send_from_directory, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# 🧠 Import backend LLM workflow + classes
from api import workflow, HumanMessage

# -------------------------------
# Setup
# -------------------------------
load_dotenv()
app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

logging.basicConfig(
    level=logging.INFO,
    format="🔹 [%(asctime)s] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S"
)

# -------------------------------
# Serve Frontend
# -------------------------------
@app.route("/")
def serve_index():
    return send_from_directory("../frontend", "index.html")

@app.route("/<path:path>")
def serve_static_files(path):
    frontend_folder = os.path.join(os.path.dirname(__file__), "../frontend")
    if os.path.exists(os.path.join(frontend_folder, path)):
        return send_from_directory(frontend_folder, path)
    else:
        return "404 Not Found", 404

# -------------------------------
# Chat API Endpoint (merged)
# -------------------------------
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.json or {}
        user_message = data.get("message")
        session_id = data.get("session_id")

        if not user_message or not session_id:
            return jsonify({"error": "Missing 'message' or 'session_id'"}), 400

        config = {"configurable": {"thread_id": session_id}}
        state = {"messages": [HumanMessage(content=user_message)], "context": "", "intent": ""}

        result = workflow.invoke(state, config=config)
        ai_reply = result["messages"][-1].content

        return jsonify({"reply": ai_reply})

    except Exception as e:
        logging.error(f"Chat endpoint failed: {e}")
        return jsonify({"error": str(e)}), 500


# -------------------------------
# Run Server
# -------------------------------
if __name__ == "__main__":
    print("🚀 Starting SLCI Chatbot at http://127.0.0.1:5500 ...")
    app.run(host="0.0.0.0", port=5500, debug=False)
