from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import json
import os
from groq import Groq
from dotenv import load_dotenv
import logging

app = Flask(__name__, static_folder="static", template_folder=".")
CORS(app)

logging.basicConfig(level=logging.DEBUG)
load_dotenv()

try:
    with open("data.json", "r", encoding="utf-8") as f:
        knowledge_base = json.load(f)
except FileNotFoundError:
    knowledge_base = []
    logging.error("data.json not found, using empty knowledge base")
except json.JSONDecodeError:
    knowledge_base = []
    logging.error("Invalid JSON in data.json, using empty knowledge base")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY environment variable not set")
client = Groq(api_key=api_key)

@app.route("/")
def index():
    return render_template("port.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("question")
    if not user_input:
        return jsonify({"response": "No question provided."}), 400

    # Handle missing 'content' key with a default empty string
    context = "\n".join([f"{entry['category']}: {entry.get('subcategory', '')} - {entry.get('content', '')}" for entry in knowledge_base])
    logging.debug(f"Received question: {user_input}, Context length: {len(context)}")

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a chatbot that answers questions about this person's CV and portfolio and the name of the person is Muhammad Immad Ahmed Khan, refer him as Immad. if some one wants to contact immad all contact info is at the bottom of his portfolio"},
                {"role": "system", "content": f"Here is the knowledge base:\n{context}"},
                {"role": "user", "content": user_input}
            ]
        )
        response_text = completion.choices[0].message.content
        logging.debug(f"Response from Groq: {response_text}")
    except Exception as e:
        logging.error(f"Error in Groq API call: {str(e)}")
        return jsonify({"response": f"Error: {str(e)}"}), 500

    return jsonify({"response": response_text})

if __name__ == "__main__":
    app.run(debug=True)