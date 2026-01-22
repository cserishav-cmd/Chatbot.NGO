import os
from flask import Flask, render_template, request, jsonify
from source.prompt import rag_chain, brain2_active

app = Flask(__name__)

# RAG Chain is already initialized in source.prompt
# Startup Validation
import sys

def check_startup():
    print("\n" + "="*50)
    print("      AIM Foundation Bot - Startup Diagnostics")
    print("="*50 + "\n")

    # 1. Check Environment Variables
    api_key = os.getenv("GEMINI_API_KEY")
    web_url = os.getenv("WEB_URL")
    user_agent = os.getenv("USER_AGENT")
    
    print(f"[{'OK' if api_key else 'FAIL'}] GEMINI_API_KEY: {'Loaded' if api_key else 'MISSING'}")
    print(f"[{'OK' if web_url else 'WARN'}] WEB_URL: {web_url if web_url else 'Not Set (Secondary Brain Disabled)'}")
    print(f"[{'OK' if user_agent else 'WARN'}] USER_AGENT: {user_agent if user_agent else 'Not Set (Default User-Agent used)'}")
    print("-" * 30)

    # 2. Check Files
    base_dir = os.path.dirname(os.path.abspath(__file__))
    faiss_path = os.path.join(base_dir, "faiss_index")
    index_file = os.path.join(faiss_path, "index.faiss")
    pkl_file = os.path.join(faiss_path, "index.pkl")

    print(f"[{'OK' if os.path.exists(index_file) else 'FAIL'}] FAISS Index File: {index_file}")
    print(f"[{'OK' if os.path.exists(pkl_file) else 'FAIL'}] FAISS Pickle File: {pkl_file}")
    print("-" * 30)

    # 3. Check Brains
    print(f"[{'OK' if rag_chain else 'FAIL'}] RAG Chain: {'Ready' if rag_chain else 'Failed to Initialize'}")
    print(f"[{'OK' if brain2_active else 'INFO'}] Secondary Brain: {'Active' if brain2_active else 'Inactive (Web content not loaded)'}")
    
    print("\n" + "="*50 + "\n")

check_startup()


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        "main_brain_static": "Active",
        "secondary_brain_web": "Active" if brain2_active else "Inactive",
        "rag_chain_loaded": rag_chain is not None
    })

@app.route('/query', methods=['POST'])
def query():
    if not rag_chain:
        return jsonify({"error": "Knowledge base not loaded."}), 500

    data = request.json
    user_input = data.get('query')

    if not user_input:
        return jsonify({"error": "No query provided"}), 400

    import time
    max_retries = 3
    retry_delay = 5  # Start with 5 seconds

    for attempt in range(max_retries):
        try:
            response = rag_chain.invoke(user_input)
            return jsonify({"answer": response})
        except Exception as e:
            error_msg = str(e)
            print(f"Query Error (Attempt {attempt + 1}/{max_retries}): {error_msg}")
            
            if "RESOURCE_EXHAUSTED" in error_msg or "429" in error_msg:
                if attempt < max_retries - 1:
                    print(f"Rate limit hit. Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                    continue
                else:
                    return jsonify({
                        "error": "Simulated 'High Traffic'. Please wait 30s and try again! \u23F3",
                        "details": error_msg
                    }), 429
            else:
                 # Ensure we don't retry on other errors
                 return jsonify({"error": error_msg}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
