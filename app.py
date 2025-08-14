import os
import json
import sqlite3
import pickle
import re
import pandas as pd
from uuid import uuid4
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory, redirect, url_for, session, flash
from flask_cors import CORS
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm
import google.generativeai as genai
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
import spacy

# Load spaCy model (install: python -m spacy download en_core_web_sm)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("⚠ spaCy model not found. Install with: python -m spacy download en_core_web_sm")
    nlp = None

# Load environment variables
load_dotenv()

# Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_REGION = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("❌ Missing PINECONE_API_KEY in .env file.")
if not GOOGLE_API_KEY:
    raise ValueError("❌ Missing GOOGLE_API_KEY in .env file.")

# Flask app setup
app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = 'sprl-temp-key-123'  # Simple temporary key
CORS(app)

# Gemini Setup
genai.configure(api_key=GOOGLE_API_KEY)
GEMINI_MODEL_NAME = "models/gemini-2.0-flash-exp"

# Pinecone Setup
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "travel-records-index"

# Initialize embedding model
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Global variables
MAX_STORED_MESSAGES = 50

def load_users_from_excel(excel_path="data/users.xlsx"):
    """Load users from Excel file"""
    try:
        if not os.path.exists(excel_path):
            print(f"⚠ Excel file not found: {excel_path}")
            return {}
        
        df = pd.read_excel(excel_path)
        users = {}
        
        # Assuming Excel has columns: email, password, name, department
        for _, row in df.iterrows():
            email = str(row.get('email', '')).lower().strip()
            password = str(row.get('password', '')).strip()
            name = str(row.get('name', '')).strip()
            department = str(row.get('department', '')).strip()
            
            if email and password:  # Only add if both email and password exist
                users[email] = {
                    'password': password,
                    'name': name,
                    'department': department
                }
        
        print(f"✅ Loaded {len(users)} users from Excel file")
        return users
        
    except Exception as e:
        print(f"❌ Error loading users from Excel: {e}")
        return {}


# ==================== DATABASE FUNCTIONS ====================


# Fixed init_db function
def init_db():
    """Initialize SQLite database"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    
    # User tokens table
    c.execute("""CREATE TABLE IF NOT EXISTS user_tokens (
        user_id TEXT PRIMARY KEY, 
        token_limit INT, 
        token_used INT, 
        token_remaining INT
    )""")
    
    # Chat history table
    c.execute("""CREATE TABLE IF NOT EXISTS chat_history (
        user_id TEXT, 
        question TEXT, 
        answer TEXT, 
        timestamp TEXT,
        input_tokens INT,
        output_tokens INT
    )""")
    
    # Feedback table
    c.execute("""CREATE TABLE IF NOT EXISTS feedback (
        user_id TEXT,
        original_query TEXT,
        original_response TEXT,
        corrected_answer TEXT
    )""")
    
    # User context table
    c.execute("""CREATE TABLE IF NOT EXISTS user_context (
        user_id TEXT PRIMARY KEY, 
        last_person TEXT
    )""")
    
    # Users table (for logging purposes - optional)
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        email TEXT PRIMARY KEY,
        password TEXT NOT NULL,
        name TEXT NOT NULL,
        department TEXT,
        last_login TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""")
    
    # Remove the hardcoded users insertion part
    # No longer inserting default users here
    
    conn.commit()
    conn.close()
    
    
def get_user_tokens(user_id):
    """Get user token information"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT token_limit, token_used, token_remaining FROM user_tokens WHERE user_id = ?", (user_id,))
    row = c.fetchone()
    
    if not row:
        # Create new user with default tokens
        c.execute("INSERT INTO user_tokens VALUES (?, ?, ?, ?)", (user_id, 10000, 0, 10000))
        conn.commit()
        row = (10000, 0, 10000)
    
    conn.close()
    return row

def update_user_tokens(user_id, tokens_used):
    """Update user token usage"""
    token_limit, used, remaining = get_user_tokens(user_id)
    new_used = used + tokens_used
    new_remaining = max(0, remaining - tokens_used)
    
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("UPDATE user_tokens SET token_used = ?, token_remaining = ? WHERE user_id = ?", 
              (new_used, new_remaining, user_id))
    conn.commit()
    conn.close()

def save_chat_history(user_id, question, answer, input_tokens=0, output_tokens=0):
    """Save chat history to database"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    timestamp = datetime.now().isoformat()
    c.execute("INSERT INTO chat_history VALUES (?, ?, ?, ?, ?, ?)", 
              (user_id, question, answer, timestamp, input_tokens, output_tokens))
    conn.commit()
    conn.close()

def get_chat_history(user_id, limit=10):
    """Get recent chat history for user"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("""SELECT question, answer FROM chat_history 
                 WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?""", (user_id, limit))
    rows = c.fetchall()
    conn.close()
    return [(q, a) for q, a in reversed(rows)]

def get_last_person(user_id):
    """Get last person mentioned by user"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT last_person FROM user_context WHERE user_id = ?", (user_id,))
    result = c.fetchone()
    
    if not result:
        c.execute("INSERT INTO user_context VALUES (?, ?)", (user_id, None))
        conn.commit()
        conn.close()
        return None
    
    conn.close()
    return result[0]

def set_last_person(user_id, person_name):
    """Set last person mentioned by user"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO user_context VALUES (?, ?)", (user_id, person_name))
    conn.commit()
    conn.close()

def save_feedback(user_id, original_query, original_response, corrected_answer):
    """Save user feedback"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO feedback VALUES (?, ?, ?, ?)", 
              (user_id, original_query, original_response, corrected_answer))
    conn.commit()
    conn.close()

def get_corrected_feedback(user_id, query):
    """Get corrected feedback for a query with fuzzy matching"""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    
    # First try exact match
    c.execute("SELECT corrected_answer FROM feedback WHERE user_id = ? AND original_query = ?", 
              (user_id, query))
    result = c.fetchone()
    
    if result:
        conn.close()
        return result[0]
    
    # If no exact match, try to find similar queries (optional advanced feature)
    # This could use fuzzy string matching if you want to implement it
    # For now, just return None if no exact match
    
    conn.close()
    return None

# ==================== UTILITY FUNCTIONS ====================

def count_tokens_approx(text: str) -> int:
    """Approximate token counting"""
    return len(text) // 4

def resolve_coreferences(context, question):
    """Resolve coreferences in question (requires spaCy model with coref)"""
    if not nlp:
        return question
    try:
        doc = nlp(context + " " + question)
        return doc.coref_resolved if hasattr(doc, 'coref_resolved') else question
    except:
        return question

def split_questions(text):
    """Split multiple questions in one string"""
    questions = re.findall(r'[^?]*\?', text)
    return [q.strip() for q in questions if q.strip()]

# ==================== PINECONE FUNCTIONS ====================

def initialize_pinecone():
    """Initialize Pinecone index and retriever"""
    try:
        if index_name not in pc.list_indexes().names():
            print(f"❌ Pinecone index '{index_name}' not found. Creating new index...")
            pc.create_index(
                name=index_name,
                dimension=384,  # For all-MiniLM-L6-v2
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=PINECONE_REGION)
            )
            print(f"✅ Created new Pinecone index: {index_name}")
        
        index = pc.Index(index_name)
        docsearch = PineconeVectorStore(
            index=index,
            embedding=embedding_model,
            text_key="text"
        )
        retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 50})
        
        return index, retriever
    except Exception as e:
        print(f"❌ Pinecone initialization failed: {e}")
        return None, None

# ==================== GEMINI FUNCTIONS ====================

def gemini_generate_response(query: str, context_docs: list) -> str:
    """Generate response using Gemini"""
    system_instructions = (
        "You are AI-bot of SPRL — a helpful assistant created by Shriram Pistons & Rings Ltd.\n"
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Keep the answer concise and helpful.\n\n"
    )
    
    # Convert context docs to strings if they're document objects
    context_texts = []
    for doc in context_docs:
        if hasattr(doc, 'page_content'):
            context_texts.append(doc.page_content)
        elif isinstance(doc, str):
            context_texts.append(doc)
        else:
            context_texts.append(str(doc))
    
    combined_context = "\n\n".join(context_texts)
    prompt = f"{system_instructions}{combined_context}\n\nQuestion: {query}"

    try:
        model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 1024
            }
        )
        return response.text.strip()
    except Exception as e:
        print(f"❌ Gemini API error: {e}")
        return "I apologize, but I'm experiencing technical difficulties. Please try again."

# ==================== MAIN LOGIC ====================

def process_question(query, user_id):
    """Main question processing logic"""
    input_tokens = count_tokens_approx(query)
    _, _, remaining = get_user_tokens(user_id)
    
    if remaining < input_tokens + 100:
        return "❌ Not enough tokens remaining. Please contact administrator."
    
    # Check for corrected feedback first
    corrected = get_corrected_feedback(user_id, query)
    if corrected:
        output_tokens = count_tokens_approx(corrected)
        total_tokens = input_tokens + output_tokens
        save_chat_history(user_id, query, corrected, input_tokens, output_tokens)
        update_user_tokens(user_id, total_tokens)
        return corrected
    
    # Initialize Pinecone
    index, retriever = initialize_pinecone()
    if not index or not retriever:
        return "❌ Search system unavailable. Please try again later."
    
    # Get last person context
    last_person = get_last_person(user_id)
    
    # Handle pronoun replacement
    if last_person:
        replacements = {
            r"\bhis\b": f"{last_person}'s",
            r"\bhe\b": last_person,
            r"\bhim\b": last_person,
            r"\bshe\b": last_person,
            r"\bher\b": f"{last_person}'s",
            r"\bhers\b": f"{last_person}'s"
        }
        for pattern, replacement in replacements.items():
            query = re.sub(pattern, replacement, query, flags=re.IGNORECASE)
    
    # Handle exact count queries
    count_match = re.search(r"how many times did ([A-Z][a-z]+ [A-Z][a-z]+) travel", query, re.IGNORECASE)
    if count_match:
        person = count_match.group(1).strip().lower()
        
        try:
            results = index.query(
                vector=embedding_model.embed_query(query),
                top_k=100,
                include_metadata=True,
                filter={"employee": person}
            )
            
            num_trips = len(results.get("matches", []))
            set_last_person(user_id, count_match.group(1))
            
            answer = f"{count_match.group(1)} traveled {num_trips} times."
            
            output_tokens = count_tokens_approx(answer)
            total_tokens = input_tokens + output_tokens
            save_chat_history(user_id, query, answer, input_tokens, output_tokens)
            update_user_tokens(user_id, total_tokens)
            
            return answer
            
        except Exception as e:
            print(f"❌ Count query error: {e}")
            return "❌ Error processing count query."
    
    # Split multiple questions
    questions = split_questions(query) if '?' in query else [query]
    answers = []
    
    for q in questions:
        try:
            # Get relevant documents
            docs = retriever.get_relevant_documents(q)
            context_texts = [doc.page_content for doc in docs]
            
            # Handle person-specific queries with hybrid search
            full_name_match = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", q)
            if full_name_match:
                person_name = full_name_match.group(1).lower()
                set_last_person(user_id, full_name_match.group(1))
                
                try:
                    extra_results = index.query(
                        vector=embedding_model.embed_query(q),
                        top_k=100,
                        include_metadata=True,
                        filter={"employee": person_name}
                    )
                    
                    for match in extra_results.get("matches", []):
                        content = match.get("metadata", {}).get("text", "")
                        if content:
                            context_texts.append(content)
                            
                except Exception as e:
                    print(f"⚠ Hybrid search error: {e}")
            
            # Generate answer
            answer = gemini_generate_response(q, context_texts)
            
            # Track person mentions in answer
            answer_match = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", answer)
            if answer_match:
                set_last_person(user_id, answer_match.group(1))
            
            if len(questions) > 1:
                answers.append(f"Q: {q}\nA: {answer}")
            else:
                answers.append(answer)
                
        except Exception as e:
            print(f"❌ Question processing error: {e}")
            answers.append("❌ Error processing this question.")
    
    final_answer = "\n\n".join(answers)
    output_tokens = count_tokens_approx(final_answer)
    total_tokens = input_tokens + output_tokens
    
    save_chat_history(user_id, query, final_answer, input_tokens, output_tokens)
    update_user_tokens(user_id, total_tokens)
    
    return final_answer

# ==================== FIXED FLASK ROUTES FOR PROPER LOGIN FLOW ====================

@app.before_request
def clear_session_on_startup():
    """Clear session for protected routes if not authenticated"""
    protected_routes = ['chatbot', 'ask', 'history', 'feedback', 'tokens']
    
    if request.endpoint in protected_routes and 'user_email' not in session:
        if request.method == 'POST':
            return jsonify({"error": "Authentication required"}), 401
        return redirect(url_for('home'))

# ==================== FLASK ROUTES ====================

# Fixed Flask Routes
@app.route("/")
def home():
    """Main entry point - ALWAYS show login page first"""
    # Clear any existing session to force fresh login
    session.clear()
    print("🔐 Main route accessed - showing login page")
    return render_template('login.html')

@app.route("/login")
def login_page():
    """Alternative login route - also shows login page"""
    session.clear()
    print("🔐 Login route accessed - showing login page")
    return render_template('login.html')

@app.route("/authenticate", methods=["POST"])
def authenticate():
    """Process login credentials from users.xlsx"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data received"}), 400
            
        email = data.get("email", "").lower().strip()
        password = data.get("password", "").strip()
        
        print(f"🔐 Login attempt for: {email}")
        
        if not email or not password:
            return jsonify({"error": "Email and password required"}), 400
        
        # Clear any existing session first
        session.clear()
        
        # Load users from Excel file
        allowed_users = load_users_from_excel("data/users.xlsx")
        
        if not allowed_users:
            print("❌ No users found in Excel file")
            return jsonify({"error": "User database not available"}), 500
        
        print(f"📊 Checking against {len(allowed_users)} users from Excel")
        
        # Check credentials
        if email in allowed_users and allowed_users[email]['password'] == password:
            # Login successful - set session
            session['user_email'] = email
            session['user_name'] = allowed_users[email]['name']
            session['user_department'] = allowed_users[email].get('department', '')
            session.permanent = True
            
            # Initialize user tokens
            get_user_tokens(email)
            
            print(f"✅ Login successful for: {allowed_users[email]['name']} ({email})")
            
            return jsonify({
                "success": True,
                "message": f"Welcome {allowed_users[email]['name']}!",
                "user_name": allowed_users[email]['name'],
                "redirect": "/chatbot"
            })
        else:
            print(f"❌ Invalid credentials for: {email}")
            return jsonify({"error": "Invalid email or password"}), 401
            
    except Exception as e:
        print(f"❌ Authentication error: {e}")
        return jsonify({"error": "Login system error"}), 500

@app.route("/chatbot")
def chatbot():
    """Chatbot page - only accessible after successful login"""
    if 'user_email' not in session:
        print("❌ Unauthorized chatbot access - redirecting to login")
        return redirect(url_for('home'))
    
    user_name = session.get('user_name', 'User')
    print(f"✅ Chatbot access granted for: {user_name}")
    return render_template('index.html')

@app.route("/logout")
def logout():
    """Logout and redirect to login page"""
    user_name = session.get('user_name', 'User')
    session.clear()
    print(f"👋 User logged out: {user_name}")
    return redirect(url_for('home'))

# ==================== NEW USER INFO API ROUTE ====================

@app.route("/user-info", methods=["GET"])
def get_user_info():
    """Get current user information - requires authentication"""
    if 'user_email' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    return jsonify({
        "user_name": session.get('user_name', 'User'),
        "user_email": session.get('user_email', ''),
        "user_department": session.get('user_department', ''),
        "authenticated": True
    })

# ==================== API ROUTES (Protected) ====================

@app.route("/ask", methods=["POST", "OPTIONS"])
def handle_ask():
    """Main ask endpoint - requires authentication"""
    if request.method == "OPTIONS":
        response = jsonify({"status": "ok"})
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add("Access-Control-Allow-Headers", "Content-Type")
        response.headers.add("Access-Control-Allow-Methods", "POST, OPTIONS")
        return response, 200

    # Check authentication
    if 'user_email' not in session:
        return jsonify({"error": "Please login first"}), 401
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON data received"}), 400
        
    question = data.get("query", "").strip()
    if not question:
        return jsonify({"error": "Missing question"}), 400
    
    # Use session user email
    user_id = session['user_email']

    try:
        # Get current token info
        token_limit, token_used, token_remaining = get_user_tokens(user_id)
        
        # Process the question
        answer = process_question(question, user_id)
        
        # Get updated token info
        _, new_token_used, new_token_remaining = get_user_tokens(user_id)
        
        return jsonify({
            "answer": answer,
            "tokens_used": new_token_used,
            "tokens_remaining": new_token_remaining,
            "token_limit": token_limit
        })
    except Exception as e:
        print(f"❌ Error in handle_ask: {e}")
        return jsonify({"error": "Internal server error"}), 500
    
@app.route("/save-login", methods=["POST", "OPTIONS"])
def save_login():
    """Handle user login"""
    if request.method == "OPTIONS":
        response = jsonify({"status": "ok"})
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add("Access-Control-Allow-Headers", "Content-Type")
        response.headers.add("Access-Control-Allow-Methods", "POST, OPTIONS")
        return response, 200

    data = request.get_json()
    email = data.get("email")
    name = data.get("name")

    if not email or not name:
        return jsonify({"error": "Missing name or email"}), 400

    # Initialize user tokens if needed
    get_user_tokens(email)
    
    print(f"🔐 Login received: {name} ({email})")
    return jsonify({"status": "success", "message": f"Welcome {name}!"})

@app.route("/test-ask", methods=["POST"])
def handle_test_question():
    """Test question handling endpoint without authentication"""
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Missing question"}), 400
    
    # Use a default test user
    test_email = "test-user@sprl.com"

    try:
        answer = process_question(question, test_email)
        return jsonify({"answer": answer})
    except Exception as e:
        print(f"❌ Error in handle_test_question: {e}")
        return jsonify({"error": "Internal server error"}), 500


@app.route("/history", methods=["GET", "POST"])
def get_history():
    """Get chat history for authenticated user"""
    if 'user_email' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    user_id = session['user_email']
    
    try:
        history = get_chat_history(user_id, limit=20)
        formatted_history = []
        for question, answer in history:
            formatted_history.append([{"question": question, "answer": answer}])
        
        return jsonify({"history": formatted_history})
    except Exception as e:
        print(f"❌ Error getting history: {e}")
        return jsonify({"error": "Error retrieving history"}), 500

@app.route("/feedback", methods=["POST"])
def handle_feedback():
    data = request.json
    user_id = session.get("user_id", "Unknown")
    original_query = data.get("original_query")
    original_response = data.get("original_response")
    feedback_type = data.get("feedback_type")
    corrected_answer = data.get("corrected_answer")

    if not original_response or not feedback_type:
        return jsonify({"error": "Missing required fields"}), 400

    try:
        print(f"📝 Feedback from {session.get('user_name', 'Unknown')}: {feedback_type}")

        if feedback_type == "correct":
            print("   ✅ User marked response as correct")

        elif feedback_type == "incorrect":
            if not corrected_answer:
                return jsonify({"error": "Corrected answer required"}), 400

            print(f"   ❌ User provided correction: {corrected_answer}")
            save_feedback(user_id, original_query, original_response, corrected_answer)

        else:
            return jsonify({"error": "Invalid feedback type"}), 400

        return jsonify({"status": "Feedback recorded"}), 200

    except Exception as e:
        print(f"⚠️ Error while processing feedback: {e}")
        return jsonify({"error": "Internal server error"}), 500
    
@app.route("/tokens", methods=["POST"])
def get_user_token_info():
    """Get user token information - requires authentication"""
    if 'user_email' not in session:
        return jsonify({"error": "Authentication required"}), 401
    
    user_id = session['user_email']
    
    try:
        token_limit, token_used, token_remaining = get_user_tokens(user_id)
        return jsonify({
            "token_limit": token_limit,
            "token_used": token_used,
            "token_remaining": token_remaining
        })
    except Exception as e:
        print(f"❌ Error getting token info: {e}")
        return jsonify({"error": "Error retrieving token info"}), 500

# ==================== UTILITY ROUTES ====================

@app.route("/api/status")
def api_status():
    """API status endpoint"""
    return jsonify({
        "status": "running",
        "message": "SPRL Chatbot backend is running",
        "login_required": True
    })

@app.route('/static/<path:filename>')
def static_files(filename):
    """Serve static files"""
    return send_from_directory('static', filename)

# ==================== DEBUG ROUTE (Remove in production) ====================

@app.route("/debug-session")
def debug_session():
    """Debug route to check session status"""
    return jsonify({
        "session_active": 'user_email' in session,
        "user_email": session.get('user_email', 'Not logged in'),
        "user_name": session.get('user_name', 'Not logged in'),
        "session_keys": list(session.keys())
    })

@app.route("/debug-users")
def debug_users():
    """Debug route to check users from Excel"""
    users = load_users_from_excel("data/users.xlsx")
    return jsonify({
        "users_count": len(users),
        "user_emails": list(users.keys()),
        "sample_user": {k: {**v, "password": "***"} for k, v in list(users.items())[:1]}
    })
# ==================== DATA UPLOAD FUNCTIONS ====================

def upload_chunks_to_pinecone(pkl_path="chunks.pkl", flag_file="upload_done.flag"):
    """Upload document chunks to Pinecone (one-time setup)"""
    if os.path.exists(flag_file):
        print("✅ Chunks already uploaded to Pinecone. Skipping re-upload.")
        return
    
    if not os.path.exists(pkl_path):
        print(f"⚠ Missing: {pkl_path}. Skipping chunk upload.")
        return

    try:
        with open(pkl_path, "rb") as f:
            chunks = pickle.load(f)

        index, _ = initialize_pinecone()
        if not index:
            return

        vectors = []
        for i, chunk in enumerate(chunks):
            text = chunk.get("full_text", "").strip()
            if not text:
                continue

            embedding = embedding_model.embed_query(text)
            vector_id = f"chunk-{i}"
            metadata = {
                "source": "docx_chunk",
                "type": chunk.get("type", "unknown"),
                "text": text
            }
            vectors.append((vector_id, embedding, metadata))

        batch_size = 100
        for i in tqdm(range(0, len(vectors), batch_size), desc="📤 Uploading chunks to Pinecone"):
            batch = vectors[i:i + batch_size]
            index.upsert(batch)

        with open(flag_file, "w") as f:
            f.write("upload complete")
        print(f"✅ Uploaded {len(vectors)} chunks to Pinecone.")
        
    except Exception as e:
        print(f"❌ Error uploading chunks: {e}")

def upload_travel_records_to_pinecone(json_path="travel_records.json"):
    """Upload travel records to Pinecone (one-time setup)"""
    if not os.path.exists(json_path):
        print(f"⚠ Missing: {json_path}. Skipping travel records upload.")
        return

    try:
        with open(json_path, "r") as f:
            travel_data = json.load(f)

        records = travel_data.get("Travel Request", [])
        if not records:
            print("⚠ No travel records found.")
            return

        index, _ = initialize_pinecone()
        if not index:
            return

        vectors = []
        for i, record in enumerate(records):
            def safe_str(value):
                return str(value).strip() if value is not None else ""

            employee_name = safe_str(record.get("employee")).strip().lower()

            text = (
                f"Travel Request:\n"
                f"Employee: {employee_name.title()}\n"
                f"Department: {record.get('department')}\n"
                f"From: {record.get('origin')} to {record.get('destination')}\n"
                f"Date: {record.get('date')}\n"
                f"Email: {record.get('email')}\n"
                f"Cost: {record.get('cost')}"
            )

            metadata = {
                "source": "travel_json",
                "type": "travel",
                "employee": employee_name,
                "origin": safe_str(record.get("origin")),
                "department": safe_str(record.get("department")),
                "destination": safe_str(record.get("destination")),
                "date": safe_str(record.get("date")),
                "email": safe_str(record.get("email")),
                "cost": float(record.get("cost", 0))
            }

            embedding = embedding_model.embed_query(text)
            vector_id = f"travel-{i}"
            metadata["text"] = text
            vectors.append((vector_id, embedding, metadata))

        batch_size = 100
        for i in tqdm(range(0, len(vectors), batch_size), desc="📤 Uploading travel records"):
            batch = vectors[i:i + batch_size]
            index.upsert(batch)

        print(f"✅ Uploaded {len(vectors)} travel records to Pinecone.")
        
    except Exception as e:
        print(f"❌ Error uploading travel records: {e}")

# ==================== INITIALIZATION ====================

if __name__ == "__main__":
    print("🚀 Initializing SPRL Chatbot with Pinecone + Gemini...")
    
    # Clear any existing sessions on startup
    try:
        import shutil
        if os.path.exists('flask_session'):
            shutil.rmtree('flask_session')
            print("🧹 Cleared existing session files")
    except:
        pass
    
    # Initialize database
    init_db()
    
    # Initialize Pinecone connection
    index, retriever = initialize_pinecone()
    if index and retriever:
        print("✅ Pinecone connection successful")
    else:
        print("❌ Pinecone connection failed")
    
    # Upload data (one-time setup)
    upload_chunks_to_pinecone()
    upload_travel_records_to_pinecone()
    
    print("🚀 SPRL Chatbot is live with Pinecone + Gemini integration.")
    print("📁 Ensure login.html exists in 'templates/login.html'")
    print("📁 Ensure index.html exists in 'templates/index.html'")  
    print("📁 Ensure users.xlsx exists in 'data/users.xlsx'")
    print("🌐 Access your app at: http://localhost:5001")
    
    app.run(host="0.0.0.0", port=5001, debug=True)