import os
import json
import sqlite3
import pickle
from uuid import uuid4
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm
import google.generativeai as genai
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
import re
import spacy

nlp = spacy.load("en_core_web_sm")

def resolve_coreferences(context, question):
    doc = nlp(context + " " + question)
    return doc._.coref_resolved if doc._.has_coref else question

# ----------------- Load .env ------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_REGION = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("❌ Missing PINECONE_API_KEY in .env file.")
if not GOOGLE_API_KEY:
    raise ValueError("❌ Missing GOOGLE_API_KEY in .env file.")

# ----------------- Gemini Setup ------------------
genai.configure(api_key=GOOGLE_API_KEY)
GEMINI_MODEL_NAME = "models/gemini-2.0-flash"  # closest public Gemini Flash model

# ----------------- Token Handling ------------------
def count_tokens_approx(text: str) -> int:
    return len(text) // 4

def log_token_usage(query: str, response: str):
    tokens_input = count_tokens_approx(query)
    tokens_output = count_tokens_approx(response)
    total_tokens = tokens_input + tokens_output
    log_entry = {
        "query": query,
        "response": response,
        "tokens_input": tokens_input,
        "tokens_output": tokens_output,
        "total_tokens": total_tokens
    }
    with open("token_usage_log.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")
    print(f"🧒 Token usage - In: {tokens_input}, Out: {tokens_output}, Total: {total_tokens}")
    return tokens_input, tokens_output

# ----------------- SQLite DB ------------------
def init_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS user_tokens (user_id TEXT PRIMARY KEY, token_limit INT, token_used INT, token_remaining INT)")
    c.execute("INSERT OR IGNORE INTO user_tokens VALUES (?, ?, ?, ?)", ("user1", 10000, 0, 10000))
    c.execute("CREATE TABLE IF NOT EXISTS history (user_id TEXT, query TEXT, response TEXT, input_tokens INT, output_tokens INT, total_tokens INT)")
    c.execute("""CREATE TABLE IF NOT EXISTS feedback (
        user_id TEXT,
        original_query TEXT,
        original_response TEXT,
        corrected_answer TEXT
    )""")
    c.execute("CREATE TABLE IF NOT EXISTS user_context (user_id TEXT PRIMARY KEY, last_person TEXT)")
    c.execute("INSERT OR IGNORE INTO user_context VALUES (?, ?)", ("user1", None))

    conn.commit()
    conn.close()

def get_user_tokens(user_id):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT token_limit, token_used, token_remaining FROM user_tokens WHERE user_id = ?", (user_id,))
    row = c.fetchone()
    conn.close()
    return row if row else (0, 0, 0)

def update_user_tokens(user_id, tokens_used):
    token_limit, used, remaining = get_user_tokens(user_id)
    new_used = used + tokens_used
    new_remaining = max(0, remaining - tokens_used)
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("UPDATE user_tokens SET token_used = ?, token_remaining = ? WHERE user_id = ?", 
              (new_used, new_remaining, user_id))
    conn.commit()
    conn.close()
    
def get_last_person(user_id):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT last_person FROM user_context WHERE user_id = ?", (user_id,))
    result = c.fetchone()
    conn.close()
    return result[0] if result else None

def set_last_person(user_id, person_name):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("UPDATE user_context SET last_person = ? WHERE user_id = ?", (person_name, user_id))
    conn.commit()
    conn.close()


def save_history(user_id, query, response, input_tokens, output_tokens):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("INSERT INTO history VALUES (?, ?, ?, ?, ?, ?)", 
              (user_id, query, response, input_tokens, output_tokens, input_tokens + output_tokens))
    conn.commit()
    conn.close()
    
    
def save_feedback(user_id, original_query, original_response, corrected_answer):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    
    # Try to update
    c.execute("""
        UPDATE feedback
        SET original_response = ?, corrected_answer = ?
        WHERE user_id = ? AND original_query = ?
    """, (original_response, corrected_answer, user_id, original_query))
    
    if c.rowcount == 0:
        # Insert only if update failed
        c.execute("""
            INSERT INTO feedback (user_id, original_query, original_response, corrected_answer)
            VALUES (?, ?, ?, ?)
        """, (user_id, original_query, original_response, corrected_answer))

    conn.commit()
    conn.close()



def get_corrected_feedback(user_id, query):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT corrected_answer FROM feedback WHERE user_id = ? AND original_query = ?", (user_id, query))
    result = c.fetchone()
    conn.close()
    return result[0] if result else None

# ----------------- Pinecone Setup (v3 API) ------------------

pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "travel-records-index"

if index_name not in pc.list_indexes().names():
    raise ValueError(f"❌ Pinecone index '{index_name}' not found. Please create it first.")

index = pc.Index(index_name)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

docsearch = PineconeVectorStore(
    index=index,
    embedding=embedding_model,
    text_key="text"  # matches your metadata["text"]
)
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 50})



# ----------------- Gemini Generation ------------------
def gemini_generate_response(query: str, context_docs: list[str]) -> str:
    system_instructions = (
        "You are an assistant for question-answering tasks.\n"
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the answer concise.\n\n"
    )
    combined_context = "\n\n".join(context_docs)
    prompt = f"{system_instructions}{combined_context}\n\nQuestion: {query}"

    try:
        model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.0,
                "max_output_tokens": 1024
            }
        )
        return response.text.strip()
    except Exception as e:
        print(f"❌ Gemini API error: {e}")
        return "Error: Gemini failed."

# ----------------- Main Logic ------------------
USER_ID = "user1"
last_person_name = None  # 🆕 Store last person mentioned
def ask_user_question(query):
    global last_person_name  # Ensure global context updates

    input_tokens = count_tokens_approx(query)
    _, _, remaining = get_user_tokens(USER_ID)
    print(f"🔢 Estimated input tokens: {input_tokens}")
    print(f"💰 Tokens remaining for user '{USER_ID}': {remaining}")
    if remaining < input_tokens + 50:
        print("❌ Not enough tokens. Please recharge to continue.")
        return None

    corrected = get_corrected_feedback(USER_ID, query)
    if corrected:
        full_name = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", corrected or query)
        if full_name:
            last_person_name = full_name.group(1)
            set_last_person(USER_ID, last_person_name)

        output_tokens = count_tokens_approx(corrected)
        total_tokens = input_tokens + output_tokens
        log_token_usage(query, corrected)
        save_history(USER_ID, query, corrected, input_tokens, output_tokens)
        update_user_tokens(USER_ID, total_tokens)

        print("📌 Using corrected feedback from user.")
        print("🤖 Answer:", corrected)
        print(f"✅ Tokens used: {total_tokens} (Input: {input_tokens}, Output: {output_tokens})")
        return corrected

    # Step 1: Get last person
    db_last_person = get_last_person(USER_ID)
    last_person = last_person_name or db_last_person

    # Step 2: Pronoun replacement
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

    # 🆕 NEW STEP: Exact count query
    if match := re.search(r"how many times did ([A-Z][a-z]+ [A-Z][a-z]+) travel", query, re.IGNORECASE):
        person = match.group(1).strip().lower()

        results = index.query(
            vector=embedding_model.embed_query(query),
            top_k=100,
            include_metadata=True,
            filter={"employee": person}
        )

        num_trips = len(results.get("matches", []))
        last_person_name = match.group(1)
        set_last_person(USER_ID, last_person_name)

        answer = f"{match.group(1)} traveled {num_trips} times."

        output_tokens = count_tokens_approx(answer)
        total_tokens = input_tokens + output_tokens
        log_token_usage(query, answer)
        save_history(USER_ID, query, answer, input_tokens, output_tokens)
        update_user_tokens(USER_ID, total_tokens)

        print("🤖 Answer:", answer)
        print(f"✅ Tokens used: {total_tokens} (Input: {input_tokens}, Output: {output_tokens})")
        return answer

    # Step 3: Split multiple questions
    questions = split_questions(query)
    answers = []

    for q in questions:
        # Step 4: Get relevant docs from retriever
        docs = retriever.get_relevant_documents(q)
        context_texts = [doc.page_content for doc in docs]

        # Step 5: Hybrid search (if person mentioned)
        full_name_match = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", q)
        if full_name_match:
            person_name = full_name_match.group(1).lower()
            last_person_name = full_name_match.group(1)
            set_last_person(USER_ID, last_person_name)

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

        # Step 6: Generate answer
        answer = gemini_generate_response(q, context_texts)
        answers.append(f"Q: {q}\nA: {answer}")

        # Track new person from answer
        answer_match = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", answer)
        if answer_match:
            last_person_name = answer_match.group(1)
            set_last_person(USER_ID, last_person_name)

    output_text = "\n\n".join(answers)
    output_tokens = count_tokens_approx(output_text)
    total_tokens = input_tokens + output_tokens

    log_token_usage(query, output_text)
    save_history(USER_ID, query, output_text, input_tokens, output_tokens)
    update_user_tokens(USER_ID, total_tokens)

    print("🤖 Answer:", output_text)
    print(f"✅ Tokens used: {total_tokens} (Input: {input_tokens}, Output: {output_tokens})")
    return output_text


def split_questions(text):
    # This splits multiple questions in one string (separated by `?`)
    questions = re.findall(r'[^?]*\?', text)
    return [q.strip() for q in questions if q.strip()]


def feedback_rag_loop():
    while True:
        query = input("\n🔎 Ask something (or type 'exit'): ")
        if query.lower() == "exit":
            break
        answer = ask_user_question(query)
        print(f"🧠 Last person tracked: {last_person_name}")
        if not answer:
            continue

        # Force valid input for feedback
        while True:
            feedback = input("❓ Is the answer correct? (yes/no): ").strip().lower()
            if feedback in ("yes", "no"):
                break
            else:
                print("⚠️ Please respond with only 'yes' or 'no'.")

        if feedback == "no":
            correct_answer = input("📝 Please correct the answer: ")
    
            # Use deterministic ID for consistent overwrite
            vector_id = f"query-{hash(query)}"
            
            # Delete existing vector
            index.delete(ids=[vector_id])

            # Embed corrected answer
            corrected_embedding = embedding_model.embed_query(correct_answer)

            # Prepare metadata
            metadata = {
                "source": "corrected_feedback",
                "type": "feedback",
                "query": query,
                "text": correct_answer,
                "corrected": True
            }

            # Upsert into Pinecone
            index.upsert([(vector_id, corrected_embedding, metadata)])
            print(f"✅ Corrected answer (updated) uploaded to Pinecone with ID: {vector_id}")

            # Save feedback in SQLite
            save_feedback(USER_ID, query, answer, correct_answer)
            print("✅ ✅ Final Answer (Updated):", correct_answer)

        else:
            print("👍 Great! Moving to next query.")



def upload_chunks_to_pinecone(pkl_path="chunks.pkl", flag_file="upload_done.flag"):
    if os.path.exists(flag_file):
        print("✅ Chunks already uploaded to Pinecone. Skipping re-upload.")
        return
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"❌ Missing: {pkl_path}")

    with open(pkl_path, "rb") as f:
        chunks = pickle.load(f)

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
    

def upload_travel_records_to_new_index(json_path="travel_records.json", index_name="travel-records-index"):
    # Step 1: Load travel records
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"❌ Missing: {json_path}")

    with open(json_path, "r") as f:
        travel_data = json.load(f)

    records = travel_data.get("Travel Request", [])
    if not records:
        print("⚠️ No travel records found.")
        return

    # Step 2: Create new index if not exists
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=384,  # For all-MiniLM-L6-v2
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=PINECONE_REGION)
        )
        print(f"🆕 Created new Pinecone index: {index_name}")
    
    # Step 3: Connect to new index
    travel_index = pc.Index(index_name)

    # Step 4: Clean and upload data
    vectors = []
    for i, record in enumerate(records):
        # Normalize employee name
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


        # Ensure all metadata values are valid
        metadata = {
            "source": "travel_json",
            "type": "travel",
            "employee": employee_name,
            "origin": safe_str(record.get("origin")),
            "department": safe_str(record.get("department")),
            "destination": safe_str(record.get("destination")),
            "date": safe_str(record.get("date")),
            "email": safe_str(record.get("email")),
            "cost": float(record.get("cost", 0))  # must be number, not None
        }

        embedding = embedding_model.embed_query(text)
        vector_id = f"travel-{i}"
        metadata["text"] = text  # needed for retrieval
        vectors.append((vector_id, embedding, metadata))

    # Upload in batches
    batch_size = 100
    for i in tqdm(range(0, len(vectors), batch_size), desc="📤 Uploading travel records"):
        batch = vectors[i:i + batch_size]
        travel_index.upsert(batch)

    print(f"✅ Uploaded {len(vectors)} travel records to new Pinecone index '{index_name}'.")

# ----------------- Run App ------------------
if __name__ == "__main__":
    init_db()
    upload_chunks_to_pinecone()
    upload_travel_records_to_new_index()  # new safe upload to new index
    feedback_rag_loop()

