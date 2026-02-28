# =========================
# IMPORTS
# =========================
import hashlib
import re
import streamlit as st
import chromadb
import ollama
from pypdf import PdfReader
import unicodedata
from deep_translator import GoogleTranslator
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
import tempfile


# =========================
# CONFIG
# =========================
CHROMA_PATH = "./chroma_db"
COLLECTION = "docs"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "phi3:mini"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
N_RESULTS = 5


# =========================
# DATABASE
# =========================
@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION)


collection = get_collection()


# =========================
# SESSION STATE
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# TEXT FUNCTIONS
# =========================
def normalize_text(text):
    return unicodedata.normalize("NFKC", text)


def chunk_text(text):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start = end - CHUNK_OVERLAP

    return chunks


def read_file(file):
    text = ""

    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    else:
        text = file.read().decode("utf-8", "ignore")

    return normalize_text(text)


# =========================
# EMBEDDING
# =========================
def embed(texts):
    return ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )["embeddings"]


def make_id(name, i):
    return f"{hashlib.md5(name.encode()).hexdigest()}_{i}"


# =========================
# INGEST
# =========================
def ingest(file):
    try:
        text = read_file(file)

        if not text.strip():
            st.error("Empty document")
            return 0

        chunks = chunk_text(text)

        st.write(f"📄 Processing {file.name}")
        st.write(f"Chunks: {len(chunks)}")

        embeddings = embed(chunks)

        collection.upsert(
            documents=chunks,
            embeddings=embeddings,
            ids=[make_id(file.name, i) for i in range(len(chunks))]
        )

        return len(chunks)

    except Exception as e:
        st.error(f"Ingest Error: {e}")
        return 0


# =========================
# RETRIEVE
# =========================
def retrieve(query):

    if collection.count() == 0:
        return ["No documents uploaded"]

    query_vector = embed([query])[0]

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(N_RESULTS, collection.count()),
        include=["documents"]
    )

    return results["documents"][0]


# =========================
# TRUE RISK MODEL
# =========================
def calculate_true_risk(context, age, income, existing_emi):

    score = 0
    text = context.lower()

    # AGE RISK
    if age < 25:
        score += 12
    elif age > 55:
        score += 15
    else:
        score += 6

    # INCOME RISK
    if income < 20000:
        score += 15
    elif income < 50000:
        score += 10
    else:
        score += 5

    # EMI RISK
    emi_match = re.search(r"emi.*?₹?([\d,]+)", text)

    if emi_match:
        new_emi = int(emi_match.group(1).replace(",", ""))
        ratio = (new_emi + existing_emi) / income if income > 0 else 1

        if ratio > 0.7:
            score += 30
        elif ratio > 0.5:
            score += 22
        elif ratio > 0.3:
            score += 12
        else:
            score += 6

    # INTEREST TYPE
    if "floating" in text:
        score += 15

    # LEGAL WORDS
    legal_words = ["penalty", "legal", "recovery", "default"]
    score += min(sum(word in text for word in legal_words) * 4, 20)

    # HIDDEN CHARGES
    hidden_words = ["processing fee", "insurance", "auto debit"]
    if any(word in text for word in hidden_words):
        score += 10

    return min(score, 100)


def risk_label(score):
    if score >= 70:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    return "LOW"


def loan_decision(score):
    if score >= 75:
        return "❌ DO NOT TAKE THIS LOAN"
    elif score >= 55:
        return "⚠️ Take With Caution"
    elif score >= 35:
        return "⚠️ Moderate Risk"
    return "✅ Safe Loan Option"


# =========================
# PDF GENERATION
# =========================
def generate_pdf(answer, score, label):

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")

    doc = SimpleDocTemplate(temp_file.name, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("AI Risk Report", styles["Heading1"]))
    story.append(Paragraph(f"Risk Score: {score}/100", styles["Normal"]))
    story.append(Paragraph(f"Category: {label}", styles["Normal"]))
    story.append(Spacer(1, 20))

    for line in answer.split("\n"):
        story.append(Paragraph(line, styles["Normal"]))

    doc.build(story)

    return temp_file.name


# =========================
# UI
# =========================
st.title("AI Financial Risk Scanner")

with st.sidebar:

    age = st.number_input("Age", 18, 100, 25)
    income = st.number_input("Monthly Income ₹", 0, 1000000, 30000)
    existing_emi = st.number_input("Existing EMI ₹", 0, 100000, 0)

    uploaded_files = st.file_uploader(
        "Upload Documents",
        ["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("Add Knowledge"):

        if uploaded_files:
            total = 0
            for file in uploaded_files:
                total += ingest(file)

            st.success(f"✅ Added ({total} chunks)")
        else:
            st.warning("Upload files")

    st.write("Indexed Chunks:", collection.count())


# =========================
# CHAT HISTORY
# =========================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =========================
# CHAT INPUT
# =========================
query = st.chat_input("Ask about risk")

if query:

    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    documents = retrieve(query)
    context = "\n".join(documents)

    prompt = f"""
You are an AI-powered Financial Document Risk Scanner.

TASK:

Analyze financial, loan, insurance, investment, or policy documents and identify clauses that may create:

Financial Risk

Legal Risk

Long-Term Commitment Risk

Your goal is to extract risky clauses, explain them in simple language, and provide a clear summary of overall document risk.

INPUT:

You will receive the full extracted text of a financial or legal document. The document may contain technical language related to penalties, fees, liabilities, repayment terms, cancellation policies, renewal conditions, or binding obligations.

Base your analysis only on the provided text.

OUTPUT:

Return ONLY valid JSON in the following structure:

{
"overall_risk_level": "Low | Medium | High",
"risk_summary": "2-3 sentence plain-language explanation of overall document risk",
"risk_clauses": [
{
"clause_summary": "short description of clause",
"risk_category": "Financial | Legal | Long-Term",
"risk_level": "Low | Medium | High",
"explanation": "clear explanation in simple language",
"potential_impact": "what could happen if this clause is triggered"
}
]
}

INSTRUCTIONS:

Identify clauses that may:

Require high payments or penalties

Create unlimited or large financial responsibility

Give one-sided legal power

Restrict cancellation or create long lock-in periods

Automatically renew agreements without clear notice

Risk Level Guidelines:

High Risk:

Severe financial burden

Unlimited liability

Heavy penalties

Strong long-term lock-in

Major legal disadvantage

Medium Risk:

Noticeable financial cost

Moderate penalties

Some legal imbalance

Limited but restrictive commitment

Low Risk:

Minor inconvenience

Standard contract clause

Limited and reasonable conditions

Explain each risk in simple, easy-to-understand language suitable for non-experts.

Provide a short overall summary explaining whether the document is generally safe or risky.

If no significant risks are found:

Set overall_risk_level to "Low"

Return an empty risk_clauses array.

Return ONLY JSON.

Do NOT include markdown.

Do NOT include backticks.

Do NOT include any text outside the JSON.

Do NOT hallucinate laws or external regulations.
{context}

QUESTION:
{query}
"""

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response["message"]["content"]

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    score = calculate_true_risk(context, age, income, existing_emi)
    label = risk_label(score)
    decision = loan_decision(score)

    st.progress(score)
    st.metric("Risk Score", f"{score}/100")
    st.metric("Category", label)
    st.info(decision)

    pdf_path = generate_pdf(answer, score, label)

    with open(pdf_path, "rb") as file:
        st.download_button(
            "Download Risk Report",
            file.read(),
            "risk_report.pdf"
        )