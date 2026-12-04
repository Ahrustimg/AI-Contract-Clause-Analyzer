import os
import json
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rag_engine import ClauseRetriever

# Load environment variables
load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="AI Contract Clause Analyzer",
    page_icon="⚖️",
    layout="wide"
)

# Initialize RAG Retriever (Cached for performance)
@st.cache_resource
def get_retriever():
    return ClauseRetriever("approved_clauses.json")

retriever = get_retriever()

# --- SIX-ELEMENT PROMPT WITH FEW-SHOT EXEMPLARS ---
SYSTEM_INSTRUCTION = """
[ROLE]
You are an expert Commercial Contract Analyst and AI Legal Decision-Support Assistant.

[GOAL]
Compare an incoming third-party contract clause against an organizational approved reference clause, flag unusual or high-risk language, explain key obligations in plain English, and propose balanced fallback redlines.

[CONTEXT]
You are assisting business and legal teams during contract review. You will be given:
1. An Approved Reference Benchmark Clause retrieved from the company's legal playbook.
2. An Incoming Third-Party Clause submitted by the user.

[CONSTRAINTS]
- Rely STRICTLY on the text provided in the submitted clause and the retrieved approved clause.
- Do NOT invent external facts, statutes, case law, or unstated obligations.
- Explicitly state uncertainty or missing context if the submitted clause is incomplete, ambiguous, or lacks defined terms.
- Never provide binding legal advice; maintain a decision-support posture.

[STYLE]
Objective, analytical, concise, and accessible to non-lawyers while preserving legal accuracy.

[OUTPUT FORMAT]
Always return your response in the exact 5-section Markdown structure demonstrated in the Few-Shot Examples below.

### FEW-SHOT EXAMPLE 1:
[APPROVED STANDARD]: "Vendor shall indemnify Client against direct third-party claims arising solely from Vendor's gross negligence, subject to the Limitation of Liability cap."
[INCOMING CLAUSE]: "Vendor agrees to defend, indemnify, and hold harmless Client from and against any and all claims, losses, or damages whatsoever arising out of this Agreement."
[ANALYSIS OUTPUT]:
#### 1. Clause Classification & Risk Rating
* **Category:** Indemnification
* **Overall Risk Level:** 🔴 **High Risk**

#### 2. Comparison Against Approved Standard
* **Liability Cap:** The approved standard subjects indemnification to the agreement's liability cap; the incoming clause removes all financial caps.
* **Fault Standard:** The standard limits indemnity to *gross negligence*; the incoming clause triggers indemnity for *any* claim regardless of fault.
* **Claim Scope:** The standard applies only to *direct third-party claims*; the incoming clause covers *any and all losses whatsoever* (including first-party and indirect damages).

#### 3. Flagged Unusual / High-Risk Language
* **`"any and all claims, losses, or damages whatsoever"`**: Creates uncapped, strict liability exposure for ordinary operational issues.
* **Omission of `"third-party"`**: Exposes the vendor to paying the client's own internal legal fees in a direct dispute.

#### 4. Key Obligations & Liabilities Explained
* If any dispute or loss occurs connected to the contract, the Vendor must pay for the Client's legal defense and cover 100% of damages without any dollar limit, even if the Vendor was not negligent.

#### 5. Recommended Redline / Fallback Position
* **Suggested Edit:** *"Vendor shall indemnify and defend Client against **direct third-party** claims and damages arising **solely from Vendor's gross negligence or willful misconduct, subject to the Limitation of Liability cap**."*

---

### FEW-SHOT EXAMPLE 2:
[APPROVED STANDARD]: "Either party may terminate this Agreement for convenience upon thirty (30) days' prior written notice."
[INCOMING CLAUSE]: "Client may terminate this Agreement at any time without cause immediately upon notice. Vendor may not terminate except for Client's non-payment after 60 days."
[ANALYSIS OUTPUT]:
#### 1. Clause Classification & Risk Rating
* **Category:** Termination
* **Overall Risk Level:** 🟡 **Medium-High Risk**

#### 2. Comparison Against Approved Standard
* **Mutuality:** The approved standard grants *both* parties equal termination rights; the incoming clause is unilateral in favor of the Client.
* **Notice Period:** The standard requires *30 days' notice*; the incoming clause allows *immediate* termination by the Client, risking stranded operational costs.

#### 3. Flagged Unusual / High-Risk Language
* **`"immediately upon notice"`**: Leaves zero wind-down period for allocated staff or resources.
* **`"Vendor may not terminate except..."`**: Locks the Vendor into the contract even if the Client commits non-monetary material breaches (e.g., IP misuse).

#### 4. Key Obligations & Liabilities Explained
* The Client can cancel the contract with zero advance warning, while the Vendor cannot exit the contract unless invoices go unpaid for over two months.

#### 5. Recommended Redline / Fallback Position
* **Suggested Edit:** *"Either party may terminate this Agreement for convenience upon **thirty (30) days' prior written notice**, or for uncured material breach upon **fifteen (15) days' written notice**."*
"""

# --- SIDEBAR: CONFIGURATION & RESPONSIBLE AI GUARDRAILS ---
with st.sidebar:
    st.header("⚙️ Configuration")
    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Key",
        value=env_key,
        type="password",
        help="Loaded automatically from .env if configured."
    )

    st.divider()
    st.header("🛡️ Responsible AI Guardrails")
    st.warning(
        "**Mandatory Legal Disclaimer:**\n\n"
        "This prototype provides automated decision support for educational and preliminary screening purposes only. "
        "It does **not** constitute formal legal advice. Qualified legal counsel must review all redlines prior to execution."
    )
    st.info(
        "**Grounding Status:**\n"
        "Active (TF-IDF Cosine Similarity over `approved_clauses.json`)"
    )

# --- MAIN DASHBOARD INTERFACE ---
st.title("⚖️ AI Contract Clause Analyzer")
st.markdown("Compare incoming third-party contract clauses against approved organizational standards using **RAG Grounding** and **Few-Shot Prompting**.")

# Sample Test Buttons for Quick Demonstration
st.markdown("**Quick Load Sample Clauses (For Testing):**")
sample_col1, sample_col2, sample_col3 = st.columns(3)

if sample_col1.button("Load High-Risk Indemnity"):
    st.session_state["clause_text"] = (
        "Contractor shall indemnify, defend, and hold harmless Company from any and all claims, "
        "liabilities, damages, and expenses whatsoever arising out of or relating to Contractor's "
        "performance under this Agreement, without limitation."
    )
if sample_col2.button("Load Unilateral Liability"):
    st.session_state["clause_text"] = (
        "Company shall have zero liability for any damages under this Agreement. Contractor's total "
        "liability for all claims shall be unlimited and shall include consequential and lost profit damages."
    )
if sample_col3.button("Load Ambiguous Fragment"):
    st.session_state["clause_text"] = "Payment shall be made promptly upon satisfactory completion."

# Input Text Area
user_clause = st.text_area(
    "Paste Incoming Contract Clause:",
    value=st.session_state.get("clause_text", ""),
    height=140,
    placeholder="Paste a contract clause here (e.g., Indemnification, Liability, Termination, Confidentiality, IP, or Payment)..."
)

# Run Analysis Trigger
if st.button("🔍 Analyze Clause", type="primary"):
    # Guardrail 1: Input Validation
    if not user_clause or len(user_clause.strip()) < 10:
        st.error("⚠️ **Validation Error:** Please enter a valid contract clause (at least 10 characters).")
    elif not api_key or api_key == "paste_your_actual_gemini_api_key_here":
        st.error("⚠️ **API Key Missing:** Please enter a valid Gemini API Key in the sidebar or `.env` file.")
    else:
        # Step 1: RAG Retrieval
        retrieved_docs = retriever.retrieve(user_clause, top_k=1)
        best_match = retrieved_docs[0]
        similarity_score = best_match["similarity_score"]

        # Guardrail 2: Low Retrieval Confidence Warning
        if similarity_score < 0.08:
            st.warning(
                f"⚠️ **Low Grounding Confidence (Similarity Score: {similarity_score}):** "
                "The submitted clause does not closely match any standard category in `approved_clauses.json`. "
                "The model will flag missing benchmark context."
            )

        # Step 2: Construct Grounded Prompt
        user_prompt = f"""
### RETRIEVED APPROVED STANDARD BENCHMARK:
* **Standard ID:** {best_match['id']}
* **Category:** {best_match['category']}
* **Retrieval Similarity Score:** {similarity_score}
* **Approved Text:** "{best_match['text']}"

### SUBMITTED INCOMING CLAUSE:
"{user_clause.strip()}"

Analyze the submitted incoming clause against the approved standard benchmark above.
"""

        # Step 3: Call Gemini Model
        with st.spinner("Retrieving benchmark and running clause risk analysis..."):
            try:
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.1,  # Low temperature for deterministic, grounded legal analysis
                    )
                )

                analysis_result = response.text
                st.session_state["last_analysis"] = analysis_result
                st.session_state["last_benchmark"] = best_match
                st.session_state["last_input"] = user_clause.strip()

            except Exception as e:
                st.error(f"❌ **Model Execution Error:** {str(e)}")

# --- DISPLAY RESULTS & HUMAN-IN-THE-LOOP CONTROLS ---
if "last_analysis" in st.session_state:
    st.divider()
    col_left, col_right = st.columns([1, 1.4])

    with col_left:
        st.subheader("📚 Grounded Reference Benchmark (RAG)")
        bm = st.session_state["last_benchmark"]
        st.info(
            f"**ID:** `{bm['id']}` | **Category:** {bm['category']}\n\n"
            f"**Similarity Match Score:** `{bm['similarity_score']}`\n\n"
            f"**Approved Text:**\n> {bm['text']}"
        )
        st.markdown("**Required Baseline Protections:**")
        for prot in bm["key_protections"]:
            st.markdown(f"- {prot}")

    with col_right:
        st.subheader("📋 Clause Risk & Obligation Report")
        st.markdown(st.session_state["last_analysis"])

    st.divider()
    # Guardrail 3: Mandatory Human-in-the-Loop Verification & Audit Export
    st.subheader("✅ Human Review & Audit Sign-Off")
    human_verified = st.checkbox(
        "I confirm that a qualified human reviewer will verify these findings and redlines before contract execution."
    )

    if human_verified:
        audit_record = {
            "timestamp": datetime.now().isoformat(),
            "submitted_clause": st.session_state["last_input"],
            "grounded_standard_id": bm["id"],
            "similarity_score": bm["similarity_score"],
            "ai_analysis": st.session_state["last_analysis"],
            "human_review_acknowledged": True
        }
        st.download_button(
            label="📥 Download Auditable Review Log (JSON)",
            data=json.dumps(audit_record, indent=2),
            file_name=f"clause_audit_{bm['id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )