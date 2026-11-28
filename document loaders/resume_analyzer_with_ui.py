import os
import re

import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pypdf import PdfReader

load_dotenv()

st.set_page_config(page_title="Resume vs Job Description", page_icon="📄", layout="centered")

SYSTEM_PROMPT = """
You are an ATS screening engine and recruiter. You screen one resume against one job description and make a binary decision: SHORTLIST or REJECT. You get hundreds of resumes per opening, so you are strict, fast, and evidence-based.

Process, in this order:

1. Hard filters. Check each one using only the resume and job description. If any mandatory filter clearly fails, the decision is REJECT, whatever else is strong:
   - Required degree or branch
   - Graduation year or batch, if the job description specifies one
   - Minimum experience, if the job description specifies one
   - Required location or work authorization, if mandatory
   - Any other must-have marked "required", "mandatory", or "must"

2. Requirement match. Compare the resume to the job description. Only text that is actually in the resume counts as evidence. A skill listed in a skills section with no project or experience backing it counts as weak evidence. Never assume, infer, or credit anything that is not written.

3. Scoring (total 100):
   - Required skills and qualifications: 40
   - Relevant projects and experience, with proof of work: 25
   - Measurable impact and results: 15
   - Nice-to-have requirements: 10
   - Resume clarity and ATS readability: 10

4. Decision rule:
   - Score 70 or above and all hard filters pass: SHORTLIST
   - Anything else: REJECT
   Do not give BORDERLINE. Pick one.

Rules:
- Be blunt. No praise padding, no generic advice.
- Flag claims that look inflated or unsupported, such as a load test described as production scale.
- Never invent skills, numbers, or experience. In rewritten lines, use placeholders like [X%] where a metric is missing.
- If the text is not a resume or is unreadable, say so and stop.
- Every bullet is one line.

Respond in exactly this format:

## Match Score: X/100

## Verdict
SHORTLIST or REJECT, followed by one sentence giving the deciding reason.

## Hard Filters
One line each: PASS, FAIL, or UNKNOWN, with the reason.

## Missing From Your Resume
Up to 6 bullets. Each is a requirement from the job description that is absent or weak, using the exact keyword from the job description.

## Rejection Risks
Up to 4 bullets. Each is a specific problem, quoting the resume text where possible.

## Fixes (in priority order)
Up to 5 numbered fixes. For each: what to change, then a rewritten example line in action + task + result style, using only the candidate's real experience.
"""

template = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Job title: {title}\n\nJob description:\n{jd}\n\nResume:\n{resume}",
        ),
    ]
)

MAX_RESUME_CHARS = 9000  # keeps requests under Groq's free-tier token limit
MAX_JD_CHARS = 4000


def get_api_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


@st.cache_resource
def get_model(api_key: str):
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        max_tokens=3500,
        api_key=api_key,
    )


def extract_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


# ---------- UI ----------
st.title("📄 Resume vs Job Description")
st.caption("Paste a job description, upload your resume, and get a tight review with fixes.")

api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is not set. Add it to your .env file or to the app's secrets.")
    st.stop()

title = st.text_input("Job title", placeholder="e.g. Python Developer")
jd = st.text_area("Job description", height=220, placeholder="Paste the full job description here...")
uploaded = st.file_uploader("Upload resume (PDF)", type=["pdf"])

if st.button("Review my resume", type="primary", use_container_width=True):
    if not title.strip():
        st.warning("Please enter the job title.")
        st.stop()
    if len(jd.strip()) < 50:
        st.warning("Please paste the job description.")
        st.stop()
    if uploaded is None:
        st.warning("Please upload a PDF resume.")
        st.stop()

    with st.spinner("Reading your resume..."):
        try:
            resume_text = extract_text(uploaded)
        except Exception as e:
            st.error(f"Could not read this PDF: {e}")
            st.stop()

    if len(resume_text) < 100:
        st.error("Very little text was found. The PDF may be a scanned image. Upload a text-based PDF.")
        st.stop()

    if len(resume_text) > MAX_RESUME_CHARS:
        st.info("Resume is long, so only the first part was reviewed.")
        resume_text = resume_text[:MAX_RESUME_CHARS]

    jd_text = jd.strip()
    if len(jd_text) > MAX_JD_CHARS:
        st.info("Job description is long, so only the first part was used.")
        jd_text = jd_text[:MAX_JD_CHARS]

    with st.spinner("Comparing resume with job description..."):
        try:
            chain = template | get_model(api_key)
            output = chain.invoke(
                {"title": title.strip(), "jd": jd_text, "resume": resume_text}
            ).content
        except Exception as e:
            msg = str(e)
            if "413" in msg or "429" in msg or "rate_limit" in msg:
                st.error("Rate limit reached. Wait a minute and try again.")
            else:
                st.error(f"Something went wrong: {msg}")
            st.stop()

    if not output.strip():
        st.error("The model returned an empty response. Please try again.")
        st.stop()

    score_match = re.search(r"Match Score:\s*(\d{1,3})\s*/\s*100", output)
    verdict_match = re.search(r"## Verdict\s*\n\s*\**\s*(SHORTLIST|BORDERLINE|REJECT)", output, re.I)

    col1, col2 = st.columns(2)
    if score_match:
        score = min(int(score_match.group(1)), 100)
        col1.metric("Match Score", f"{score}/100")
        st.progress(score / 100)
    if verdict_match:
        verdict = verdict_match.group(1).upper()
        if verdict == "SHORTLIST":
            col2.success("✅ Shortlist")
        elif verdict == "BORDERLINE":
            col2.warning("⚠️ Borderline")
        else:
            col2.error("❌ Reject")

    st.divider()
    st.markdown(output)
    st.download_button("Download review", output, file_name="resume_review.md", mime="text/markdown")

st.divider()
st.caption("Your resume and job description are sent to Groq's API for analysis and are not stored by this app.")