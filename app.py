import streamlit as st
import tempfile
from operator import itemgetter
from dotenv import load_dotenv

# LangChain imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


# Streamlit Page Config
st.set_page_config(
    page_title="AI Resume Analyzer",
    layout="wide"
)

col1,col2=st.columns([1,10])

with col1:
    st.image("projects/ai resume.png", width=130)

with col2:
    st.markdown("## AI Resume Analyzer")
    st.caption("Upload your resume and compare it with a company job description.")


# Upload Resume
uploaded_file=st.file_uploader("Upload Resume (PDF)", type=["pdf"])


# Job Description Input
job_description=st.text_area(
    "Paste Job Description",
    placeholder="Paste the job description here and press Ctrl + Enter to submit.",
    height=200
)


# Function to format documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Analyze Button
if st.button("Analyze Resume"):

    if uploaded_file is None or job_description == "":
        st.warning("Please upload a resume and enter a job description.")
        st.stop()

    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        resume_path=tmp.name

    # Load Resume
    loader=PyPDFLoader(resume_path)
    documents=loader.load()

    # Split Documents
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks=splitter.split_documents(documents)

    # Embeddings
    embedding_model=OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        base_url="https://openrouter.ai/api/v1"
    )

    # Vector Store
    vs=FAISS.from_documents(
        chunks,
        embedding_model
    )

    retriever=vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4}
    )

    # Prompt
    prompt=PromptTemplate(
        template="""
You are an expert AI recruiter and ATS (Applicant Tracking System).

Analyze the candidate's resume using the provided context and compare it with the job description.

Resume Context:
{context}

Job Description:
{job_description}

Generate a professional resume evaluation report using the following format.

----------------------------------------
RESUME ANALYSIS REPORT
----------------------------------------

1. MATCH SCORE

Provide a percentage match score between the resume and the job description.

Example:
Match Score: 75%

----------------------------------------

2. MATCHING SKILLS

List the skills that match the job description.

Output format:

Skill: <Skill Name>
Evidence: <Where it appears in the resume>

Leave one blank line between each skill.

Example:

Skill: Python
Evidence: Listed under Programming Languages and used in ML projects.

Skill: Machine Learning
Evidence: Mentioned in project descriptions using Scikit-learn and XGBoost.

----------------------------------------

3. MISSING SKILLS

List the important skills required in the job description that are missing from the resume.

Format:

Skill: <Missing Skill>
Reason: <Why this skill is important for the role>

Leave one blank line between each skill.

----------------------------------------

4. RESUME IMPROVEMENT SUGGESTIONS

Provide actionable suggestions.

Format each suggestion like this:

Area: <Resume Section>
Suggestion: <Clear improvement advice>

Leave one blank line between suggestions.

----------------------------------------

5. FINAL RECOMMENDATION

Provide a hiring recommendation.

Recommendation: <Strong Hire / Hire / Conditional Hire / Not Hire>

Reason:
Short explanation (2–3 sentences).

----------------------------------------

Formatting Rules:
- DO NOT use Markdown tables
- DO NOT use "|" symbols
- Use structured blocks instead
- Keep spacing between items so they can be displayed as boxes in the UI
""",
        input_variables=["context", "job_description"]
    )

    # LLM
    llm=ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        model="nvidia/nemotron-3-nano-30b-a3b:free"
    )

    parser = StrOutputParser()

    # Build Context
    build_context={
        "context": itemgetter("job_description") | retriever | RunnableLambda(format_docs),
        "job_description": itemgetter("job_description")
    }

    ans_gen = prompt | llm | parser

    final_chain = build_context | ans_gen

    # Run Analysis
    with st.spinner("Analyzing Resume..."):
        result=final_chain.invoke({
            "job_description": job_description
        })

    # Show Result
    st.subheader("📊 Resume Analysis Report")
    st.markdown(result.replace("\n","<br>"), unsafe_allow_html=True)