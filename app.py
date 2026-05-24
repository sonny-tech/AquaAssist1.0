import os
import base64
import streamlit as st
import pdfplumber
from docx import Document
from fpdf import FPDF
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ------------------ CONFIG ------------------

st.set_page_config(page_title="AquaAssist 2.0", layout="centered")
st.title("AquaAssist 2.0")
st.caption("Example: **'Tiny Tots Level 5 — Back Crawl, Front Crawl'**")

LEVELS_DIR = "levels"       # PDFs named after levels e.g. "Tiny Tots Level 5 Sting Rays Must Sees.pdf"
PROGRESSIONS_DIR = "progressions"  # Docx files named after skills e.g. "Back Crawl.docx"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------ FILE DISCOVERY ------------------

def get_all_progression_names():
    """Return list of skill names from docx filenames (without extension)."""
    if not os.path.exists(PROGRESSIONS_DIR):
        return []
    return [
        os.path.splitext(f)[0]
        for f in os.listdir(PROGRESSIONS_DIR)
        if f.lower().endswith(".docx")
    ]

def get_level_pdf_path(user_input):
    """Fuzzy match user input to a level PDF filename."""
    if not os.path.exists(LEVELS_DIR):
        return None, None
    normalized = user_input.lower()
    for f in os.listdir(LEVELS_DIR):
        if f.lower().endswith(".pdf"):
            level_name = os.path.splitext(f)[0].lower()
            if any(word in normalized for word in level_name.split() if len(word) > 3):
                return os.path.join(LEVELS_DIR, f), os.path.splitext(f)[0]
    return None, None

def get_must_sees_from_level(pdf_path):
    """Extract all must-see skill names from a level PDF."""
    must_sees = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                for line in text.split("\n"):
                    line = line.strip().lstrip("•").strip()
                    if line and not line.endswith(":"):  # skip category headers
                        must_sees.append(line)
    return must_sees


# ------------------ WORD2VEC MATCHING ------------------

@st.cache_resource
def build_word2vec_model():
    """Build Word2Vec model from all progression names."""
    skill_names = get_all_progression_names()
    if not skill_names:
        return None, []
    corpus = [simple_preprocess(name) for name in skill_names]
    model = Word2Vec(corpus, vector_size=50, window=3, min_count=1, workers=2, epochs=100)
    return model, skill_names

def get_sentence_vector(model, tokens):
    """Average word vectors to get a sentence vector."""
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

def match_skill(query, model, skill_names):
    """
    Match a user query to the closest skill name using:
    1. Exact match first
    2. Word2Vec cosine similarity as fallback
    """
    query_clean = query.strip().lower()

    # Exact match
    for skill in skill_names:
        if skill.lower() == query_clean:
            return skill

    # Partial match
    for skill in skill_names:
        if query_clean in skill.lower() or skill.lower() in query_clean:
            return skill

    # Word2Vec semantic match
    if model is None:
        return None

    query_tokens = simple_preprocess(query_clean)
    query_vec = get_sentence_vector(model, query_tokens).reshape(1, -1)

    best_skill = None
    best_score = -1

    for skill in skill_names:
        skill_tokens = simple_preprocess(skill.lower())
        skill_vec = get_sentence_vector(model, skill_tokens).reshape(1, -1)
        score = cosine_similarity(query_vec, skill_vec)[0][0]
        if score > best_score:
            best_score = score
            best_skill = skill

    # Only return if similarity is above threshold
    return best_skill if best_score > 0.4 else None


# ------------------ PROGRESSION PARSING ------------------

def get_progressions_for_skill(skill_name):
    """Read progressions list from the skill's docx file."""
    path = os.path.join(PROGRESSIONS_DIR, f"{skill_name}.docx")
    if not os.path.exists(path):
        return []
    doc = Document(path)
    progressions = []
    for para in doc.paragraphs:
        text = para.text.strip().lstrip("-").strip()
        if text:
            progressions.append(text)
    return progressions


# ------------------ PDF GENERATION ------------------

class LessonPlanPDF(FPDF):
    def header(self):
        self.set_font("Arial", "B", 14)
        self.set_text_color(31, 78, 121)  # Navy blue
        self.cell(0, 10, self.title, ln=True, align="C")
        self.set_draw_color(31, 78, 121)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Arial", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"AquaAssist 2.0 — Page {self.page_no()}", align="C")

def generate_lesson_plan_pdf(level_name, skills_and_progressions, output_path):
    pdf = LessonPDF()
    pdf.title = f"{level_name} — Lesson Plan"
    pdf.add_page()

    for skill, progressions in skills_and_progressions.items():
        # Skill header
        pdf.set_font("Arial", "B", 12)
        pdf.set_fill_color(214, 228, 240)
        pdf.set_text_color(31, 78, 121)
        pdf.cell(0, 8, skill, ln=True, fill=True)
        pdf.ln(1)

        # Progressions
        pdf.set_font("Arial", "", 10)
        pdf.set_text_color(26, 26, 26)
        if progressions:
            for i, prog in enumerate(progressions, start=1):
                pdf.cell(8)  # indent
                pdf.cell(0, 7, f"{i}. {prog}", ln=True)
        else:
            pdf.cell(8)
            pdf.set_text_color(150, 150, 150)
            pdf.cell(0, 7, "No progressions found for this skill.", ln=True)
            pdf.set_text_color(26, 26, 26)

        pdf.ln(3)

    pdf.output(output_path)


# Monkey-patch title onto FPDF since we set it manually
class LessonPDF(LessonPlanPDF):
    title = ""


# ------------------ PDF DISPLAY ------------------

def display_pdf(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    st.markdown(
        f"""
        <iframe
            src="data:application/pdf;base64,{b64}"
            width="100%"
            height="650"
            style="border:none; border-radius:8px;">
        </iframe>
        """,
        unsafe_allow_html=True,
    )


# ------------------ INPUT PARSING ------------------

def parse_user_input(user_input):
    """
    Split user input into level query and requested must-sees.
    Expected format: 'Level Name — Skill 1, Skill 2, Skill 3'
    Also handles 'Level Name: Skill 1, Skill 2' or 'Level Name Skill 1 Skill 2'
    """
    # Try splitting on dash or colon
    for delimiter in [" — ", " - ", ":"]:
        if delimiter in user_input:
            parts = user_input.split(delimiter, 1)
            level_query = parts[0].strip()
            skills_raw = [s.strip() for s in parts[1].split(",")]
            return level_query, skills_raw

    # Fallback: no delimiter, treat whole thing as level query, no specific skills
    return user_input.strip(), []


# ------------------ MAIN UI ------------------

model, skill_names = build_word2vec_model()

user_input = st.chat_input("Enter level and must-sees (e.g. 'Tiny Tots Level 5 — Back Crawl, Front Crawl')")

if user_input:
    level_query, requested_skills = parse_user_input(user_input)
    level_pdf_path, level_name = get_level_pdf_path(level_query)

    with st.chat_message("assistant"):

        if not level_pdf_path:
            st.error("Sorry — couldn't find a level matching that name.")
            if os.path.exists(LEVELS_DIR):
                available = [os.path.splitext(f)[0] for f in os.listdir(LEVELS_DIR) if f.endswith(".pdf")]
                st.write("**Available levels:**")
                for lvl in available:
                    st.write(f"- {lvl}")

        else:
            # If no skills specified, show all must-sees for that level
            if not requested_skills:
                st.info(f"No must-sees specified. Here are all must-sees for **{level_name}**:")
                must_sees = get_must_sees_from_level(level_pdf_path)
                for ms in must_sees:
                    st.write(f"- {ms}")
                st.write("Re-enter with specific must-sees to generate a lesson plan.")

            else:
                # Match each requested skill using Word2Vec
                matched_skills = {}
                unmatched = []

                with st.spinner("Matching skills..."):
                    for skill_query in requested_skills:
                        matched = match_skill(skill_query, model, skill_names)
                        if matched:
                            matched_skills[matched] = get_progressions_for_skill(matched)
                        else:
                            unmatched.append(skill_query)

                if unmatched:
                    st.warning(f"Couldn't match these skills: {', '.join(unmatched)}")

                if matched_skills:
                    # Generate PDF
                    safe_level = level_name.replace(" ", "_").replace("/", "-")
                    output_path = os.path.join(OUTPUT_DIR, f"{safe_level}_lesson_plan.pdf")

                    with st.spinner("Generating lesson plan..."):
                        generate_lesson_plan_pdf(level_name, matched_skills, output_path)

                    st.success(f"Lesson plan generated for **{level_name}**!")

                    # Display matched skills summary
                    st.write("**Included must-sees:**")
                    for skill in matched_skills:
                        st.write(f"- {skill}")

                    # Display PDF inline
                    display_pdf(output_path)

                    # Download button
                    with open(output_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Lesson Plan PDF",
                            data=f,
                            file_name=os.path.basename(output_path),
                            mime="application/pdf",
                        )
                else:
                    st.error("No skills could be matched. Please check your input and try again.")