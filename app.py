# =============================================================================
# AI-Based Resume-Job Description Matcher
# =============================================================================
# Author: Prathamesh Jaydeo Lonare
# Institution: Rajiv Gandhi College of Engineering, Research & Technology, Chandrapur
# Program: B.Tech, Computer Science & Engineering
# Purpose: AICTE MS Elevate Internship Project Submission – January 2026
# =============================================================================

# Import required libraries
import numpy as np                              # For numerical operations
import streamlit as st                          # For creating web UI
from sentence_transformers import SentenceTransformer  # For semantic embeddings
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances  # For similarity calculations
import joblib                                   # For loading trained model
import os                                       # For file operations
import re                                       # For text processing

# =============================================================================
# Page Configuration
# =============================================================================
st.set_page_config(
    page_title="AI Resume-Job Matcher",
    page_icon="📄",
    layout="wide"
)

# =============================================================================
# Technical Skills Database
# =============================================================================
# Comprehensive list of skills categorized by domain for extraction
TECHNICAL_SKILLS = {
    "programming_languages": ["python", "java", "javascript", "c++", "c#", "ruby", 
                              "go", "rust", "typescript", "php", "swift", "kotlin", 
                              "scala", "r", "matlab", "perl", "sql", "bash", "shell"],
    
    "web_technologies": ["html", "css", "react", "angular", "vue", "node.js", 
                         "nodejs", "express", "django", "flask", "spring", 
                         "asp.net", "rest api", "graphql", "bootstrap", "tailwind"],
    
    "databases": ["mysql", "postgresql", "mongodb", "redis", "oracle", "sqlite", 
                  "elasticsearch", "cassandra", "firebase", "dynamodb", "sql server", "nosql"],
    
    "cloud_devops": ["aws", "azure", "gcp", "docker", "kubernetes", "k8s", 
                      "jenkins", "terraform", "ansible", "ci/cd", "git", 
                      "github", "gitlab", "devops"],
    
    "data_science_ml": ["machine learning", "deep learning", "tensorflow", "pytorch", 
                        "keras", "scikit-learn", "sklearn", "pandas", "numpy", 
                        "nlp", "computer vision", "neural networks", "data analysis", 
                        "data visualization", "tableau", "power bi", "statistics"],
    
    "frameworks": ["scikit", "keras", "pytorch", "tensorflow", "flask", "django", 
                   "fastapi", "spring", "laravel", "rails", ".net"],
    
    "tools": ["jupyter", "vscode", "eclipse", "intellij", "postman", "jira", 
              "confluence", "slack", "excel", "powerpoint", "word"],
    
    "soft_skills": ["leadership", "communication", "teamwork", "problem-solving", 
                    "analytical", "time management", "adaptability", "creativity", 
                    "collaboration", "project management", "agile", "scrum"]
}

# =============================================================================
# Function: Extract Skills from Text
# =============================================================================
def extract_skills(text):
    """
    Extract technical skills from given text by matching against predefined skill list.
    
    Parameters:
        text (str): Input text to search for skills
        
    Returns:
        dict: Dictionary of found skills categorized by domain
    """
    text_lower = text.lower()  # Convert to lowercase for matching
    found_skills = {}
    
    # Search for each skill category
    for category, skills in TECHNICAL_SKILLS.items():
        found_skills[category] = []
        for skill in skills:
            if skill in text_lower:
                found_skills[category].append(skill)
    
    # Return only categories with found skills
    return {k: v for k, v in found_skills.items() if v}

# =============================================================================
# Function: Get Missing Keywords
# =============================================================================
def get_missing_keywords(resume_skills, job_skills):
    """
    Find skills mentioned in job description but not in resume.
    
    Parameters:
        resume_skills (dict): Skills found in resume
        job_skills (dict): Skills found in job description
        
    Returns:
        list: List of missing skills
    """
    # Combine all skills from resume
    all_resume = set()
    for skills in resume_skills.values():
        all_resume.update(skills)
    
    # Combine all skills from job description
    all_job = set()
    for skills in job_skills.values():
        all_job.update(skills)
    
    # Return skills in job but not in resume
    return list(all_job - all_resume)

# =============================================================================
# Function: Load Trained Model and Embedder
# =============================================================================
@st.cache_resource
def load_model():
    """
    Load the trained ML model and sentence transformer embedder.
    Uses @st.cache_resource to prevent reloading on every interaction.
    
    Returns:
        tuple: (trained_model, sentence_embedder)
    """
    model = joblib.load('model.pkl')  # Load trained classifier
    embedder = SentenceTransformer('all-MiniLM-L6-v2')  # Load sentence transformer
    return model, embedder

# =============================================================================
# Main Application Layout
# =============================================================================

# Application Title
st.title("📄 AI-Based Resume-Job Description Matcher")

# Project Description
st.markdown("""
This tool uses a machine learning model trained on **1,200+ real job postings** to predict compatibility 
between your resume and a job description using semantic similarity.
""")

# =============================================================================
# Input Section - Two Column Layout
# =============================================================================
col1, col2 = st.columns([1, 1])

# Resume Input
with col1:
    resume_text = st.text_area(
        "📄 Paste Your Resume (Text Only)",
        placeholder="Example: Skilled in Python, machine learning, and data analysis. Experienced with scikit-learn and pandas...",
        height=250,
        key="resume"
    )

# Job Description Input
with col2:
    job_description = st.text_area(
        "💼 Paste Job Description",
        placeholder="Example: We seek a candidate proficient in NLP, Python, and TensorFlow for an ML internship...",
        height=250,
        key="job"
    )

# =============================================================================
# Calculate Match Score Button
# =============================================================================
if st.button("🎯 Calculate Match Score", type="primary", use_container_width=True):
    
    # Validate inputs
    if not resume_text.strip() or not job_description.strip():
        st.warning("⚠️ Please enter both your resume and the job description.")
    else:
        with st.spinner("Analyzing..."):
            try:
                # Step 1: Load the trained model and embedder
                model, embedder = load_model()
                
                # Step 2: Generate semantic embeddings for resume and job description
                resume_emb = embedder.encode([resume_text], show_progress_bar=False)[0]
                job_emb = embedder.encode([job_description], show_progress_bar=False)[0]
                
                # Step 3: Calculate similarity features
                cos_sim = cosine_similarity([resume_emb], [job_emb])[0][0]
                euc_dist = euclidean_distances([resume_emb], [job_emb])[0][0]
                
                # Step 4: Prepare feature vector (same format as training)
                X = np.array([[cos_sim, euc_dist]])
                
                # Step 5: Get prediction probability from trained model
                proba = model.predict_proba(X)[0][1]
                score = round(proba * 100, 2)
                
                # =================================================================
                # Display Results Section
                # =================================================================
                st.divider()
                
                # Score Display with Visual Indicator
                result_col1, result_col2 = st.columns([1, 2])
                
                with result_col1:
                    st.metric("Match Score", f"{score}%")
                    progress_val = score / 100
                    st.progress(progress_val)
                    
                    # Display match quality indicator
                    if score >= 80:
                        st.balloons()
                        st.success("🌟 Excellent Match!")
                    elif score >= 60:
                        st.success("✅ Good Match")
                    elif score >= 40:
                        st.warning("🔸 Moderate Match")
                    else:
                        st.error("⚠️ Low Match")
                
                with result_col2:
                    # Display recommendation based on score
                    if score >= 80:
                        st.markdown("**Recommendation:** Your profile strongly aligns with this role. Highly recommended to apply!")
                    elif score >= 60:
                        st.markdown("**Recommendation:** You meet many key requirements. Consider applying.")
                    elif score >= 40:
                        st.markdown("**Recommendation:** Some alignment exists, but upskilling may help.")
                    else:
                        st.markdown("**Recommendation:** Your current profile doesn't strongly align with this role.")
                
                st.divider()
                
                # =================================================================
                # Skills Analysis Section
                # =================================================================
                resume_skills = extract_skills(resume_text)
                job_skills = extract_skills(job_description)
                missing_keywords = get_missing_keywords(resume_skills, job_skills)
                
                # Display skills in two columns
                skills_col1, skills_col2 = st.columns(2)
                
                with skills_col1:
                    st.subheader("✅ Skills in Your Resume")
                    if resume_skills:
                        for category, skills in resume_skills.items():
                            if skills:
                                st.markdown(f"**{category.replace('_', ' ').title()}:**")
                                st.write(", ".join(skills))
                    else:
                        st.info("No technical skills detected in resume.")
                
                with skills_col2:
                    st.subheader("💼 Skills in Job Description")
                    if job_skills:
                        for category, skills in job_skills.items():
                            if skills:
                                st.markdown(f"**{category.replace('_', ' ').title()}:**")
                                st.write(", ".join(skills))
                    else:
                        st.info("No technical skills detected in job description.")
                
                st.divider()
                
                # =================================================================
                # Missing Keywords Section
                # =================================================================
                st.subheader("🔑 Missing Keywords")
                if missing_keywords:
                    st.warning(f"**{len(missing_keywords)} skills from job description not found in your resume:**")
                    for kw in missing_keywords:
                        st.markdown(f"- {kw}")
                else:
                    st.success("🎉 Great! Your resume covers all the key skills mentioned in the job description!")
                    
            except Exception as e:
                st.error(f"❌ Processing error: {str(e)}")

# =============================================================================
# Example Inputs Section
# =============================================================================
with st.expander("📌 Example Inputs"):
    st.markdown("""
    **Example 1 - ML Intern:**
    - Resume: "Experienced in Python, machine learning, NLP, and data preprocessing. Built classification models using scikit-learn and TensorFlow."
    - Job: "Looking for an ML Intern with strong Python skills and experience in NLP and model evaluation."
    
    **Example 2 - Frontend Developer:**
    - Resume: "Proficient in JavaScript, React, and Node.js. Developed full-stack web applications with REST APIs."
    - Job: "Hiring a Frontend Developer skilled in React, responsive design, and modern JavaScript."
    """)

# =============================================================================
# Footer
# =============================================================================
st.divider()
st.caption("🎓 AICTE MS Elevate Internship Project | B.Tech CSE | Prathamesh Jaydeo Lonare")

# =============================================================================
# Sidebar - Model Status
# =============================================================================
if __name__ == "__main__":
    if os.path.exists('model.pkl'):
        st.sidebar.success("✅ Model loaded successfully!")
    else:
        st.sidebar.warning("⚠️ Warning: model.pkl not found.")
