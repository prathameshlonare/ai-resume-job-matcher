# AI-Based Resume-Job Description Matcher

**Author:** Prathamesh Jaydeo Lonare  
**Institution:** Rajiv Gandhi College of Engineering, Research & Technology, Chandrapur  
**Program:** B.Tech, Computer Science & Engineering  
**Project:** AICTE MS Elevate Internship - January 2026

---

## 📋 Overview

This project uses machine learning and semantic embeddings to predict compatibility between resumes and job descriptions. The model is trained on 1,200+ real job postings and achieves high accuracy in matching candidates to suitable roles.

---

## 🗂️ File Structure

```
ai-resume-job-matcher/
├── app.py                              # Streamlit web application
├── model.pkl                           # Trained ML model (required)
├── job_title_des.csv                   # Training dataset (1200+ job postings)
├── AI_Based_Resume_Job_Description_Matcher.ipynb  # Model training notebook
├── requirements.txt                    # Python dependencies
├── sample_resume.txt                   # Sample resume file
└── README.md                           # This file
```

---

## 🚀 Quick Start

### 1. Clone & Install Dependencies

```bash
# Clone the repository
git clone <your-repo-url>
cd ai-resume-job-matcher

# Install required packages
pip install -r requirements.txt
```

**Required packages:**
- streamlit
- sentence-transformers
- scikit-learn
- pandas
- numpy
- joblib

---

### 2. Download or Train Model

**Option A: Download Pre-trained Model**
Download `model.pkl` from the releases section and place it in the project root.

**Option B: Train Your Own Model**
```bash
# Open and run the Jupyter notebook
jupyter notebook AI_Based_Resume_Job_Description_Matcher.ipynb

# The model will be saved as model.pkl automatically
```

---

### 3. Run the Application

```bash
# Start Streamlit app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📖 How to Use

1. **Enter Resume:** Paste your resume text in the left text area
2. **Enter Job Description:** Paste the job description in the right text area
3. **Click "Calculate Match Score"**

The app will display:
- **Match Score (0-100%)** - Predicted compatibility
- **Skills in Resume** - Detected technical skills
- **Skills in Job** - Required skills from job posting
- **Missing Keywords** - Skills to add to your resume

---

## 🔧 How It Works

1. **Semantic Embeddings:** Uses `all-MiniLM-L6-v2` to convert text to vectors
2. **Feature Extraction:** Computes cosine similarity & Euclidean distance
3. **ML Prediction:** Logistic Regression classifier predicts match probability

---

## 📊 Model Performance

- **Accuracy:** ~90%
- **AUC-ROC:** ~95%
- **Training Data:** 1,200+ job postings

---

## 📝 License

This project is for educational purposes as part of AICTE MS Elevate Internship.

---

## 🙋‍♂️ Author

**Prathamesh Jaydeo Lonare**  
B.Tech CSE, Rajiv Gandhi College of Engineering, Research & Technology, Chandrapur
