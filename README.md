# 🎬 Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Live-brightgreen?style=for-the-badge)

> An ML-powered Movie Recommendation System that suggests similar movies based on your selection using Content-Based Filtering with Cosine Similarity — built in 1 day as part of my 30-Day AI/ML Challenge!

---

## 🎯 What It Does

- Select any movie from **200+ movies** (Hollywood + Bollywood)
- Instantly get **6 similar movie recommendations**
- Shows genre tags for every recommendation
- Works across all genres — Action, Romance, Horror, Sci-Fi, Animation and more!

---

## 🖥️ Demo

| Select Movie | Get Recommendations |
|---|---|
| 🎬 Choose from dropdown | 🍿 6 similar movies instantly |
| Covers all genres | Hollywood + Bollywood |

---

## 🧠 How It Works

```
User selects a movie
        ↓
Movie tags extracted (genre + keywords + description)
        ↓
TF-IDF Vectorization (convert text to numbers)
        ↓
Cosine Similarity calculated between all movies
        ↓
Top 6 most similar movies returned
        ↓
Displayed with genre tags
```

---

## 🎭 Movie Genres Covered

| Genre | Examples |
|-------|---------|
| 🦸 Action & Superhero | Dark Knight, Avengers, John Wick |
| 🚀 Sci-Fi | Interstellar, Dune, The Matrix |
| 🔍 Crime & Thriller | Godfather, Pulp Fiction, Parasite |
| 💕 Romance | Titanic, The Notebook, La La Land |
| 👻 Horror | Get Out, Conjuring, Hereditary |
| 🎨 Animation | Spirited Away, Toy Story, Frozen |
| 🏏 Sport | Dangal, Lagaan, Rocky |
| 🎭 Bollywood | 3 Idiots, RRR, KGF, Bahubali |
| ⚔️ War | Dunkirk, Saving Private Ryan, 1917 |
| 😂 Comedy | The Hangover, Home Alone, Shrek |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core programming language |
| Pandas | Data handling |
| scikit-learn | TF-IDF Vectorizer + Cosine Similarity |
| Streamlit | Interactive web interface |

---

## 📊 Model Details

| Detail | Info |
|--------|------|
| Algorithm | Content-Based Filtering |
| Similarity Metric | Cosine Similarity |
| Vectorizer | TF-IDF (Term Frequency-Inverse Document Frequency) |
| Total Movies | 200+ |
| Genres Covered | 10+ |
| Recommendations | Top 6 per movie |

---

## 🚀 How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/uditnarayanmohanty1-tech/movie-recommender.git
cd movie-recommender
```

**2. Install dependencies**
```bash
pip install pandas scikit-learn streamlit
```

**3. Run the app**
```bash
python -m streamlit run app.py
```

**4. Open in browser**
```
http://localhost:8501
```

---

## 📁 Project Structure

```
movie-recommender/
│
├── app.py              ← Main application + dataset + model
├── requirements.txt    ← Python dependencies
├── .gitignore          ← Git ignore file
└── README.md           ← Project documentation
```

---

## 🧪 Try These Movies

**Hollywood:**
- The Dark Knight → expects similar crime/action movies
- Interstellar → expects similar space/sci-fi movies
- The Notebook → expects similar romance movies

**Bollywood:**
- 3 Idiots → expects similar college/comedy movies
- Bahubali The Beginning → expects similar epic/action movies
- Dangal → expects similar sport/biography movies

---

## 📅 30-Day AI/ML Challenge

This is **Day 4** of my 30-Day AI/ML Project Challenge!

| Day | Project | Tech |
|-----|---------|------|
| Day 1 | 📱 Spam SMS Detector | Naive Bayes + TF-IDF |
| Day 2 | 🎓 Student Grade Predictor | Linear Regression |
| Day 3 | 🧠 AI Quiz Generator | Groq API + LLaMA 3 |
| Day 4 | 🎬 Movie Recommender | Cosine Similarity ← You are here |

---

## 👨‍💻 Author

**Udit Narayan Mohanty**
- 🎓 BTech CSE (AI/ML)
- 🐙 GitHub: [@uditnarayanmohanty1-tech](https://github.com/uditnarayanmohanty1-tech)

---

⭐ **Star this repo if you found it helpful!**

> *"Every day is a new project. Every project is a new skill."*
