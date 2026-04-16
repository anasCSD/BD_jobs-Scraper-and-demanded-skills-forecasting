from flask import Flask, request, jsonify
import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Allow all origins
# -------------------------------
# Load jobs from SQLite safely
# -------------------------------
def load_jobs():
    # Use relative path: jobs.db is assumed in parent folder
    db_path = os.path.join(os.path.dirname(__file__), "..", "jobs.db")
    
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at {db_path}")
    
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM jobs", conn)
    conn.close()
    
    # Ensure columns exist
    for col in ['title', 'skills', 'company']:
        if col not in df.columns:
            df[col] = ""
    
    # Combine title + skills for similarity
    df['combined'] = df['title'].fillna('') + " " + df['skills'].fillna('')
    
    return df

df = load_jobs()

# -------------------------------
# TF-IDF vectorization
# -------------------------------
tfidf = TfidfVectorizer()
job_vectors = tfidf.fit_transform(df['combined'])

# -------------------------------
# API Endpoint
# -------------------------------
@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        data = request.get_json(force=True)
        user_profile = data.get('profile', "").strip()

        if not user_profile:
            return jsonify({"error": "Profile text is required"}), 400

        # Transform user profile
        user_vector = tfidf.transform([user_profile])

        # Compute similarity
        similarity = cosine_similarity(user_vector, job_vectors)
        top_indices = similarity[0].argsort()[::-1][:5]

        # Prepare results
        results = df.iloc[top_indices][['title','company','skills']].to_dict(orient='records')

        return jsonify({"recommendations": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------------
# Run the app
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)