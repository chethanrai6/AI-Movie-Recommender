"""
🎯 AI-Powered Movie Recommendation System
Using BERT/Sentence Transformers for intelligent semantic recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Sentence Transformers for AI-based embeddings
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    st.error("⚠️ Please install sentence-transformers: pip install sentence-transformers")

# ========================
# PAGE CONFIGURATION
# ========================
st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ========================
# CUSTOM CSS
# ========================
st.markdown("""
    <style>
    /* Hide sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }
    
    /* Main background - beige/tan theme */
    .main {
        background-color: #f5e6d3;
    }
    .stApp {
        background-color: #f5e6d3;
    }
    
    /* All text black */
    body, p, span, div, label, h1, h2, h3, h4, h5, h6 {
        color: #000000 !important;
    }
    
    /* Header styling */
    h1 {
        color: #000000 !important;
        text-align: center;
        font-size: 2.5em;
        margin-bottom: 5px;
        font-weight: 700;
    }
    h2, h3 {
        color: #000000 !important;
    }
    
    /* Info badges */
    .info-badge {
        background-color: #f5e6d3;
        color: #000000 !important;
        padding: 8px 16px;
        border-radius: 25px;
        display: inline-block;
        margin: 5px;
        border: 1px solid #d4a574;
        font-size: 0.9em;
    }
    
    /* Success box for loaded movies */
    .success-box {
        background-color: #ffffff;
        color: #000000 !important;
        padding: 12px;
        border-radius: 10px;
        text-align: left;
        margin: 20px 0;
        border-left: 4px solid #5a8f3a;
    }
    
    /* Movie card styling */
    .movie-card {
        background-color: #fff;
        padding: 20px;
        border-radius: 12px;
        margin: 15px 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #d4a574;
    }
    .movie-card h3, .movie-card p {
        color: #000000 !important;
    }
    
    /* Metric boxes */
    .metric-box {
        background-color: #fff;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
        border: 1px solid #e8d4b8;
    }
    .metric-box h3 {
        color: #000000 !important;
        margin: 5px 0;
        font-size: 1.5em;
    }
    .metric-box p {
        color: #000000 !important;
        margin: 0;
        font-size: 0.9em;
    }
    
    /* Genre tags */
    .genre-tag {
        background-color: #e8d4b8;
        color: #000000 !important;
        padding: 5px 12px;
        border-radius: 15px;
        display: inline-block;
        margin: 3px;
        font-size: 0.85em;
    }
    
    /* Button styling */
    .stButton>button {
        background-color: #c9a77c;
        color: #000000 !important;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-size: 15px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #b8926a;
        box-shadow: 0 4px 12px rgba(107, 68, 35, 0.2);
    }
    
    /* Input fields */
    .stTextInput>div>div>input,
    .stSelectbox>div>div>select {
        background-color: #fff;
        color: #000000 !important;
        border: 1px solid #d4a574;
        border-radius: 8px;
    }
    
    /* Slider styling */
    .stSlider>div>div>div>div {
        background-color: #c9a77c;
    }
    
    /* Radio buttons */
    .stRadio>div {
        background-color: #f5e6d3;
        padding: 10px;
        border-radius: 8px;
    }
    .stRadio label {
        color: #000000 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #fff;
        color: #000000 !important;
        border-radius: 8px;
        border: 1px solid #e8d4b8;
    }
    
    /* Labels */
    label {
        color: #000000 !important;
    }
    </style>
""", unsafe_allow_html=True)

# ========================
# AI MODEL SETUP
# ========================

EMBEDDINGS_FILE = 'movie_embeddings.pkl'
MODEL_NAME = 'all-MiniLM-L6-v2'  # Fast and accurate BERT-based model

@st.cache_resource
def load_ai_model():
    """Load the Sentence Transformer AI model"""
    if not TRANSFORMERS_AVAILABLE:
        return None
    try:
        model = SentenceTransformer(MODEL_NAME)
        return model
    except Exception as e:
        st.error(f"Error loading AI model: {str(e)}")
        return None


@st.cache_data
def load_data(file_path='Trending_Movies.csv'):
    """Load and preprocess movie data"""
    try:
        df = pd.read_csv(file_path)
        
        # Clean data
        df['overview'] = df['overview'].fillna('')
        df['title'] = df['title'].fillna('Unknown')
        df['original_language'] = df['original_language'].fillna('en')
        df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce').fillna(0)
        df['vote_average'] = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0)
        df['vote_count'] = pd.to_numeric(df['vote_count'], errors='coerce').fillna(0)
        df['release_date'] = df['release_date'].fillna('')
        
        # Extract year
        df['release_year'] = df['release_date'].apply(lambda x: int(str(x).split('-')[0]) if x and '-' in str(x) else 0)
        
        # Remove duplicates
        df = df.drop_duplicates(subset='title', keep='first')
        
        # Filter out movies with no overview
        df = df[df['overview'].str.len() > 0].reset_index(drop=True)
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None


def compute_embeddings(df, model):
    """Compute AI embeddings for all movie overviews"""
    
    # Check if embeddings already exist
    if os.path.exists(EMBEDDINGS_FILE):
        try:
            with open(EMBEDDINGS_FILE, 'rb') as f:
                embeddings = pickle.load(f)
            if len(embeddings) == len(df):
                return embeddings
        except:
            pass
    
    # Compute new embeddings
    st.info("🧠 Computing AI embeddings for all movies... This may take a few minutes on first run.")
    progress_bar = st.progress(0)
    
    # Process in batches for efficiency
    batch_size = 32
    embeddings = []
    
    for i in range(0, len(df), batch_size):
        batch = df['overview'].iloc[i:i+batch_size].tolist()
        batch_embeddings = model.encode(batch, show_progress_bar=False)
        embeddings.extend(batch_embeddings)
        progress_bar.progress(min((i + batch_size) / len(df), 1.0))
    
    embeddings = np.array(embeddings)
    
    # Save embeddings for future use
    try:
        with open(EMBEDDINGS_FILE, 'wb') as f:
            pickle.dump(embeddings, f)
        st.success("✅ Embeddings computed and saved!")
    except:
        st.warning("Could not save embeddings to disk")
    
    progress_bar.empty()
    return embeddings


def extract_genres(overview):
    """Extract genre keywords from overview"""
    genre_keywords = {
        'Action': ['action', 'fight', 'battle', 'war', 'combat', 'chase', 'explosion'],
        'Horror': ['horror', 'scary', 'terror', 'demon', 'ghost', 'haunted', 'possessed', 'evil', 'creature'],
        'Comedy': ['comedy', 'funny', 'hilarious', 'humor', 'laugh'],
        'Romance': ['love', 'romance', 'relationship', 'romantic', 'couple'],
        'Sci-Fi': ['space', 'alien', 'future', 'science', 'technology', 'robot', 'time travel'],
        'Thriller': ['thriller', 'suspense', 'mystery', 'detective', 'crime', 'murder'],
        'Drama': ['drama', 'emotional', 'life', 'family', 'struggle'],
        'Fantasy': ['magic', 'wizard', 'fantasy', 'mythical', 'supernatural'],
        'Adventure': ['adventure', 'journey', 'quest', 'explore', 'discover']
    }
    
    overview_lower = overview.lower()
    detected_genres = []
    
    for genre, keywords in genre_keywords.items():
        if any(keyword in overview_lower for keyword in keywords):
            detected_genres.append(genre)
    
    return detected_genres if detected_genres else ['General']


# ========================
# RECOMMENDATION ENGINE
# ========================

def get_ai_recommendations(movie_title, df, embeddings, model, filters, top_n=10):
    """Get AI-powered recommendations based on semantic similarity"""
    
    # Find the movie
    movie_matches = df[df['title'].str.lower() == movie_title.lower()]
    
    if len(movie_matches) == 0:
        # Try fuzzy matching
        movie_matches = df[df['title'].str.contains(movie_title, case=False, na=False)]
        if len(movie_matches) == 0:
            return None, "Movie not found. Please try another title."
    
    seed_movie = movie_matches.iloc[0]
    seed_idx = seed_movie.name
    
    # Get embedding for seed movie
    seed_embedding = embeddings[seed_idx].reshape(1, -1)
    
    # Compute similarities with all movies
    similarities = cosine_similarity(seed_embedding, embeddings)[0]
    
    # Create results dataframe
    results_df = df.copy()
    results_df['similarity_score'] = similarities
    
    # Exclude the seed movie itself
    results_df = results_df[results_df.index != seed_idx]
    
    # Apply filters
    if filters['language'] and filters['language'] != 'All':
        results_df = results_df[results_df['original_language'] == filters['language']]
    
    if filters['year_range']:
        min_year, max_year = filters['year_range']
        results_df = results_df[
            (results_df['release_year'] >= min_year) & 
            (results_df['release_year'] <= max_year)
        ]
    
    if filters['min_rating']:
        results_df = results_df[results_df['vote_average'] >= filters['min_rating']]
    
    if filters['min_popularity']:
        results_df = results_df[results_df['popularity'] >= filters['min_popularity']]
    
    if filters['genre'] and filters['genre'] != 'All':
        # Filter by genre in overview
        genre_keywords = {
            'Horror': ['horror', 'scary', 'terror', 'demon', 'ghost', 'haunted'],
            'Action': ['action', 'fight', 'battle', 'war', 'combat'],
            'Comedy': ['comedy', 'funny', 'hilarious', 'humor'],
            'Sci-Fi': ['space', 'alien', 'future', 'science', 'robot'],
            'Romance': ['love', 'romance', 'relationship', 'romantic'],
            'Thriller': ['thriller', 'suspense', 'mystery', 'crime'],
            'Drama': ['drama', 'emotional', 'life', 'family'],
            'Fantasy': ['magic', 'wizard', 'fantasy', 'mythical'],
            'Adventure': ['adventure', 'journey', 'quest', 'explore']
        }
        
        if filters['genre'] in genre_keywords:
            keywords = genre_keywords[filters['genre']]
            results_df = results_df[
                results_df['overview'].str.lower().str.contains('|'.join(keywords), na=False)
            ]
    
    # Sort by similarity and get top N
    recommendations = results_df.nlargest(top_n, 'similarity_score')
    
    # Add genre detection
    recommendations['detected_genres'] = recommendations['overview'].apply(extract_genres)
    
    return recommendations, None


# ========================
# MAIN APP
# ========================

def main():
    # Header
    st.markdown("""
        <div style='text-align: center; margin-bottom: 25px;'>
            <div style='display: inline-flex; align-items: center; gap: 10px;'>
                <span style='font-size: 2.5em;'>🎯</span>
                <h1 style='display: inline; margin: 0;'>AI-Powered Movie Recommender</h1>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <span class='info-badge'>⭕ Type moviye name</span>
            <span class='info-badge'>🧠 Semantic Understanding</span>
            <span class='info-badge'>💚 Intelligent Recommendations</span>
        </div>
    """, unsafe_allow_html=True)
    
    # Check if transformers available
    if not TRANSFORMERS_AVAILABLE:
        st.error("❌ Sentence Transformers not installed. Please run: pip install sentence-transformers")
        st.stop()
    
    # Load AI model
    with st.spinner("🤖 Loading AI model..."):
        model = load_ai_model()
    
    if model is None:
        st.error("Failed to load AI model")
        st.stop()
    
    # Load data
    with st.spinner("📊 Loading movie database..."):
        df = load_data('Trending_Movies.csv')
    
    if df is None:
        st.stop()
    
    # Compute embeddings
    if 'embeddings' not in st.session_state:
        with st.spinner("🧠 Computing AI embeddings..."):
            embeddings = compute_embeddings(df, model)
            st.session_state['embeddings'] = embeddings
    else:
        embeddings = st.session_state['embeddings']
    
    # Horizontal Filters Layout
    st.markdown("---")
    
    # Search section
    col1, col2 = st.columns([1, 2])
    with col1:
        search_mode = st.radio("Search by:", ["Type movie name", "Select a movie:"])
    with col2:
        if search_mode == "Type movie name":
            movie_title = st.text_input(
                "Enter movie name:",
                placeholder="e.g., Avengers: Age of Ultron"
            )
        else:
            movie_list = sorted(df['title'].tolist())
            movie_title = st.selectbox(
                "Select a movie:",
                [""] + movie_list,
                key="movie_select"
            )
    
    st.markdown("---")
    
    # Filter row 1
    col1, col2, col3 = st.columns(3)
    with col1:
        languages = ['All'] + sorted(df['original_language'].unique().tolist())
        language = st.selectbox("Language:", languages)
    with col2:
        genres = ['All', 'Horror', 'Action', 'Comedy', 'Sci-Fi', 'Romance', 
                 'Thriller', 'Drama', 'Fantasy', 'Adventure']
        genre = st.selectbox("Genre:", genres)
    with col3:
        min_year = int(df['release_year'].min()) if df['release_year'].min() > 0 else 1900
        max_year = int(df['release_year'].max()) if df['release_year'].max() > 0 else 2025
        year_range = st.slider(
            "Release Year",
            min_year, max_year,
            (1960, 2023)
        )
    
    # Filter row 2
    col1, col2, col3 = st.columns(3)
    with col1:
        min_rating = st.slider("Minimum Rating:", 0.0, 10.0, 0.0, 0.1)
    with col2:
        min_popularity = st.slider("Minimum Rosing:", 0.0, 10.0, 0.0, 0.1)
    with col3:
        top_n = st.slider("Number of Recommendations", 5, 20, 10)
    
    # Search button
    search_button = st.button("Get AI Recommendations", use_container_width=True)
    
    # Main content
    if search_button and movie_title:
        
        # Prepare filters
        filters = {
            'language': language,
            'genre': genre,
            'year_range': year_range,
            'min_rating': min_rating,
            'min_popularity': min_popularity
        }
        
        with st.spinner("🤖 AI is analyzing movie similarities..."):
            recommendations, error = get_ai_recommendations(
                movie_title, df, embeddings, model, filters, top_n
            )
        
        if error:
            st.error(error)
        else:
            # Display seed movie
            seed_movie_df = df[df['title'].str.lower() == movie_title.lower()]
            if len(seed_movie_df) == 0:
                # Try to find the movie from recommendations (fuzzy match case)
                seed_movie_df = df[df['title'].str.contains(movie_title, case=False, na=False)]
            
            if len(seed_movie_df) == 0:
                st.error(f"Could not find movie '{movie_title}' in the database.")
                st.stop()
            
            seed_movie = seed_movie_df.iloc[0]
            
            st.markdown("---")
            st.subheader(f"🎬 You Watched: {seed_movie['title']}")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown(f"""
                    <div class='metric-box'>
                        <h3>⭐ {seed_movie['vote_average']}/10</h3>
                        <p>Rating</p>
                    </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                    <div class='metric-box'>
                        <h3>📅 {int(seed_movie['release_year'])}</h3>
                        <p>Year</p>
                    </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                    <div class='metric-box'>
                        <h3>🔥 {seed_movie['popularity']:.1f}</h3>
                        <p>Popularity</p>
                    </div>
                """, unsafe_allow_html=True)
            with col4:
                st.markdown(f"""
                    <div class='metric-box'>
                        <h3>🗣️ {seed_movie['original_language'].upper()}</h3>
                        <p>Language</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with st.expander("📝 Overview"):
                st.write(seed_movie['overview'])
            
            # Display recommendations
            st.markdown("---")
            st.subheader(f"🎯 Top {len(recommendations)} AI Recommendations")
            st.markdown("*Based on semantic similarity of plot and themes*")
            
            for i, (idx, movie) in enumerate(recommendations.iterrows(), 1):
                similarity_pct = movie['similarity_score'] * 100
                
                st.markdown(f"""
                    <div class='movie-card'>
                        <h3 style='margin-top: 0; color: #6b4423;'>#{i}. {movie['title']} ({int(movie['release_year'])})</h3>
                        <p style='color: #8b6f47;'>
                            <strong>Match Score:</strong> {similarity_pct:.1f}% | 
                            <strong>Rating:</strong> {movie['vote_average']}/10 | 
                            <strong>Language:</strong> {movie['original_language'].upper()}
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Genre tags
                genres_html = " ".join([f"<span class='genre-tag'>{g}</span>" for g in movie['detected_genres']])
                st.markdown(f"<div style='margin: -10px 0 15px 0;'>{genres_html}</div>", unsafe_allow_html=True)
                
                # Overview
                with st.expander(f"📖 Read Overview"):
                    st.write(movie['overview'])
            
            # Download recommendations
            if len(recommendations) > 0:
                csv = recommendations[['title', 'release_year', 'vote_average', 'popularity', 
                                      'similarity_score', 'overview']].to_csv(index=False)
                st.download_button(
                    label="📥 Download Recommendations (CSV)",
                    data=csv,
                    file_name=f"recommendations_{movie_title.replace(' ', '_')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
    
    elif not movie_title:
        # Welcome screen - minimal like in the image
        st.markdown("""
            <div style='text-align: center; padding: 100px 50px;'>
                <h2 style='color: #000000;'>👆 Select a movie above to get AI-powered recommendations</h2>
            </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #000000; padding: 20px; background-color: #f5e6d3;'>
            <p style='margin: 5px 0; color: #000000;'>Powered by BERT AI | Sentence Transformers) | Semantic Movie Recommendations | Intelligent Plot Analysis</p>
            <p style='font-size: 0.85em; margin: 5px 0; color: #000000;'>Model: all-MiniLM-L6-v2 | Uses cosine similarity on 384-dimensional embeddings</p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
