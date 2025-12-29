# 🎯 AI-Powered Movie Recommender

An intelligent movie recommendation system powered by **BERT AI** and **Sentence Transformers**. This application uses deep learning to understand movie plots semantically and provide highly accurate recommendations based on content similarity.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![BERT](https://img.shields.io/badge/AI-BERT-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🌟 Features

- 🧠 **BERT-Powered AI**: Uses `all-MiniLM-L6-v2` model for semantic understanding
- 🎯 **Intelligent Recommendations**: Analyzes movie plots with 384-dimensional embeddings
- 🔍 **Dual Search Mode**: Type movie name or select from dropdown
- 🎚️ **Advanced Filters**: Language, Genre, Release Year, Rating, and Popularity
- 🎨 **Modern UI**: Clean beige/tan theme with horizontal layout
- ⚡ **Fast Performance**: Pre-computed embeddings for instant recommendations
- 📊 **Semantic Similarity**: Cosine similarity on deep learning embeddings
- 🌐 **9000+ Movies**: Extensive trending movies database

## 🤖 How It Works

The system uses **BERT (Bidirectional Encoder Representations from Transformers)** to:
1. Convert movie plot descriptions into 384-dimensional semantic vectors
2. Compare user-selected movie with entire database using cosine similarity
3. Return movies with similar themes, tone, and storylines
4. Apply intelligent filters for personalized results

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 2GB RAM minimum (for BERT model)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-movie-recommender.git
   cd ai-movie-recommender
   ```

2. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app_ai.py
   ```

4. **Open in browser**
   
   The app will automatically open at:
   ```
   http://localhost:8502
   ```

## 📂 Project Structure

```
ai-movie-recommender/
│
├── app_ai.py                   # Main AI-powered application
├── requirements.txt            # Python dependencies
├── Trending_Movies.csv         # Movie dataset (9000+ movies)
├── movie_embeddings.pkl        # Pre-computed BERT embeddings (generated on first run)
└── README.md                   # Documentation
```

## 🧠 Technical Details

### AI Architecture

1. **BERT Model**: `all-MiniLM-L6-v2` (Sentence Transformers)
   - 22M parameters
   - 384-dimensional output vectors
   - Optimized for semantic similarity tasks

2. **Embedding Generation**
   - Movie plot descriptions → BERT → 384-dim vectors
   - Cached in `movie_embeddings.pkl` for fast loading
   - First run takes 2-3 minutes, subsequent runs are instant

3. **Similarity Calculation**
   - Cosine similarity on embeddings
   - Range: 0% (unrelated) to 100% (identical)
   - Threshold: >50% for good matches

4. **Smart Filtering**
   - Language, Genre, Release Year
   - Minimum Rating, Popularity (Rosing)
   - Adjustable number of recommendations

### Key Technologies

- **Sentence Transformers**: BERT-based semantic embeddings
- **scikit-learn**: Cosine similarity calculations
- **Streamlit**: Interactive web interface
- **Pandas & NumPy**: Data processing
- **TensorFlow/Keras**: Deep learning backend

## 📊 Dataset Information

The `Trending_Movies.csv` dataset contains ~9000 movies with:

- **id**: Unique identifier
- **title**: Movie name
- **overview**: Plot description (used for AI analysis)
- **original_language**: Language code
- **popularity**: Popularity score
- **release_date**: Release date
- **vote_average**: Rating (0-10)
- **vote_count**: Number of votes

## 🎮 How to Use

1. **Select Search Mode**
   - Type movie name OR select from dropdown

2. **Apply Filters** (Optional)
   - Language: Filter by movie language
   - Genre: Horror, Action, Comedy, Sci-Fi, etc.
   - Release Year: Use slider to set range
   - Minimum Rating: Set quality threshold
   - Minimum Rosing: Popularity filter
   - Number of Recommendations: 5-20 movies

3. **Get Recommendations**
   - Click "Get AI Recommendations" button
   - View AI match scores (0-100%)
   - Explore similar movies with detailed info

## 🎨 UI Features

- **Clean Layout**: Organized sections with clear headings
- **Responsive Design**: Works on different screen sizes
- **Dark Theme**: Modern dark color scheme (black, blue tones)
- **Interactive Cards**: Expandable movie information
- **Smooth Animations**: Loading spinners and transitions
- **Emojis**: Friendly visual elements throughout

---

## 🔧 Customization

- **Clean Design**: Modern beige/tan color scheme
- **Horizontal Layout**: All filters accessible without sidebar
- **Responsive**: Works on desktop and tablet
- **Black Text**: High contrast for readability

## ⚙️ Customization

### Change Recommendation Count

In `app_ai.py`, adjust the slider range:

```python
top_n = st.slider("Number of Recommendations", 5, 20, 10)
```

### Modify Filters

Edit filter options:

```python
genres = ['All', 'Horror', 'Action', 'Comedy', 'Sci-Fi', 'Romance', 
         'Thriller', 'Drama', 'Fantasy', 'Adventure']
```

### Customize Theme

Edit CSS in the `st.markdown()` section:

```python
/* Change background color */
.main {
    background-color: #f5e6d3;  /* Beige/tan */
}

/* Button colors */
.stButton>button {
    background-color: #c9a77c;  /* Tan button */
}
```

## 📈 Performance

- **Dataset Size**: ~9,000 movies
- **First Run**: 2-3 minutes (BERT embedding computation)
- **Subsequent Runs**: Instant (cached embeddings)
- **Recommendation Speed**: <1 second
- **Memory Usage**: ~500MB (with BERT model)

Performance optimizations:
- `@st.cache_resource` for model loading
- `@st.cache_data` for data loading
- Pre-computed embeddings saved to disk
- Batch processing for embedding generation

## 🐛 Troubleshooting

### Issue: Module not found
**Solution**:
```bash
pip install -r requirements.txt
```

### Issue: Keras compatibility error
**Solution**:
```bash
pip install tf-keras
```

### Issue: CSV file not found
**Solution**: Ensure `Trending_Movies.csv` is in the same directory as `app_ai.py`

### Issue: Port already in use
**Solution**:
```bash
streamlit run app_ai.py --server.port 8503
```

### Issue: Slow first run
**Solution**: This is normal. BERT is computing embeddings for all movies. Subsequent runs will be instant.

## 🔮 Future Enhancements

- [ ] Movie posters via TMDB API
- [ ] User ratings and watchlist
- [ ] Collaborative filtering hybrid model
- [ ] Movie trailer integration
- [ ] Export recommendations to CSV/PDF
- [ ] Dark mode toggle
- [ ] Multi-language interface
- [ ] Advanced analytics dashboard
- [ ] Social sharing features

## 📚 Resources

### AI/ML Documentation

- **BERT**: [Google Research BERT](https://github.com/google-research/bert)
- **Sentence Transformers**: [SBERT Documentation](https://www.sbert.net/)
- **Cosine Similarity**: [Scikit-learn Metrics](https://scikit-learn.org/stable/modules/metrics.html)

### Streamlit Resources

- [Streamlit Docs](https://docs.streamlit.io/)
- [Streamlit Gallery](https://streamlit.io/gallery)
- [Streamlit Community](https://discuss.streamlit.io/)

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Fork the repository
- Create a feature branch
- Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **BERT Model**: Google Research & Hugging Face
- **Sentence Transformers**: UKPLab
- **Dataset**: Trending movies collection
- **UI Inspiration**: Modern streaming platforms

## 👨‍💻 Author

Built with 💚 using:
- **BERT AI** - Deep learning for NLP
- **Streamlit** - Web framework
- **Sentence Transformers** - Semantic embeddings
- **Python** - Programming language

---

**Discover your next favorite movie with AI! 🎯🍿**
