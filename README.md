# 🎯 AI-Powered Movie Recommender System

An intelligent movie recommendation system powered by **BERT (Sentence Transformers)** and built with **Streamlit**. This application uses advanced deep learning to understand movie plot semantics and provides accurate recommendations based on semantic similarity.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![BERT](https://img.shields.io/badge/AI-BERT-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## ✨ Features

- 🧠 **BERT-Powered AI**: Uses Sentence Transformers (all-MiniLM-L6-v2) for semantic understanding
- 🎯 **Intelligent Recommendations**: Get personalized movie suggestions based on plot similarity
- 🔍 **Dual Search Modes**: Type movie name or select from dropdown
- 🎚️ **Advanced Filters**: Filter by language, genre, year, rating, and popularity
- 📊 **Smart Genre Detection**: Automatically identifies genres from plot descriptions
- ⚡ **Fast Performance**: Cached embeddings for instant recommendations
- 🎨 **Clean UI**: Modern beige/tan design with horizontal layout
- 📈 **Similarity Scores**: See AI match percentage for each recommendation
- 🌐 **No Login Required**: Start using immediately

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd movierecomend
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
   
   The app will automatically open at `http://localhost:8501`
   
   > **Note**: On first run, the app will download the BERT model (~90MB) and compute embeddings for all movies. This takes 2-3 minutes but only happens once.

---

## 📂 Project Structure

```
movierecomend/
│
├── app_ai.py                   # Main Streamlit application (BERT-based)
├── requirements.txt            # Python dependencies
├── Trending_Movies.csv         # Movie dataset (~10,000 movies)
├── movie_embeddings.pkl        # Cached BERT embeddings (auto-generated)
├── README.md                   # Documentation (this file)
└── .gitignore                  # Git ignore rules
```

---

## 🧠 How It Works

### AI Pipeline

1. **Data Loading**
   - Load movie dataset (~10,000 movies)
   - Clean and preprocess data
   - Extract features (title, overview, ratings, etc.)

2. **BERT Embeddings**
   - Use pre-trained BERT model (all-MiniLM-L6-v2)
   - Convert movie overviews to 384-dimensional semantic vectors
   - Cache embeddings for instant retrieval

3. **Semantic Similarity**
   - Compute cosine similarity between embeddings
   - BERT understands context and meaning (not just keywords)
   - Similarity scores range from 0-100%

4. **Intelligent Filtering**
   - Apply user filters (language, genre, year, rating)
   - Auto-detect genres from plot descriptions
   - Rank by similarity score

5. **Recommendations**
   - Return top N most similar movies
   - Display match percentages
   - Show detected genres and metadata

### Key Technologies

- **BERT (Sentence Transformers)**: Deep learning model for semantic understanding
- **all-MiniLM-L6-v2**: Lightweight, fast, and accurate (22M parameters)
- **Cosine Similarity**: Measures semantic similarity between embeddings
- **Streamlit**: Modern web interface
- **Pandas & NumPy**: Data processing
- **Scikit-learn**: Machine learning utilities

---

## 📊 Dataset Information

The `Trending_Movies.csv` dataset contains:

- **id**: Unique movie identifier
- **title**: Movie name
- **original_title**: Original movie title
- **overview**: Movie description/plot
- **adult**: Adult content flag
- **original_language**: Language code (en, hi, etc.)
- **popularity**: Popularity score
- **release_date**: Release date (YYYY-MM-DD)
- **vote_average**: Average rating (0-10)
- **vote_count**: Number of votes

---

## 🎮 How to Use

### 1. Search for a Movie
- Use radio buttons to choose: "Type movie name" or "Select a movie"
- Type or select your favorite movie

### 2. Apply Filters (Optional)
- **Language**: Filter by original language
- **Genre**: Select specific genre (Horror, Action, Comedy, etc.)
- **Release Year**: Adjust the year range slider
- **Minimum Rating**: Set minimum vote average
- **Minimum Rosing**: Set minimum popularity threshold
- **Number of Recommendations**: Choose how many results (5-20)

### 3. Get AI Recommendations
- Click "Get AI Recommendations" button
- View AI-powered suggestions with match percentages
- Explore detected genres and movie details
- Read full overviews by expanding each movie card

### 4. Export Results
- Download recommendations as CSV for later reference

---

## 🎨 UI Features

- **Modern Design**: Clean beige/tan color scheme
- **Horizontal Layout**: All filters in one view (no sidebar)
- **Black Text**: High contrast for readability
- **Match Scores**: See AI similarity percentage for each recommendation
- **Auto Genre Detection**: Smart genre identification from plot
- **Expandable Cards**: Click to read full movie descriptions
- **Responsive**: Works on different screen sizes

---

## 🔧 Customization

### Change BERT Model

To use a different Sentence Transformer model in `app_ai.py`:

```python
MODEL_NAME = 'all-MiniLM-L6-v2'  # Change to another model
```

Popular alternatives:
- `all-mpnet-base-v2` (higher accuracy, slower)
- `paraphrase-MiniLM-L6-v2` (similar performance)

---

## 📈 Performance

- **Dataset Size**: ~10,000 movies
- **Model Size**: ~90 MB (downloaded on first run)
- **Embeddings**: ~300 MB (cached after first run)
- **First Run**: 2-3 minutes (model download + embedding computation)
- **Subsequent Runs**: Instant (uses cached embeddings)
- **Recommendation Speed**: <1 second
- **Memory Usage**: ~500-700 MB

---

## 🐛 Troubleshooting

### Issue: Module not found
**Solution**: Install all requirements
```bash
pip install -r requirements.txt
```

### Issue: Keras 3 compatibility error
**Solution**: Install tf-keras
```bash
pip install tf-keras
```

### Issue: Movie not found
**Solution**: Use the dropdown selector instead of typing

### Issue: Port already in use
**Solution**: Run on different port
```bash
streamlit run app_ai.py --server.port 8503
```

---

## 🔮 Future Enhancements

- [ ] Add movie posters via TMDB API
- [ ] Implement collaborative filtering
- [ ] User rating system
- [ ] Watch history tracking
- [ ] Movie trailer integration
- [ ] Advanced analytics dashboard

---

## 📚 Learn More

### About the Technology

- **Sentence Transformers**: [Official Documentation](https://www.sbert.net/)
- **BERT**: [Google Research Paper](https://arxiv.org/abs/1810.04805)
- **Cosine Similarity**: [Similarity Metrics](https://en.wikipedia.org/wiki/Cosine_similarity)

### Streamlit Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Streamlit Gallery](https://streamlit.io/gallery)

---

## 👨‍💻 Developer

Built with ❤️ using:
- **Streamlit** - Modern web framework
- **Sentence Transformers** - BERT embeddings
- **Scikit-learn** - ML utilities
- **Pandas & NumPy** - Data processing

---

## 📄 License

MIT License - Free to use for educational and personal purposes.

---

## 🚀 Quick Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app_ai.py

# Run on custom port
streamlit run app_ai.py --server.port 8503

# Clear cache
streamlit cache clear
```

---

**Happy Movie Discovering! 🎬🍿**

---

## � Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Review the code comments in `app.py`
3. Ensure all dependencies are installed correctly

---

**Enjoy discovering new movies! �🍿**
