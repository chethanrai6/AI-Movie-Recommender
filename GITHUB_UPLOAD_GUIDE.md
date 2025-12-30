# GitHub Upload Instructions

Your project is now ready to upload to GitHub! Follow these steps:

## Step 1: Create a GitHub Repository

1. Go to https://github.com
2. Click the "+" icon in the top right corner
3. Select "New repository"
4. Fill in the details:
   - **Repository name**: `ai-movie-recommender` (or your preferred name)
   - **Description**: "AI-Powered Movie Recommendation System using BERT and Sentence Transformers"
   - **Public or Private**: Choose your preference
   - **DO NOT** initialize with README, .gitignore, or license (we already have these)
5. Click "Create repository"

## Step 2: Push to GitHub

After creating the repository, GitHub will show you commands. Use these:

```powershell
# Add the remote repository (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/ai-movie-recommender.git

# Push your code
git branch -M main
git push -u origin main
```

## Step 3: Update Your README

After pushing, update the README.md on GitHub or locally:
- Replace "yourusername" in the clone URL with your actual GitHub username
- Add screenshots if you want
- Add your GitHub username in the Author section

## Step 4: (Optional) Add a Screenshot

To make your repository more attractive:

1. Run your app: `streamlit run app_ai.py`
2. Take a screenshot of the interface
3. Save it as `screenshot.png` in the project folder
4. Add to git:
   ```powershell
   git add screenshot.png
   git commit -m "Add screenshot"
   git push
   ```
5. Add to README.md:
   ```markdown
   ## 📸 Screenshot
   
   ![App Screenshot](screenshot.png)
   ```

## Files Included in Repository

✅ app_ai.py - Main application
✅ requirements.txt - Dependencies
✅ Trending_Movies.csv - Dataset
✅ README.md - Documentation
✅ .gitignore - Git ignore rules

❌ movie_embeddings.pkl - Excluded (will be generated on first run)
❌ Backup files - Excluded (app_ai_backup.py, etc.)

## Important Notes

1. **First Run**: Users will need to wait 2-3 minutes for BERT embeddings to compute
2. **Large File**: Trending_Movies.csv is ~3.5MB (within GitHub limits)
3. **Git Config**: Update git user name and email:
   ```powershell
   git config user.name "Your Actual Name"
   git config user.email "your.actual.email@gmail.com"
   ```

## Customize Your Repository

### Add Topics
On GitHub, click "Add topics" and add:
- `python`
- `machine-learning`
- `bert`
- `streamlit`
- `recommendation-system`
- `nlp`
- `deep-learning`

### Update Repository Description
Add: "🎯 AI-Powered Movie Recommender using BERT & Sentence Transformers | Semantic similarity-based recommendations"

## Sharing Your Project

Your repository URL will be:
```
https://github.com/YOUR_USERNAME/ai-movie-recommender
```

Share it:
- On LinkedIn
- In your portfolio
- For job applications
- With friends!

## Future Updates

To push future changes:
```powershell
git add .
git commit -m "Description of changes"
git push
```

---

Good luck with your GitHub upload! 🚀
