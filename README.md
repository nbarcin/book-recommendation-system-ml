# 📚 Book Recommendation System using Machine Learning

This project builds a book recommendation system using machine learning and content-based similarity techniques. The goal is to recommend similar books based on rating patterns, language, popularity, author, publisher, and textual book information.

## 📌 Project Overview

Recommendation systems help users discover relevant books based on their interests and reading preferences. In this project, two recommendation approaches were implemented:

1. **KNN-based recommendation system**
2. **TF-IDF + Cosine Similarity content-based recommendation system**

The dataset includes book information such as titles, authors, average ratings, language codes, rating counts, publication details, and publishers.

## 📊 Dataset Information

The dataset contains:

- 11,123 books
- 12 original columns
- No missing values

Main columns include:

- `title`
- `authors`
- `average_rating`
- `language_code`
- `ratings_count`
- `text_reviews_count`
- `publication_date`
- `publisher`

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity
- K-Nearest Neighbors
- MinMaxScaler
- Joblib
- Matplotlib
- Seaborn

## 🔍 Methodology

### 1. Exploratory Data Analysis

The dataset was inspected to understand:

- Dataset shape
- Column types
- Missing values
- Book rating distribution
- Language and popularity information

### 2. Feature Engineering

A new rating category feature was created from `average_rating`:

- Very Low
- Low
- Average
- Good
- Excellent

Categorical features such as rating category and language code were transformed using one-hot encoding.

### 3. KNN-Based Recommendation

Numerical and encoded categorical features were scaled using `MinMaxScaler`.

A KNN model was trained using cosine distance to find books with similar rating and language patterns.

### 4. TF-IDF + Cosine Similarity Recommendation

A combined text feature was created using:

- Book title
- Author
- Publisher
- Language code

TF-IDF vectorization was applied to this combined text feature, and cosine similarity was used to recommend books with similar textual characteristics.

## ✅ Example Recommendation

For a Harry Potter book, the system recommends similar fantasy and young adult books such as:

- Harry Potter and the Order of the Phoenix
- Harry Potter and the Prisoner of Azkaban
- Harry Potter and the Chamber of Secrets
- The Fellowship of the Ring
- The Lightning Thief

## 💾 Saved Files

The following files were saved using Joblib:

```python
book_recommender_model.pkl
book_scaler.pkl
books_df.pkl
