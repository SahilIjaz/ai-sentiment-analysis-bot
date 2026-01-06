# AI Project: Sentiment Analysis and Review Classification System

## Due Date: []

---

## 1. Project Title and Overview

### Title
**Intelligent Sentiment Analysis and Product Review Classification System**

### Overview
This project implements an AI-based sentiment analysis system that automatically classifies product reviews and customer feedback into positive, negative, or neutral sentiments. The system addresses the growing challenge of manually processing large volumes of customer reviews faced by e-commerce businesses and service providers. By applying machine learning and natural language processing techniques, this solution helps businesses quickly understand customer sentiment, identify product issues, and improve customer satisfaction. The system includes multiple classification models (Logistic Regression, Random Forest, and Neural Networks) and provides an interactive web interface for real-time sentiment prediction.

---

## 2. Dataset Details

### Dataset Source
This project uses the **Amazon Product Reviews Dataset** from Kaggle. The dataset contains authentic customer reviews from Amazon's e-commerce platform, providing a rich source of text data with associated ratings.

**Dataset Link**: https://www.kaggle.com/datasets/bittlingmayer/amazonreviews

Alternative sources:
- UCI Machine Learning Repository: Sentiment Labelled Sentences Dataset
- Local dataset creation through web scraping (implemented in data collection module)

### Dataset Characteristics
- **Size**: Approximately 3.6 million reviews (we'll use a subset of 50,000 for training)
- **Number of Features**:
  - Text features: Review text, review summary
  - Numerical features: Rating (1-5 stars), helpful votes
  - After preprocessing: 5000+ TF-IDF features
- **Data Types**:
  - Text data (review content)
  - Numerical data (ratings, timestamps)
  - Categorical data (product categories)
- **Preprocessing Required**:
  - Text cleaning (removing HTML tags, special characters)
  - Lowercasing and tokenization
  - Stop word removal
  - Lemmatization
  - TF-IDF vectorization for feature extraction
  - Label encoding (converting 5-star ratings to sentiment classes)

---

## 3. Artificial Intelligence Project Pipeline

### Data Preprocessing
The data preparation phase includes:
1. **Data Loading**: Import CSV files and handle missing values
2. **Text Cleaning**:
   - Remove HTML tags and URLs
   - Remove special characters and punctuation
   - Convert to lowercase
3. **Tokenization**: Split text into individual words
4. **Stop Word Removal**: Remove common words (the, is, at, etc.)
5. **Lemmatization**: Convert words to their base form (running → run)
6. **Feature Extraction**:
   - TF-IDF vectorization to convert text to numerical features
   - N-grams (unigrams and bigrams) for context capture
7. **Label Creation**: Convert ratings to sentiment labels (1-2 stars = Negative, 3 = Neutral, 4-5 = Positive)
8. **Train-Test Split**: 80% training, 20% testing

### Model Selection
The project implements three different AI models for comparison:

1. **Logistic Regression** (Baseline Model)
   - Simple, interpretable linear classifier
   - Fast training time
   - Good for establishing baseline performance

2. **Random Forest Classifier**
   - Ensemble learning method
   - Handles non-linear relationships
   - Provides feature importance metrics

3. **Neural Network (MLP)**
   - Deep learning approach using scikit-learn's MLPClassifier
   - Multi-layer perceptron with hidden layers
   - Captures complex patterns in text data

**Justification**: This multi-model approach allows us to compare different algorithmic strategies—from simple linear models to ensemble methods to neural networks—ensuring we select the best performing model for sentiment classification while understanding the trade-offs in accuracy, speed, and interpretability.

### Model Training
- **Training Process**:
  - Load preprocessed data
  - Apply feature vectorization
  - Train each model with cross-validation
  - Hyperparameter tuning using GridSearchCV
  - Save trained models for deployment

- **Hardware Requirements**: Standard CPU (training time: 5-15 minutes)
- **Software Requirements**: Python 3.8+, scikit-learn, NLTK, pandas, numpy

### Model Evaluation
Performance metrics used:
- **Accuracy**: Overall correct predictions
- **Precision**: Correct positive predictions / All positive predictions
- **Recall**: Correct positive predictions / All actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of predictions vs actual
- **ROC-AUC Curve**: Model's ability to distinguish between classes

Target Performance: >85% accuracy on test set

### Deployment
The model is deployed using:
- **Streamlit Web Application**: Interactive UI for real-time predictions
- **Local Deployment**: Runs on localhost
- **Input**: User enters review text
- **Output**: Sentiment prediction (Positive/Negative/Neutral) with confidence scores

---

## 4. Project Structure

```
ai-project/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── data/
│   ├── raw/                 # Raw downloaded data
│   └── processed/           # Preprocessed data
├── models/
│   └── saved_models/        # Trained model files
├── notebooks/
│   └── exploration.ipynb    # Data exploration notebook
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── utils.py
└── app.py                   # Streamlit web application

```

---

## 5. Installation and Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation Steps

1. **Clone or navigate to project directory**:
```bash
cd /Users/sahilijaz/Desktop/ai-project
```

2. **Install required dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download NLTK data** (for text preprocessing):
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"
```

---

## 6. Usage Guide

### Step 1: Data Preprocessing
```bash
python src/data_preprocessing.py
```
This will download sample data, clean it, and prepare it for training.

### Step 2: Train Models
```bash
python src/model_training.py
```
This trains all three models and saves them to the models directory.

### Step 3: Evaluate Models
```bash
python src/model_evaluation.py
```
This generates performance metrics and comparison charts.

### Step 4: Run Web Application
```bash
streamlit run app.py
```
This launches the interactive web interface at http://localhost:8501

---

## 7. Expected Results

### Model Performance Targets
- Logistic Regression: ~87% accuracy
- Random Forest: ~89% accuracy
- Neural Network: ~90% accuracy

### Deliverables
1. Trained models saved in `/models/saved_models/`
2. Performance evaluation reports
3. Interactive web application for sentiment prediction
4. Visualization of model comparisons

---

## 8. Future Enhancements
- Implement BERT or transformer-based models for better accuracy
- Add multi-language support
- Deploy to cloud platforms (AWS, Azure, or Heroku)
- Add aspect-based sentiment analysis (product features)
- Real-time data collection from social media APIs

---

## 9. References
- Kaggle Amazon Reviews Dataset
- Scikit-learn Documentation
- NLTK Documentation
- Streamlit Documentation

---

## Author
Created as part of AI Project Assignment

## License
MIT License
