# Fake News Detection System

live demo:https://fake-news-detection-dgmv.onrender.com/

## Project Overview

The **Fake News Detection System** is a Machine Learning-based web application developed to identify whether a given news article or text is Real News or Fake News.

The system uses Natural Language Processing (NLP) techniques and Machine Learning algorithms to analyze textual content and classify news based on patterns learned from a training dataset.

Multiple Machine Learning algorithms are trained and evaluated to identify the best-performing model. The selected model is integrated into a Flask-based web application to provide real-time predictions through a user-friendly interface.

## Objectives

- Detect fake and misleading news using Machine Learning.
- Apply NLP techniques for text preprocessing and analysis.
- Train and compare multiple classification algorithms.
- Identify the best-performing Machine Learning model.
- Develop a web-based news classification application.
- Generate quick and reliable predictions from news text.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine Learning |
| NLP | Text processing |
| TF-IDF | Text feature extraction |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Flask | Backend web framework |
| HTML | Frontend development |
| CSS | Web page styling |
| Joblib | Model serialization |

## Machine Learning Algorithms

The project evaluates multiple Machine Learning classification algorithms, including:

- Logistic Regression
- Naive Bayes
- Linear Support Vector Machine (Linear SVM)

**Best Performing Model:** Linear SVM

The Linear SVM model is selected based on comparative model evaluation.

## Project Workflow

1. Dataset Collection
2. Data Cleaning and Preprocessing
3. Text Normalization
4. Natural Language Processing
5. TF-IDF Feature Extraction
6. Machine Learning Model Training
7. Model Performance Evaluation
8. Algorithm Comparison
9. Best Model Selection
10. Model Saving
11. Flask Web Application Development
12. Fake News Prediction

## Features

- Real-time fake news detection.
- News text input through a web interface.
- NLP-based text preprocessing.
- TF-IDF feature extraction.
- Multiple Machine Learning algorithm comparison.
- Automated Real/Fake news classification.
- Best-performing model integration.
- Interactive Flask web application.
- Model evaluation visualizations.

## Project Structure

```text
Fake_News_Detection_System/
│
├── app.py
├── train_model.py
├── requirements.txt
│
├── dataset/
│   └── news_dataset.csv
│
├── models/
│   └── best_model.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   └── css/
│       └── style.css
│
├── charts/
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   ├── accuracy_comparison.png
│   └── other_visualizations.png
│
└── README.md
```

*Note: The structure is illustrative. Actual filenames may differ in the repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Fake_News_Detection_System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate
```

### 5. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the Machine Learning Models

```bash
python train_model.py
```

The training process evaluates multiple algorithms and saves the best-performing model.

### 7. Run the Flask Application

```bash
python app.py
```

### 8. Open the Application

Visit the following URL in your browser:

```text
http://127.0.0.1:5000/
```

## Model Evaluation

The project compares different Machine Learning algorithms using classification evaluation metrics.

| Model | Accuracy |
|---|---|
| Linear SVM | 96.01%* |
| Naive Bayes | 96.01%* |

*Replace these example entries with the exact model-wise evaluation results from your training output. The project selected Linear SVM as its best model.*

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Applications

- Online news verification.
- Digital media analysis.
- Social media content monitoring.
- Journalism and media research.
- Identification of potentially misleading information.

## Future Enhancements

- Integration with live news sources.
- Multilingual fake news detection.
- Deep Learning-based classification.
- Browser extension for news verification.
- Improved detection of misleading headlines.
- Cloud deployment and scalable prediction services.

## Author

**Varun H M**

Engineering Student  
Channabasaveshwara Institute of Technology

## License

This project is developed for educational and academic purposes.

## Disclaimer

This system provides predictions based on patterns learned from its training dataset. It should be used as an assistive tool and not as the sole authority for determining the authenticity of news.
