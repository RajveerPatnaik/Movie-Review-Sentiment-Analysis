# 🎬 Movie Review Sentiment Analysis using Machine Learning

A Machine Learning and Natural Language Processing (NLP) based web application that classifies movie reviews as **Positive** or **Negative**. The project compares multiple machine learning algorithms, automatically selects the best-performing model, and deploys it through a Flask web application.

---

## 📖 Overview

Sentiment Analysis is one of the most widely used Natural Language Processing (NLP) applications. It is used to determine whether a piece of text expresses a positive or negative opinion.

This project uses the **IMDB Movie Review Dataset** containing **50,000 movie reviews**. The reviews are preprocessed, converted into numerical features using **TF-IDF (Term Frequency-Inverse Document Frequency)**, and classified using multiple Machine Learning algorithms.

The application automatically evaluates each model and saves the best-performing one for prediction.

---

## ✨ Features

- 🎬 Predicts whether a movie review is **Positive** or **Negative**
- 📝 Cleans and preprocesses raw text
- 🔤 TF-IDF Feature Extraction
- 🤖 Trains multiple Machine Learning models
- 📊 Compares model performance automatically
- 🏆 Automatically selects the best-performing model
- 💾 Saves the trained model using Pickle
- 🌐 Interactive Flask Web Application
- 🎨 Clean and responsive user interface

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Machine Learning
- Scikit-learn

### Data Processing
- Pandas
- NumPy

### Web Framework
- Flask

### Frontend
- HTML
- CSS

### Model Serialization
- Pickle

---

## 📂 Project Structure

```
Movie-Review-Sentiment-Analysis/
│
├── app.py
├── End Term Project.py
├── IMDB Dataset.csv
├── requirements.txt
├── README.md
│
├── best_model.pkl
├── vectorizer.pkl
├── model_name.pkl
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

---

## ⚙️ Project Workflow

```
                    IMDB Dataset
                         │
                         ▼
               Text Preprocessing
                         │
                         ▼
             TF-IDF Feature Extraction
                         │
                         ▼
        Train Multiple Machine Learning Models
                         │
                         ▼
               Evaluate Each Model
                         │
                         ▼
          Select the Best Performing Model
                         │
                         ▼
              Save Model Using Pickle
                         │
                         ▼
              Flask Web Application
                         │
                         ▼
              Predict User Sentiment
```

---

## 📚 Dataset

The project uses the **IMDB Movie Review Dataset**.

### Dataset Information

- **Total Reviews:** 50,000
- **Positive Reviews:** 25,000
- **Negative Reviews:** 25,000

Each review is labeled as:

- Positive
- Negative

---

## 🧹 Text Preprocessing

The following preprocessing steps are applied before training:

- Remove HTML tags
- Remove punctuation and special characters
- Convert text to lowercase
- Transform text into TF-IDF vectors

---

## 🔍 Feature Extraction

The project uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert textual reviews into numerical feature vectors.

TF-IDF assigns higher importance to meaningful words while reducing the weight of frequently occurring words such as:

- the
- is
- movie
- was

This improves the performance of Machine Learning algorithms on text classification tasks.

---

## 🤖 Machine Learning Models

The following algorithms are trained and evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (Linear SVM)

The model with the highest accuracy is automatically selected and saved for prediction.

---

## 📊 Model Evaluation

Each model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score

The project automatically compares the performance of all models and stores the best-performing model.

---

## 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/your-username/Movie-Review-Sentiment-Analysis.git
```

### Move to the project directory

```bash
cd Movie-Review-Sentiment-Analysis
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Step 1: Train the model

```bash
python "End Term Project.py"
```

This creates:

```
best_model.pkl
vectorizer.pkl
model_name.pkl
```

### Step 2: Launch the Flask application

```bash
python app.py
```

### Step 3: Open your browser

```
http://127.0.0.1:5000
```

---

## 💡 Example Predictions

### Example 1

**Input**

```
The movie was absolutely amazing. The acting and storyline were brilliant.
```

**Prediction**

```
😊 Positive
```

---

### Example 2

**Input**

```
The movie was boring and a complete waste of time.
```

**Prediction**

```
😞 Negative
```

---

## 📸 Application Preview

### Home Page

> Add a screenshot of your application's home page here.

---

### Prediction Result

> Add a screenshot showing the prediction result here.

---

## 🔮 Future Enhancements

- Display prediction confidence score
- Visualize model comparison using charts
- Explainable AI (highlight important words influencing predictions)
- Support multi-class sentiment analysis
- REST API integration
- Docker containerization
- Deploy on Render or Railway
- User authentication and history tracking

---

## 📌 Learning Outcomes

Through this project, the following concepts were implemented:

- Natural Language Processing (NLP)
- Text Preprocessing
- TF-IDF Feature Extraction
- Machine Learning Classification
- Model Evaluation
- Model Serialization using Pickle
- Flask Web Development
- End-to-End Machine Learning Deployment

---

## 👨‍💻 Author

**Rajveer Patnaik**

B.Tech in Computer Science & Engineering

### Interests

- Machine Learning
- Artificial Intelligence
- Web Development
- AWS Cloud Computing
- Data Structures & Algorithms

---

## ⭐ Support

If you found this project helpful, consider giving it a **⭐ Star** on GitHub.

It helps others discover the project and supports future improvements.

---

## 📜 License

This project is developed for educational and learning purposes.

Feel free to fork, modify, and improve it for your own learning.