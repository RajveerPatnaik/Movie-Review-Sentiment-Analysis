#Project Title: Sentiment Analysis Using Machine Learning 
#Objective: To analyze and classify text into positive, negative, or neutral sentiment. 
#Problem Statement: Understanding public opinion is essential for businesses and organizations. 
#This project aims to develop a system that automatically analyzes sentiment from user-generated content. 
#Suggested Datasets: 
# IMDB Reviews Dataset  
# Twitter Sentiment Dataset  Suggested Models 
# Naïve Bayes  
# Logistic Regression  
# SVM  
# LSTM 

# Project: Sentiment Analysis Using Machine Learning

# Importing Libraries
import pandas as pd
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


# ----------------------------------------
# Loading Dataset
# ----------------------------------------

print("Loading Dataset...\n")

data = pd.read_csv("IMDB Dataset.csv")

df = pd.DataFrame(data, columns=["review", "sentiment"])


# ----------------------------------------
# Text Preprocessing
# ----------------------------------------

print("Preprocessing Reviews...\n")


def preprocess_text(text):

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = text.lower()

    return text


df["review"] = df["review"].apply(preprocess_text)


# ----------------------------------------
# Splitting Dataset
# ----------------------------------------

X = df["review"]

y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ----------------------------------------
# TF-IDF Vectorization
# ----------------------------------------

print("Creating TF-IDF Features...\n")

vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)


# ----------------------------------------
# Machine Learning Models
# ----------------------------------------

models = {

    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Linear SVM": LinearSVC(random_state=42)

}


# ----------------------------------------
# Training & Evaluation
# ----------------------------------------

best_model = None
best_model_name = ""
best_accuracy = 0

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

for model_name, model in models.items():

    print(f"\nTraining {model_name}...\n")

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="positive"
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="positive"
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="positive"
    )

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

        best_model_name = model_name


# ----------------------------------------
# Best Model
# ----------------------------------------

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print(f"Best Model : {best_model_name}")

print(f"Best Accuracy : {best_accuracy:.4f}")


# ----------------------------------------
# Save Best Model
# ----------------------------------------

print("\nSaving Best Model...\n")

with open("best_model.pkl", "wb") as file:

    pickle.dump(best_model, file)


with open("vectorizer.pkl", "wb") as file:

    pickle.dump(vectorizer, file)


with open("model_name.pkl", "wb") as file:

    pickle.dump(best_model_name, file)


print("=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("✔ Best Model Saved       : best_model.pkl")
print("✔ Vectorizer Saved       : vectorizer.pkl")
print("✔ Model Name Saved       : model_name.pkl")