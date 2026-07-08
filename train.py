import pandas as pd
import numpy as np

from preprocess import clean_text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud

print("="*50)
print("EMAIL SPAM CLASSIFIER")
print("="*50)

# -------------------------------
# Load Dataset
# -------------------------------

df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']
df['message'] = df['message'].apply(clean_text)

print("\nDataset Loaded Successfully")

print(df.head())

# -------------------------------
# Dataset Information
# -------------------------------

print("\nShape :", df.shape)

print("\nColumns")
print(df.columns)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Values :", df.duplicated().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

print("\nShape After Removing Duplicates")
print(df.shape)

# -------------------------------
# Label Encoding
# -------------------------------

df["label"] = df["label"].map({
    "ham":0,
    "spam":1
})

print("\nLabel Encoding Completed")

# -------------------------------
# Text Cleaning
# -------------------------------

print("\nCleaning Messages...")

df["clean_message"] = df["message"].apply(clean_text)

print(df[["message","clean_message"]].head())

# -------------------------------
# TF-IDF
# -------------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["clean_message"])

y = df["label"]

print("\nTF-IDF Completed")

print("Features :", X.shape)

# -------------------------------
# Train Test Split
# -------------------------------

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain Size :",X_train.shape)

print("Test Size :",X_test.shape)

print("\nPart 1 Completed Successfully")

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns
import pickle
# -------------------------------
# Naive Bayes
# -------------------------------

nb = MultinomialNB()
nb.fit(X_train, y_train)

nb_pred = nb.predict(X_test)

print("\n========== Naive Bayes ==========")
print("Accuracy :", accuracy_score(y_test, nb_pred))

print("\nClassification Report")
print(classification_report(y_test, nb_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, nb_pred))


# -------------------------------
# Logistic Regression
# -------------------------------

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

print("\n========== Logistic Regression ==========")
print("Accuracy :", accuracy_score(y_test, lr_pred))

print("\nClassification Report")
print(classification_report(y_test, lr_pred))


# -------------------------------
# Linear SVM
# -------------------------------
# SVM

svm = SVC(kernel="linear", probability=True, random_state=42)

svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)

print("\n========== Linear SVM ==========")
print("Accuracy :", accuracy_score(y_test, svm_pred))
# ---------------- Confusion Matrix ----------------

cm = confusion_matrix(y_test, svm_pred)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM Confusion Matrix")

plt.savefig("confusion_matrix.png")

plt.close()

print("Confusion Matrix Saved Successfully")
cm = confusion_matrix(y_test, svm_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM Confusion Matrix")

plt.show()

print("\nClassification Report")
print(classification_report(y_test, svm_pred))


# -------------------------------
# Accuracy Comparison
# -------------------------------

accuracy = {
    "Naive Bayes": accuracy_score(y_test, nb_pred),
    "Logistic Regression": accuracy_score(y_test, lr_pred),
    "SVM": accuracy_score(y_test, svm_pred)
}

print("\n========== Accuracy Comparison ==========")

for model, score in accuracy.items():
    print(f"{model} : {score:.4f}")


# -------------------------------
# Save Best Model
# -------------------------------

pickle.dump(svm, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\nModel Saved Successfully")
print("vectorizer.pkl Saved Successfully")
# -------------------------------
# Accuracy Bar Chart
# -------------------------------

models = list(accuracy.keys())
scores = list(accuracy.values())

plt.figure(figsize=(6,4))
plt.bar(models, scores)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0.8,1.0)

plt.show()
# -------------------------------
# Spam vs Ham Pie Chart
# -------------------------------

count = df["label"].value_counts()

plt.figure(figsize=(6,6))

plt.pie(
    count,
    labels=["Ham","Spam"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Spam vs Ham Distribution")

plt.show()

# -------------------------------
# Spam WordCloud
# -------------------------------

spam_text = " ".join(
    df[df["label"]==1]["clean_message"]
)


spam_wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(spam_text)


plt.figure(figsize=(8,4))

plt.imshow(spam_wc)

plt.axis("off")

plt.title("Spam WordCloud")

plt.show()

# -------------------------------
# Ham WordCloud
# -------------------------------

ham_text = " ".join(
    df[df["label"]==0]["clean_message"]
)


ham_wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(ham_text)


plt.figure(figsize=(8,4))

plt.imshow(ham_wc)

plt.axis("off")

plt.title("Ham WordCloud")

plt.show()