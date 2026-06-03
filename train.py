import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

# Load dataset and skip bad lines
data = pd.read_csv("data/news.csv", engine="python", on_bad_lines="skip")

# Clean column names and label values
data.columns = data.columns.str.strip()
data['label'] = data['label'].str.strip().str.replace("'", "")

print("Columns in dataset:", data.columns)

# Drop rows with missing label or text
data = data.dropna(subset=['label', 'text'])

# Map labels to numeric
data['label'] = data['label'].map({'FAKE': 0, 'REAL': 1})

# Features and target
x = data['text']
y = data['label']

# Split into train and test
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
x_train = vectorizer.fit_transform(x_train)
x_test = vectorizer.transform(x_test)

# Logistic Regression Model
model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(x_train, y_train)

# Predictions and accuracy
pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Save model and vectorizer
os.makedirs("model", exist_ok=True)
joblib.dump((model, vectorizer), "model/model.pkl")
print("Model saved successfully at model/model.pkl")