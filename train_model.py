import pandas as pd
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("gender_dataset.csv")

# Input and output
X = data["name"]
y = data["gender"]

# Convert text names into numerical values
vectorizer = CountVectorizer(analyzer='char')

X_vectorized = vectorizer.fit_transform(X)

# Create model
model = MultinomialNB()

# Train model
model.fit(X_vectorized, y)

# Save model
joblib.dump(model, "model.pkl")

# Save vectorizer
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model trained successfully!")