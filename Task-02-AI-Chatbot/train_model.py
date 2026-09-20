import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

with open("data/intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

print("Number of patterns:", len(patterns))
print("Number of tags:", len(tags))

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(patterns)

print("Shape of feature matrix:", X.shape)

model = LogisticRegression(max_iter=1000)

model.fit(X, tags)

print("Model trained successfully!")

joblib.dump(model, "models/chatbot_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")

test_messages = [
    "Hey there",
    "Which courses are available?",
    "How many months does the course take?",
    "What is the price?",
    "I need some help",
    "Thanks a lot",
    "See you later",
    "What is the weather today?"
]

for message in test_messages:
    test_vector = vectorizer.transform([message])

    probabilities = model.predict_proba(test_vector)[0]

    max_probability = max(probabilities)

    predicted_intent = model.classes_[probabilities.argmax()]

    print("Message:", message)
    print("Intent:", predicted_intent)
    print("Confidence:", round(max_probability, 2))

    if max_probability < 0.25:
        print("Response: Sorry, I don't understand that question.")
    else:
        print("Response: Intent recognized successfully.")

    print()