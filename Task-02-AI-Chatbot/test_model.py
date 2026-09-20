import joblib

model = joblib.load("models/chatbot_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

print("Model loaded successfully!")
print("Vectorizer loaded successfully!")