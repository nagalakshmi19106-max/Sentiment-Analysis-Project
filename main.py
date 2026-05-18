import pandas as pd
import nltk
import string
import tkinter as tk

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Download stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("dataset.csv")

# Convert column names to lowercase
df.columns = df.columns.str.lower()

# Make sure text column exists
text_column = df.columns[0]
sentiment_column = df.columns[1]

# Convert values to string
df[text_column] = df[text_column].astype(str)

# Convert sentiment labels to lowercase
df[sentiment_column] = df[sentiment_column].astype(str).str.lower().str.strip()

# Text cleaning function
def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Stopwords
    stop_words = set(stopwords.words('english'))

    # Keep important negative words
    stop_words.discard('not')
    stop_words.discard('no')

    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Apply cleaning
df['cleaned_text'] = df[text_column].apply(clean_text)

# Features and labels
vectorizer = CountVectorizer(ngram_range=(1, 2))

X = vectorizer.fit_transform(df['cleaned_text'])

y = df[sentiment_column]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,
    random_state=42
)

# Train model
model = MultinomialNB(alpha=0.1)

model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Prediction function
def predict_sentiment():

    user_input = entry.get()

    cleaned_input = clean_text(user_input)

    vector_input = vectorizer.transform([cleaned_input])

    prediction = model.predict(vector_input)[0]

    # Force handling for common negative phrases
    negative_words = [
        "not good",
        "bad",
        "worst",
        "poor",
        "hate",
        "terrible",
        "awful",
        "not nice"
    ]

    for word in negative_words:
        if word in user_input.lower():
            prediction = "negative"

    result_label.config(
        text=f"Predicted Sentiment: {prediction.capitalize()}"
    )

# GUI
root = tk.Tk()

root.title("Sentiment Analysis System")

root.geometry("650x450")

title = tk.Label(
    root,
    text="Sentiment Analysis using ML",
    font=("Arial", 24)
)

title.pack(pady=20)

entry = tk.Entry(
    root,
    width=45,
    font=("Arial", 14)
)

entry.pack(pady=20)

predict_button = tk.Button(
    root,
    text="Predict Sentiment",
    command=predict_sentiment,
    font=("Arial", 14)
)

predict_button.pack(pady=15)

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 22)
)

result_label.pack(pady=30)

root.mainloop()