import pandas as pd
import nltk
import string
import tkinter as tk

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Download stopwords
nltk.download('stopwords')

# Text cleaning function
def clean_text(text):

    text = text.lower()

    text = text.translate(str.maketrans('', '', string.punctuation))

    stop_words = stopwords.words('english')
    stop_words.remove('not')
    stop_words.remove('no')


    words = text.split()

    cleaned_words = []

    for word in words:
        if word not in stop_words:
            cleaned_words.append(word)

    return " ".join(cleaned_words)

# Load dataset
data = pd.read_csv("dataset.csv")

x = data["text"].apply(clean_text)

y = data["sentiment"]

# Convert text into vectors
cv = CountVectorizer()

x_vector = cv.fit_transform(x)

# Train model
model = MultinomialNB()

model.fit(x_vector, y)

# Prediction function
def predict_sentiment():

    sentence = entry.get()

    cleaned = clean_text(sentence)

    vector = cv.transform([cleaned])

    result = model.predict(vector)

    result_label.config(
        text="Predicted Sentiment: " + result[0]
    )

# Create GUI window
window = tk.Tk()

window.title("Sentiment Analysis System")

window.geometry("500x300")

# Heading
heading = tk.Label(
    window,
    text="Sentiment Analysis using ML",
    font=("Arial", 16)
)

heading.pack(pady=20)

# Input field
entry = tk.Entry(window, width=50)

entry.pack(pady=10)

# Predict button
predict_button = tk.Button(
    window,
    text="Predict Sentiment",
    command=predict_sentiment
)

predict_button.pack(pady=10)

# Result label
result_label = tk.Label(
    window,
    text="Prediction Result",
    font=("Arial", 14)
)

result_label.pack(pady=20)

# Run GUI
window.mainloop()