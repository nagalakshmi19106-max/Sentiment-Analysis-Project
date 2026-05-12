import pandas as pd
import nltk
import string

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Download stopwords
nltk.download('stopwords')

# Text cleaning function
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove stopwords
    stop_words = stopwords.words('english')

    words = text.split()

    cleaned_words = []

    for word in words:
        if word not in stop_words:
            cleaned_words.append(word)

    return " ".join(cleaned_words)

# Load dataset
data = pd.read_csv("dataset.csv")

# Input and output
x = data["text"].apply(clean_text)
y = data["sentiment"]

# Convert text into vectors
cv = CountVectorizer()

x_vector = cv.fit_transform(x)

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x_vector,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()

model.fit(x_train, y_train)

# Test model
y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100)

# User input
user_input = input("Enter a sentence: ")

# Clean user input
user_input = clean_text(user_input)

# Convert user input into vector
user_vector = cv.transform([user_input])

# Predict sentiment
prediction = model.predict(user_vector)

# Display result
print("Predicted Sentiment:", prediction[0])