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

    text = text.lower()

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    stop_words = stopwords.words('english')

    words = text.split()

    cleaned_words = []

    for word in words:
        if word not in stop_words:
            cleaned_words.append(word)

    return " ".join(cleaned_words)

# Load dataset
data = pd.read_csv("dataset.csv")

# Clean text
x = data["text"].apply(clean_text)

# Labels
y = data["sentiment"]

# Convert text into vectors
cv = CountVectorizer()

x_vector = cv.fit_transform(x)

# Split dataset into training and testing
x_train, x_test, y_train, y_test = train_test_split(
    x_vector,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()

model.fit(x_train, y_train)

# Predict test data
y_pred = model.predict(x_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Print accuracy
print("Model Accuracy:", accuracy * 100, "%")