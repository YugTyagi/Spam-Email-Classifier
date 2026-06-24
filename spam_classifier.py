import pandas as pd

df = pd.read_csv("spam.csv", encoding="latin-1")

df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert text labels into numbers
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

print(df.head())

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    stop_words='english'
)

X = vectorizer.fit_transform(df['message'])

print(X.shape)

from sklearn.model_selection import train_test_split

y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()

model.fit(X_train, y_train)

print("Model Trained Successfully!")

predictions = model.predict(X_test)

print(predictions[:10])

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy*100:.2f}%")

from sklearn.metrics import classification_report

print(classification_report(y_test, predictions)) 

email = [
    "URGENT! You have won a free prize. Claim your cash now."
]

email_vector = vectorizer.transform(email)

result = model.predict(email_vector)

print("Prediction:", result)

print("Ham Probability:", model.predict_proba(email_vector)[0][0])
print("Spam Probability:", model.predict_proba(email_vector)[0][1])

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:")
print(cm)