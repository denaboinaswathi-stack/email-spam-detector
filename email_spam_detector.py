from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Congratulations! You won a free lottery",
    "Claim your prize now",
    "Meeting scheduled for tomorrow",
    "Project deadline is next week",
    "Win cash rewards instantly",
    "Please review the project report"
]

labels = ["spam", "spam", "ham", "ham", "spam", "ham"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

new_email = ["Win a free cash prize today"]

X_new = vectorizer.transform(new_email)
prediction = model.predict(X_new)

print("Email:", new_email[0])
print("Prediction:", prediction[0])