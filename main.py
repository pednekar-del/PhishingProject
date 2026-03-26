import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load dataset 
# (Added index_col=0 because your CSV has a row ID column at the start)
data = pd.read_csv("emails_large.csv", index_col=0)

# 2. Convert text labels to numeric
# Matches "Email Type" from your Excel sheet
data['label_num'] = data['Email Type'].apply(lambda x: 1 if x == "Phishing Email" else 0)

# 3. Split data into features (X) and labels (y)
# FIXED: Changed 'text' to 'Email Text' to match your CSV
X = data['Email Text'].fillna('') # .fillna('') handles any empty rows
y = data['label_num']

# 4. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Convert text to numeric features
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 6. Train the Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 7. Predict on test data
y_pred = model.predict(X_test_vec)

# 8. Print model accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy of the model: {accuracy:.2f}")

# 9. Optional: Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Test with your own sample email
sample_email = ["Urgent! Your account is hacked. Click here to verify."]
sample_vec = vectorizer.transform(sample_email)
prediction = model.predict(sample_vec)

print("-" * 30)
if prediction[0] == 1:
    print("Sample Email Prediction: Phishing Email 🚨")
else:
    print("Sample Email Prediction: Safe Email ✅")