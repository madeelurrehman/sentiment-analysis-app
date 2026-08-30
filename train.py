import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Loading IMDb 50k dataset...")
dataset = load_dataset("stanfordnlp/imdb")

train_data = dataset['train']
test_data = dataset['test']

X_train, y_train = train_data['text'], train_data['label']
X_test, y_test = test_data['text'], test_data['label']

print(f"Training on {len(X_train)} reviews. Testing on {len(X_test)} reviews...")

# Vectorize using TF-IDF
print("Extracting features with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Logistic Regression Model
print("Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_vec, y_train)

# Evaluate Model Accuracy
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy * 100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# Save Model Artifacts
joblib.dump(vectorizer, 'models/vectorizer.pkl')
joblib.dump(model, 'models/model.pkl')
print("\nTrained model and vectorizer saved to models/")