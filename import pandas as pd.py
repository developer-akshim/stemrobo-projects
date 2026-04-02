import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load the dataset (Make sure you have heart.csv in your folder)
data = pd.read_csv('C:\Users\Akshim\Desktop\webpage\heart.py\heart.csv')

# 2. Separate Features (X) and Target (y)
X = data.drop(columns='target', axis=1)
y = data['target']

# 3. Split the data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

# 4. Initialize and Train the Model (Logistic Regression)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Check Accuracy
X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(y_test, X_test_prediction)

print(f"Accuracy of the model: {test_data_accuracy * 100:.2f}%")