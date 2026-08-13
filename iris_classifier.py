# Iris Flower Classification using KNN

# 1. Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# 2. Load the Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# 3. Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create the KNN classifier
model = KNeighborsClassifier(n_neighbors=3)

# 5. Train the classifier
model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# 8. Display the results
print("Iris Flower Classification")
print("--------------------------")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))