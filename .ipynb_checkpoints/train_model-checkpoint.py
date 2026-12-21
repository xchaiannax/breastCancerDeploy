import pandas as pd
import pickle
from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

# 1. Fetch Breast Cancer Wisconsin (Original) dataset (id=15) -> 683 clean rows
bc = fetch_ucirepo(id=15)
dataset = pd.concat([bc.data.features, bc.data.targets], axis=1).dropna()

# 2. Separate features (X) and encoded target (y: 2 -> 0, 4 -> 1)
X = dataset.iloc[:, :-1].values
y = LabelEncoder().fit_transform(dataset.iloc[:, -1].values)

# 3. 75/25 train-test split matching the previous module
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 4. Bundle StandardScaler + Decision Tree into one Pipeline so Flask scales inputs automatically
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", DecisionTreeClassifier(random_state=42))
])
model.fit(X_train, y_train)

print(f"Test Accuracy: {model.score(X_test, y_test):.4f}")

# 5. Save the trained model as a pickle file for Flask
with open("file_breast_cancer.pkl", "wb") as file:
    pickle.dump(model, file)
