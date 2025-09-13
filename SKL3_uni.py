import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

#np.random.seed(42)
num_students = 200

data = {
    "GRE_Score": np.random.randint(260, 340, num_students),
    "TOEFL_Score": np.random.randint(80, 120, num_students),
    "University_Rating": np.random.randint(1, 5, num_students),
    "SOP": np.random.uniform(1, 5, num_students),
    "LOR": np.random.uniform(1, 5, num_students),
    "CGPA": np.random.uniform(6, 10, num_students),
    "Research": np.random.randint(0, 2, num_students)
}

dataframe = pd.DataFrame(data)

dataframe["Admitted"] = (
    dataframe["GRE_Score"] * 0.3 +
    dataframe["TOEFL_Score"] * 0.2 +
    dataframe["CGPA"] * 0.4 +
    dataframe["Research"] * 5 +
    np.random.normal(0, 10, num_students)
) > 120

dataframe["Admitted"] = dataframe["Admitted"].astype(int)

x = dataframe[["GRE_Score", "TOEFL_Score", "CGPA", "Research"]]
y = dataframe["Admitted"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.5, random_state=42, stratify=y)

model = RandomForestClassifier(class_weight={0: 2, 1: 4}, random_state=42)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print(f"Classification Report: {classification_report(y_test, y_pred)}")
print("="*20)
labels = [0, 1]
conf_matrix = confusion_matrix(y_test, y_pred, labels=labels)
print(f"Confusion Matrix: {conf_matrix}")

plt.imshow(conf_matrix, cmap="Blues")
plt.colorbar()
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
