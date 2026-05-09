import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("student.csv")
print(df.describe())

X = df[["study_hours", "sleep_hours", "attendance"]]
y = df["marks"]

model = LinearRegression()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

study = float(input("Enter study hours: "))
sleep = float(input("Enter sleep hours: "))
attendance = float(input("Enter attendance: "))

new_data = pd.DataFrame({
    "study_hours": [study],
    "sleep_hours": [sleep],
    "attendance": [attendance]
})

prediction = model.predict(new_data)

score = model.score(X_test, y_test)

print("Model Accuracy:", score)

print("Predicted marks:", prediction)
plt.scatter(df["study_hours"], df["marks"])

plt.plot(df["study_hours"], model.predict(X), color="red")

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")

plt.show()
