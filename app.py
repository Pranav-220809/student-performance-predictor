import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("student.csv")

X = df[["study_hours", "sleep_hours", "attendance"]]
y = df["marks"]

model = LinearRegression()
model.fit(X, y)

st.title("Student Performance Predictor")
st.subheader("Predict student marks using Machine Learning")
st.write("Adjust the sliders below to see predicted marks.")

study = st.slider("Study Hours", 1, 10, 5)
sleep = st.slider("Sleep Hours", 1, 10, 6)
attendance = st.slider("Attendance", 0, 100, 75)

new_data = pd.DataFrame({
    "study_hours": [study],
    "sleep_hours": [sleep],
    "attendance": [attendance]
})

prediction = model.predict(new_data)
predicted_marks = max(0, min(100, prediction[0]))

st.success(f"Predicted Marks: {predicted_marks:.2f}")


st.subheader("Study Hours vs Marks")

st.scatter_chart(
    df.set_index("study_hours")["marks"]
)
#py -m streamlit run app.py
