import pandas as pd
df=pd.read_csv("studentdata.csv")

x=df.drop(columns=["Marks"])
y=df["Marks"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

from sklearn.tree import DecisionTreeRegressor
model=DecisionTreeRegressor()
model.fit(x_train,y_train)

# build streamlit app to predict the target value based on the input features
import streamlit as st
st.title("Student Marks Prediction")
study_hours=st.number_input("Study Hours",min_value=0.5,max_value=10.0,step=0.5)
sleep_hours=st.number_input("Sleep Hours",min_value=0.0,max_value=12.0,step=0.5)
attendance=st.number_input("Attendance",min_value=0,max_value=100,step=1)
if st.button("Predict"):
    input_data=pd.DataFrame({"StudyHours":[study_hours],"SleepHours":[sleep_hours],"Attendance":[attendance]})
    prediction=model.predict(input_data)
    st.write("Predicted Marks:", prediction[0])
