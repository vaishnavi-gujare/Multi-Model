import streamlit as st
import pandas as pd
import numpy as np
import joblib

lr_model = joblib.load("logistic_regression.pkl")
dt_model = joblib.load("decision_tree_classifier.pkl")
svm_model = joblib.load("svm_classifier.pkl")
knn_model = joblib.load("knn_classifier.pkl")
nb_model = joblib.load("naive_bayes.pkl")

classification_scaler = joblib.load("classification_scaler.pkl")
classification_columns = joblib.load("classification_columns.pkl")

linear_model = joblib.load("linear_regression.pkl")
dt_reg_model = joblib.load("decision_tree_regressor.pkl")
svr_model = joblib.load("svr_regressor.pkl")
knn_reg_model = joblib.load("knn_regressor.pkl")

regression_columns = joblib.load("regression_columns.pkl")

st.title("Multi-Model Prediction App")

problem = st.sidebar.selectbox(
    "Choose Problem Type",
    ["Classification", "Regression"]
)

if problem == "Classification":

    models = {
        "Logistic Regression": lr_model,
        "Decision Tree": dt_model,
        "SVM": svm_model,
        "KNN": knn_model,
        "Naive Bayes": nb_model
    }

    algorithm = st.selectbox(
        "Select Classification Algorithm",
        list(models.keys())
    )

    st.subheader("Employee Attrition Prediction")

    Employee_ID = st.number_input("Employee ID", value=1)
    Age = st.number_input("Age", value=25)
    Job_Level = st.number_input("Job Level", value=1)
    Monthly_Income = st.number_input("Monthly Income", value=30000)
    Hourly_Rate = st.number_input("Hourly Rate", value=50)
    Years_at_Company = st.number_input("Years at Company", value=1)
    Years_in_Current_Role = st.number_input("Years in Current Role", value=1)
    Years_Since_Last_Promotion = st.number_input("Years Since Last Promotion", value=0)
    Work_Life_Balance = st.number_input("Work Life Balance", value=3)
    Job_Satisfaction = st.number_input("Job Satisfaction", value=3)
    Performance_Rating = st.number_input("Performance Rating", value=3)
    Training_Hours_Last_Year = st.number_input("Training Hours Last Year", value=10)
    Project_Count = st.number_input("Project Count", value=3)
    Average_Hours_Worked_Per_Week = st.number_input("Average Hours Worked Per Week", value=40)
    Absenteeism = st.number_input("Absenteeism", value=2)
    Work_Environment_Satisfaction = st.number_input("Work Environment Satisfaction", value=3)
    Relationship_with_Manager = st.number_input("Relationship with Manager", value=3)
    Job_Involvement = st.number_input("Job Involvement", value=3)
    Distance_From_Home = st.number_input("Distance From Home", value=5)
    Number_of_Companies_Worked = st.number_input("Number of Companies Worked", value=1)

    Gender = st.selectbox("Gender", ["Female", "Male"])
    Marital_Status = st.selectbox("Marital Status", ["Divorced", "Married", "Single"])
    Department = st.selectbox("Department", ["Finance", "HR", "IT", "Marketing", "Sales"])
    Job_Role = st.selectbox("Job Role", ["Analyst", "Assistant", "Executive", "Manager"])
    Overtime = st.selectbox("Overtime", ["No", "Yes"])

    input_df = pd.DataFrame([{
        "Employee_ID": Employee_ID,
        "Age": Age,
        "Job_Level": Job_Level,
        "Monthly_Income": Monthly_Income,
        "Hourly_Rate": Hourly_Rate,
        "Years_at_Company": Years_at_Company,
        "Years_in_Current_Role": Years_in_Current_Role,
        "Years_Since_Last_Promotion": Years_Since_Last_Promotion,
        "Work_Life_Balance": Work_Life_Balance,
        "Job_Satisfaction": Job_Satisfaction,
        "Performance_Rating": Performance_Rating,
        "Training_Hours_Last_Year": Training_Hours_Last_Year,
        "Project_Count": Project_Count,
        "Average_Hours_Worked_Per_Week": Average_Hours_Worked_Per_Week,
        "Absenteeism": Absenteeism,
        "Work_Environment_Satisfaction": Work_Environment_Satisfaction,
        "Relationship_with_Manager": Relationship_with_Manager,
        "Job_Involvement": Job_Involvement,
        "Distance_From_Home": Distance_From_Home,
        "Number_of_Companies_Worked": Number_of_Companies_Worked,
        "Gender": Gender,
        "Marital_Status": Marital_Status,
        "Department": Department,
        "Job_Role": Job_Role,
        "Overtime": Overtime
    }])

    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=classification_columns, fill_value=0)
    input_scaled = classification_scaler.transform(input_df)

    if st.button("Predict"):

        prediction = models[algorithm].predict(input_scaled)

        if prediction[0] == 1:
            st.success("Prediction: Employee will leave the company.")
        else:
            st.success("Prediction: Employee will stay in the company.")
if problem == "Regression":

    models = {
        "Linear Regression": linear_model,
        "Decision Tree": dt_reg_model,
        "SVR": svr_model,
        "KNN": knn_reg_model
    }

    algorithm = st.selectbox(
        "Select Regression Algorithm",
        list(models.keys())
    )

    st.subheader("Insurance Cost Prediction")

    age = st.number_input("Age", value=25)
    bmi = st.number_input("BMI", value=25.0)
    children = st.number_input("Children", value=0)

    sex = st.selectbox(
        "Sex",
        ["Female", "Male"]
    )

    smoker = st.selectbox(
        "Smoker",
        ["No", "Yes"]
    )

    region = st.selectbox(
        "Region",
        ["Northeast", "Northwest", "Southeast", "Southwest"]
    )

    input_data = {
        "age": age,
        "bmi": bmi,
        "children": children,
        "sex_male": 1 if sex == "Male" else 0,
        "smoker_yes": 1 if smoker == "Yes" else 0,
        "region_northwest": 1 if region == "Northwest" else 0,
        "region_southeast": 1 if region == "Southeast" else 0,
        "region_southwest": 1 if region == "Southwest" else 0
    }

    input_df = pd.DataFrame([input_data])

    input_df = input_df.reindex(
        columns=regression_columns,
        fill_value=0
    )

    if st.button("Predict"):

        prediction = models[algorithm].predict(input_df)

        st.success(f"Predicted Insurance Cost: {prediction[0]:.2f}")