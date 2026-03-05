import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Set page title
st.title("ML Model Deployment with Streamlit")

# uploading dataset
upload_file = st.file_uploader("Upload dataset",type=["csv"])
if upload_file is not None:
    df = pd.read_csv(upload_file)
    st.write("Dataset Preview:")
    st.dataframe(df.head())
# Select input and output features
    st.write("Select Input and Output Features:")
    input_features = st.multiselect("Select Input Features", options=df.columns)
    output_feature = st.selectbox("Select Output Feature", options=df.columns)
# Train the model
    model = LinearRegression()
    if input_features and output_feature:
            X = df[input_features]
            y = df[output_feature]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            model.fit(X_train, y_train)
    else:
            st.write("Please select input and output features.")
# give an input for making predictions
    st.write("Make Predictions:")
    input_data = {}
    for feature in input_features:
        value = st.number_input(f"Enter value for {feature}")
        input_data[feature] = value
    if st.button("Predict"):
        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)
        st.write(f"Predicted {output_feature}: {prediction[0]}")
