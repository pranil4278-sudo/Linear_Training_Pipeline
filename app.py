# This is Simple Streamlit frontend

import streamlit as st
import pandas as pd
import os 
import joblib   

from train import train_model
from utils import load_csv_from_url, load_uploaded_csv


st.set_page_config(
    page_title="Linear Regression Pipeline", 
    page_icon="🤖",
    layout="wide"
    )

st.title("🤖 Linear Regression Pipeline")

st.write(
    "Upload a CSV dataset or load a CSV URL",
    "Select the feature and target columns",
    "and train a Linear Regression Model",
    )

st.subheader("1.Dataset")

input_type=st.radio(
      "Choose dataset source:",
    ["Upload CSV", "CSV URL"]
)

data=None

if input_type=="Upload CSV":

     uploaded_file = st.file_uploader(
        "Upload your CSV dataset",
        type=["csv"]
    )
     if uploaded_file is not None:
        try:
            data = load_uploaded_csv(uploaded_file)
            st.success("Dataset loaded successfully!")
        except Exception as e:
            st.error(str(e))

else:

    url = st.text_input("Enter the CSV URL")

    if url:

        try:
            data=load_csv_from_url(url)
            st.success("Dataset loaded successfully!")

        except Exception as e:
            st.error(str(e))

if data is not None:

    st.subheader("2. Dataset Preview")
    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.write(
        f"Rows: **{data.shape[0]}**"
    )

    st.write(
        f"Columns: **{data.shape[1]}**"
    )

    numeric_columns = data.select_dtypes(include=['number']).columns.tolist()


    if len(numeric_columns) < 2:

        st.error(
            "Linear Regression requires at least "
            "one numeric feature and one numeric target."
        )

    else:

        st.subheader("3. Select Features and Target")

        feature_columns = st.multiselect(
            "Select Feature Columns (X)",
            options=numeric_columns
        )

        target_column = st.selectbox(
            "Select Target Column (y)",
            options=numeric_columns
        )


        if st.button(
            "🚀 Train Linear Regression Model",
            type="primary"
        ):

            if len(feature_columns) == 0:

                st.error(
                    "Please select at least one feature column."
                )

            elif target_column in feature_columns:

                st.error(
                    "Target column cannot also be a feature."
                )

            else:

                with st.spinner(
                    "Training Linear Regression model..."
                ):

                    try:

                        model, metrics, X_test, y_test, predictions = train_model(
                            data,
                            feature_columns,
                            target_column
                        )


                       

                        st.success(
                            "Model trained successfully! 🎉"
                        )


                        st.subheader("4. Model Performance")


                        col1, col2, col3, col4 = st.columns(4)


                        col1.metric(
                            "MAE",
                            f"{metrics['MAE']:.4f}"
                        )

                        col2.metric(
                            "MSE",
                            f"{metrics['MSE']:.4f}"
                        )

                        col3.metric(
                            "RMSE",
                            f"{metrics['RMSE']:.4f}"
                        )

                        col4.metric(
                            "R2 Score",
                            f"{metrics['R2 Score']:.4f}"
                        )


                        

                        st.subheader(
                            "5. Actual vs Predicted"
                        )


                        comparison = pd.DataFrame({

                            "Actual": y_test.values,

                            "Predicted": predictions

                        })


                        st.dataframe(
                            comparison.head(20),
                            use_container_width=True
                        )


                        # ---------------------------------------
                        # Download model
                        # ---------------------------------------

                        st.subheader(
                            "6. Download Trained Model"
                        )


                        model_path = "models/trained_model.pkl"


                        if os.path.exists(model_path):

                            with open(
                                model_path,
                                "rb"
                            ) as model_file:

                                st.download_button(

                                    label="⬇️ Download Model",

                                    data=model_file,

                                    file_name="linear_regression_model.pkl",

                                    mime="application/octet-stream"
                                )


                    except Exception as e:

                        st.error(
                            f"Training failed: {e}"
                        )