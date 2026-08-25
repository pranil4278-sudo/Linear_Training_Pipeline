#This file contains the actual machine-learning pipeline.


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_squared_error , r2_score , mean_absolute_error)

import joblib

def train_model(data,feature_columns,target_column):

    X=data[feature_columns]
    y=data[target_column]

    X=X.copy()
    y=y.copy()

    X=X.fillna(X.mean())
    y=y.fillna(y.mean())


    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.20,random_state=42)

    model=LinearRegression()

    model.fit(X_train,y_train)

    predictions=model.predict(X_test)

    mse=mean_squared_error(y_test,predictions)
    r2=r2_score(y_test,predictions)
    mae=mean_absolute_error(y_test,predictions)
    rmse=np.sqrt(mse)

    metrics={
        "MAE":mae,
        "MSE":mse,
        "RMSE":rmse,
        "R2 Score":r2
    }

    joblib.dump(model,"models/trained_model.pkl")

    return model,metrics,X_test,y_test,predictions