#This file handles loading datasets.


import pandas as pd

def load_csv_from_url(url):
    try:
        data=pd.read_csv(url)
        return data
    except Exception as e:
        print(f"Could not load Dataset from URL: {e}")

def load_uploaded_csv(uploaded_file):
    try:
        data=pd.read_csv(uploaded_file)
        return data
    except Exception as e:
        print(f"Could not load uploaded CSV: {e}")
  