import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page Configuration
st.set_page_config(page_title="Energy Prediction App", layout="wide")

# --- SIDEBAR SECTION ---
st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("Yahan se data upload karein aur values change karein.")

# 1. File Upload in Sidebar
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

# --- MAIN PAGE HEADER ---
st.title("☀️ Renewable Energy Prediction")
st.markdown("End-to-end machine learning solution for forecasting.")

@st.cache_data
def load_data(file):
    try:
        if file is not None:
            df = pd.read_csv(file)
        else:
            df = pd.read_csv('Dataset.csv')
        
        df.columns = df.columns.str.strip() # Remove spaces
        df = df.fillna(df.median(numeric_only=True))
        
        # Target column finding logic
        possible_names = ['normalized_label', 'Normalized_Label', 'energy_output']
        target = next((col for col in possible_names if col in df.columns), None)
        
        if target is None:
            st.error("Target column nahi mili! Make sure CSV mein 'normalized_label' column ho.")
            return None, None, None, None
            
        X = df.drop(columns=[target])
        y = df[target]
        
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        
        return df, X_scaled, y, scaler, target
    except Exception as e:
        st.sidebar.warning("Waiting for CSV file...")
        return None, None, None, None, None

# Load Data
df, X_scaled, y, scaler, target_col = load_data(uploaded_file)

if df is not None:
    # --- SIDEBAR INPUTS FOR PREDICTION ---
    st.sidebar.divider()
    st.sidebar.header("🔮 Input Weather Data")
    
    user_input_data = {}
    # Har feature ke liye sidebar mein ek input box banana
    for col in X_scaled.columns:
        mean_val = float(df[col].mean())
        user_input_data[col] = st.sidebar.number_input(f"{col}", value=mean_val)
    
    # --- TASK 1: PREPROCESSING ---
    st.header("📂 Data Insights")
    st.success("Data successfully processed!")
    col_a, col_b = st.columns(2)
    col_a.write("**Data Preview:**")
    col_a.dataframe(df.head(5))
    col_b.write("**Missing Values:**")
    col_b.write(df.isnull().sum())

    # --- TASK 2: EDA ---
    st.divider()
    st.header("📊 Exploratory Data Analysis")
    c1, c2 = st.columns(2)
    with c1:
        feat = st.selectbox("Select Feature for Distribution", X_scaled.columns)
        fig1, ax1 = plt.subplots()
        sns.histplot(df[feat], kde=True, color="green")
        st.pyplot(fig1)
    with c2:
        st.write("**Correlation Matrix**")
        fig2, ax2 = plt.subplots()
        sns.heatmap(df.select_dtypes(include=[np.number]).corr(), cmap='YlGnBu')
        st.pyplot(fig2)

    # --- TASK 3: MODEL TRAINING ---
    st.divider()
    st.header("🤖 Model Performance")
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100)
    }
    
    trained_models = {}
    scores = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        trained_models[name] = m
        p = m.predict(X_test)
        scores.append({"Model": name, "R2": r2_score(y_test, p), "MAE": mean_absolute_error(y_test, p)})
    
    st.table(pd.DataFrame(scores))

    # --- TASK 4 & 5: PREDICTION ---
    st.divider()
    st.header("🚀 Final Prediction")
    selected_model = st.selectbox("Choose Model", list(models.keys()))
    
    if st.button("Generate Forecast"):
        input_df = pd.DataFrame([user_input_data])
        scaled_input = scaler.transform(input_df)
        prediction = trained_models[selected_model].predict(scaled_input)[0]
        
        st.metric(label="Predicted Energy Potential", value=f"{prediction:.4f}")
        
        avg_val = df[target_col].mean()
        if prediction > avg_val:
            st.success("High Energy Potential! ☀️")
        else:
            st.warning("Low Energy Potential. ☁️")

else:
    st.info("👈 Sidebar se CSV file upload karein ya project folder mein 'Dataset.csv' rakhein.")