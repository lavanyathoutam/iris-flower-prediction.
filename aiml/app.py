import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page Configuration
st.set_page_config(page_title="Iris Classification", page_icon="🌸", layout="wide")

# Title and Description
st.title("🌸 Iris Flower Classification App")
st.markdown("""
This app classifies Iris flowers into three species: **Setosa**, **Versicolor**, and **Virginica**.
You can explore the data, train different models, and evaluate their performance.
""")

# Load Dataset
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    return df, iris.target_names

df, target_names = load_data()

# Sidebar
st.sidebar.header("Model Configuration")

# Show Data
if st.sidebar.checkbox("Show Raw Data", False):
    st.subheader("Iris Dataset")
    st.write(df)

# Visualizations
st.sidebar.subheader("Visualization")
plot_type = st.sidebar.selectbox("Choose Plot Type", ["Scatter Plot", "Pair Plot", "None"])

if plot_type == "Scatter Plot":
    st.subheader("Scatter Plot")
    x_axis = st.selectbox("X-Axis", df.columns[:-2])
    y_axis = st.selectbox("Y-Axis", df.columns[:-2], index=1)
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x=x_axis, y=y_axis, hue="species_name", ax=ax)
    st.pyplot(fig)

elif plot_type == "Pair Plot":
    st.subheader("Pair Plot")
    fig = sns.pairplot(df, hue="species_name")
    st.pyplot(fig)

# Model Building
st.sidebar.subheader("Train Model")
model_option = st.sidebar.selectbox("Select Classifier", ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree"])

split_size = st.sidebar.slider("Test Split Size", 0.1, 0.5, 0.2)
random_state = st.sidebar.number_input("Random Seed", 1, 100, 42)

if st.sidebar.button("Train"):
    # Data Preparation
    X = df.iloc[:, :-2] # Features
    y = df['species']   # Target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=split_size, random_state=random_state)
    
    model = None
    if model_option == "Logistic Regression":
        model = LogisticRegression(max_iter=200)
    elif model_option == "K-Nearest Neighbors":
        k = st.sidebar.slider("K (Neighbors)", 1, 20, 5)
        model = KNeighborsClassifier(n_neighbors=k)
    elif model_option == "Decision Tree":
        depth = st.sidebar.slider("Max Depth", 1, 20, 5)
        model = DecisionTreeClassifier(max_depth=depth, random_state=random_state)
    
    # Training
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Evaluation
    st.subheader(f"Model Results: {model_option}")
    accuracy = accuracy_score(y_test, y_pred)
    st.metric("Accuracy", f"{accuracy:.4f}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names, ax=ax_cm)
        st.pyplot(fig_cm)
        
    with col2:
        st.write("Classification Report")
        report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose())

