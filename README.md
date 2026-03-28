#  Diabetes Prediction Machine Learning Project

##  Overview
This project focuses on analyzing the diabetes dataset and building machine learning models to predict disease progression. It demonstrates the complete data science workflow, including data exploration, visualization, model training, and evaluation.

##  Dataset
The dataset used in this project is the built-in diabetes dataset from Scikit-learn.

- Contains medical features of patients  
- Target variable represents disease progression after one year  

##  Technologies Used
- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Seaborn  
- Scikit-learn  

##  Project Workflow

### 1. Data Loading
- Loaded dataset using Scikit-learn  
- Converted into a Pandas DataFrame  

### 2. Exploratory Data Analysis (EDA)
- Checked dataset shape, structure, and summary statistics  
- Identified feature distributions and relationships  

### 3. Data Visualization
- Correlation heatmap  
- Target distribution plot  
- Scatter plot (BMI vs Target)  

### 4. Model Building
Two models were trained:

- Linear Regression  
- Random Forest  

### 5. Model Evaluation
- Evaluated models using R² Score  
- Compared performance of both models  

### 6. Feature Importance
- Used Random Forest to identify important features  
- Found key variables influencing diabetes progression  

##  Key Insights
- BMI is the most important feature affecting diabetes progression  
- Linear relationships exist in the dataset  
- Linear Regression outperformed Random Forest  

##  Results
- Linear Regression provided better prediction accuracy  
- Random Forest helped in understanding feature importance  

##  Project Structure
Diabetes_ML.ipynb   # Main notebook with full implementation  
README.md           # Project documentation  

##  Conclusion
This project demonstrates:
- Data preprocessing and analysis  
- Visualization techniques  
- Machine learning model implementation  
- Model evaluation and interpretation  

It is a great beginner-friendly project for understanding regression problems in machine learning.

## Future Improvements
- Hyperparameter tuning  
- Try advanced models (XGBoost, Gradient Boosting)  
- Deploy model using Flask or Streamlit  