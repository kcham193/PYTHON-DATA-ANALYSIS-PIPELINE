# ============================ PYTHON DATA ANALYSIS PIPELINE ===========================================================

# ================================= IMPORTING NECESSARY LIBRARIES ======================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from  scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report


# ========================== LOADING THE DATASET ==================================
# ========================== Example: Titanic Dataset ========================

data = sns.load_dataset("titanic")
print(data.head())

# =========================== EXPLORATORY DATA ANALYSIS (EDA) ===========================

# ==== checking the shape of the dataset ======
print("Shape of data:", data.shape)

# ==== checking column names and data types =======
print(data.info())

# ==== checking missing values =====
print(data.isnull().sum())

# ==== Summary statistics ==========
print(data.describe())

# ====== frequency count for categorical variables ======
print(data['sex'].value_counts())
print(data['deck'].value_counts())
print(data['embark_town'].value_counts())
print(data['alive'].value_counts())
print(data['alone'].value_counts())
print(data['embarked'].value_counts())
print(data['class'].value_counts())
print(data['who'].value_counts())
print(data['adult_male'].value_counts())

# =============== DATA CLEANING  ==================

# ======= filling missing age with mean (mean imputation) ========
data['age'] = data['age'].fillna(data['age'].mean())

# ======= dropping rows with missing embarked ========
data = data.dropna(subset=['embarked'])

# ======= DESCRIPTIVE STATISTICS ========
# ======= mean age =====
print("Mean age:", data['age'].mean())

# ======= median age =====
print("Median age:", data['age'].median())

# ======= standard deviation age =====
print("Std dev age:", data['age'].std())

# ====== cross tabulation ========
print(pd.crosstab(data['sex'], data['survived']))

# ======================== POPULAR STATISTICAL TESTS ========================
# ====== One-sample t-test: test if mean age differs from 30 ======

t_stat, p_val = stats.ttest_1samp(data['age'],30)
print("\n One -sample t-test:", t_stat, p_val)

#independent t-test: compare age of male vs female

male_age = data[data['sex'] == 'male']['age']
female_age = data[data['sex'] == 'female']['age']
t_stat, p_val = stats.ttest_ind(male_age, female_age)
print("\n independent t-test:", t_stat, p_val)

# paired t-test: (with dummy data)
x = np.random.rand(30)
y = x + np.random.normal(0, 0.1, 30)
t_stat, p_val = stats.ttest_rel(x,y)
print("\n Paired t-test;", t_stat, p_val)

# chi-square test : association between sex and survival

contingency_table = pd.crosstab(data["sex"], data["survived"])
chi2, p, dof , expected = stats.chi2_contingency(contingency_table)

print("\n Chi-square test:", chi2, p)

# ANOVA: Compare age across embark_town groups
anova_stat, p_val = stats.f_oneway(
    data[data['embark_town'] == 'Southampton']['age'],
    data[data['embark_town'] == 'Cherbourg']['age'],
    data[data['embark_town'] == 'Queenstown']['age']
)

print("\n ANOVA test:", anova_stat, p_val)


# correlation (pearson)

corr, p_value = stats.pearsonr(data['age'], data['fare'])
print("\n Pearson correlation between age and fare:", corr, p_value)


# ======================= MODEL TRAINING AND EVALUATION =======================
# ====== Linear Regression: Predicting fare based on age ===============
# features
X = data[['age']]
# target
y = data['fare']

# train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

# fit model
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

# predictions
y_pred = lin_reg.predict(X_test)

# evaluation

print("\n Linear Regression R2:", r2_score(y_test, y_pred))
print(" \n Linear Regression MSE:", mean_squared_error(y_test, y_pred))


# ====== Logistic Regression: Predicting survival based on age ===============

# Predict survival based on age
X = data[['age']]
y = data['survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)

y_pred = log_reg.predict(X_test)

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
# print(classification_report(y_test, y_pred))



# ======================== DATA VISUALIZATION ========================
# Histogram of age
plt.hist(data['age'], bins=30, color='blue', alpha=0.7)
plt.title('Age Distribution')
plt.xlabel('age')
plt.ylabel('Frequency')
plt.show()


# boxplot age vs sex

sns.boxplot(x= "sex", data=data)
plt.title('Age by sex')
plt.show()

# correlation heatmap
sns.heatmap(data.corr(numeric_only = True), annot=True, cmap='coolwarm')
plt.title("correlation Heatmap")
plt.show()