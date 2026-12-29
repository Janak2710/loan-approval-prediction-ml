import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

df = pd.read_csv("loan_approval_data.csv")

print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())

# Handle Missing Values

categorial_column = df.select_dtypes(include = ["str"]).columns
numerical_column = df.select_dtypes(include = ["float64"]).columns
#numerical_column = df.select_dtypes(include = ["number"]).columns

print(categorial_column)
print(numerical_column)
print(categorial_column.size + numerical_column.size)

numerical_imputer = SimpleImputer(strategy = "mean")
df[numerical_column] = numerical_imputer.fit_transform(df[numerical_column])
categorial_imputer = SimpleImputer(strategy = "most_frequent")
df[categorial_column] = categorial_imputer.fit_transform(df[categorial_column])

print(df.head())
print(df.isnull().sum())

# EDA - (Exploratory Data Analysis)
# how balanced our classes are ?

classes_count = df["Loan_Approved"].value_counts()
plt.pie(classes_count, labels = ["No", "Yes"], autopct = "%1.1f%%")
plt.title("Is Loan Approved or Not ?")

print(plt.show())

# Analysis Categories

gender_count = df["Gender"].value_counts()
ax = sns.barplot(gender_count)
ax.bar_label(ax.containers[0])

print(plt.show())

education_count = df["Education_Level"].value_counts()
ax = sns.barplot(education_count)
ax.bar_label(ax.containers[0])

print(plt.show())

# Analysis Incomes

sns.histplot(data = df, x = "Applicant_Income", bins = 20)
print(plt.show())

sns.histplot(data = df, x = "Coapplicant_Income", bins = 20)
print(plt.show())

# Outliears - Box Plots

sns.boxplot(data = df, x = "Loan_Approved", y = "Applicant_Income")
print(plt.show())

fig, axes = plt.subplots(2, 2)

sns.boxplot(ax = axes[0, 0], data = df, x = "Loan_Approved", y = "Applicant_Income")
sns.boxplot(ax = axes[0, 1], data = df, x = "Loan_Approved", y = "Credit_Score")
sns.boxplot(ax = axes[1, 0], data = df, x = "Loan_Approved", y = "DTI_Ratio")
sns.boxplot(ax = axes[1, 1], data = df, x = "Loan_Approved", y = "Savings")

plt.tight_layout()

print(plt.show())

# Credit Score With Loan Approved

sns.histplot(data = df, x = "Credit_Score", hue = "Loan_Approved", bins = 20, multiple = "dodge")
print(plt.show())

sns.histplot(data = df, x = "Applicant_Income", hue = "Loan_Approved", bins = 20, multiple = "dodge")
print(plt.show())

# Remove Applicant ID

df = df.drop("Applicant_ID", axis = 1)
print(df.head())

# Encoding

le = LabelEncoder()
df["Education_Level"] = le.fit_transform(df["Education_Level"])
df["Loan_Approved"] = le.fit_transform(df["Loan_Approved"])

print(df.head())

columns = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]

ohe = OneHotEncoder(drop = "first", sparse_output = False, handle_unknown = "ignore")

encoded = ohe.fit_transform(df[columns])

encoded_df = pd.DataFrame(encoded, columns = ohe.get_feature_names_out(columns), index = df.index)

print(encoded_df.head())

df = pd.concat([df.drop(columns = columns), encoded_df], axis = 1)

print(df.head())
print(df.info())

# Correlation Heatmap

num_column = df.select_dtypes(include = "number")
corr_matrix = num_column.corr()

plt.figure(figsize = (15, 8))
sns.heatmap(corr_matrix, annot = True, fmt = ".2f", cmap = "coolwarm")

print(num_column["Loan_Approved"].sort_values(ascending = False))
print(plt.show())

# Train-Test-Split + Feature Scaling

X = df.drop("Loan_Approved", axis = 1)
y = df["Loan_Approved"]

print(X.head())
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

print(X_train.head())
print(X_test.head())

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(X_train_scaled)
print(X_test_scaled)

# Train & Evaluate Models

# Logistic Regression

logistic_model = LogisticRegression()
logistic_model.fit(X_train_scaled, y_train)

y_pred = logistic_model.predict(X_test_scaled)

# Evaluation

print("Logistic Regression Model")
print("Precision :",precision_score(y_test, y_pred))
print("Recall :",recall_score(y_test, y_pred))
print("F1 :",f1_score(y_test, y_pred))
print("Accuracy :",accuracy_score(y_test, y_pred))
print("CM :",confusion_matrix(y_test, y_pred))

# KNN

knn_model = KNeighborsClassifier(n_neighbors = 5)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)

# Evaluation

print("KNN Model")
print("Precision :",precision_score(y_test, y_pred))
print("Recall :",recall_score(y_test, y_pred))
print("F1 :",f1_score(y_test, y_pred))
print("Accuracy :",accuracy_score(y_test, y_pred))
print("CM :",confusion_matrix(y_test, y_pred))

# Navie Bayes

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)

y_pred = nb_model.predict(X_test_scaled)

# Evaluation

print("Navie Bayes Model")
print("Precision :",precision_score(y_test, y_pred))
print("Recall :",recall_score(y_test, y_pred))
print("F1 :",f1_score(y_test, y_pred))
print("Accuracy :",accuracy_score(y_test, y_pred))
print("CM :",confusion_matrix(y_test, y_pred))

# Best Model on the basis of Precision => Navie Bayes

# Feature Engineering

# Add or Tansform features
df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2

#df["Applicant_Income_log"] = np.log1p(df["Applicant_Income"])

X = df.drop(columns = ["Loan_Approved", "Credit_Score", "DTI_Ratio"]) # Applicant_Income
y = df["Loan_Approved"]

# Train-Test-Split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

# Scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(X_train.head())

# Logistic Regression

logistic_model = LogisticRegression()
logistic_model.fit(X_train_scaled, y_train)

y_pred = logistic_model.predict(X_test_scaled)

# Evaluation

print("Logistic Regression Model")
print("Precision :",precision_score(y_test, y_pred))
print("Recall :",recall_score(y_test, y_pred))
print("F1 :",f1_score(y_test, y_pred))
print("Accuracy :",accuracy_score(y_test, y_pred))
print("CM :",confusion_matrix(y_test, y_pred))

# KNN

knn_model = KNeighborsClassifier(n_neighbors = 5)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)

# Evaluation

print("KNN Model")
print("Precision :",precision_score(y_test, y_pred))
print("Recall :",recall_score(y_test, y_pred))
print("F1 :",f1_score(y_test, y_pred))
print("Accuracy :",accuracy_score(y_test, y_pred))
print("CM :",confusion_matrix(y_test, y_pred))

# Navie Bayes

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)

y_pred = nb_model.predict(X_test_scaled)

# Evaluation

print("Navie Bayes Model")
print("Precision :",precision_score(y_test, y_pred))
print("Recall :",recall_score(y_test, y_pred))
print("F1 :",f1_score(y_test, y_pred))
print("Accuracy :",accuracy_score(y_test, y_pred))
print("CM :",confusion_matrix(y_test, y_pred))