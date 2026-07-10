import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
dataset=pd.read_csv("C:/Users/Harshitha/OneDrive/Desktop/BML EX/EX1.csv")
df=pd.DataFrame(dataset)
print(df)
x=df.iloc[:,:-1].values
y=df.iloc[:,-1].values
print(x)
print(y)
a= df.isnull().sum()
print(a)
from sklearn.impute import SimpleImputer
imputer= SimpleImputer(missing_values=np.nan,strategy='most_frequent')
imputer.fit(x[:,1:3])
x[:,1:3]=imputer.transform(x[:,1:3])
print(x)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), [0])],
    remainder='passthrough'
)
x = np.array(ct.fit_transform(x))
print(x)
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=1
)
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train[:, 1:] = sc.fit_transform(x_train[:, 1:])
x_test[:, 1:] = sc.transform(x_test[:, 1:].astype(float))
print("X Train:")
print(x_train)
print("X Test:")
print(x_test)
print("Y Train:")
print(y_train)
print("Y Test:")
print(y_test)