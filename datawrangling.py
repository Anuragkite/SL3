#1st

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

df = pd.read_csv("titanic_dataset.csv")

print(df.head())
print(df.info())

df['Age'] = df['Age'].fillna(df['Age'].mean()).astype(int)

le = LabelEncoder()

df['Sex'] = le.fit_transform(df['Sex'].astype(str))
df['Embarked'] = le.fit_transform(df['Embarked'].astype(str))

scaler = MinMaxScaler()

df['Age_norm'] = scaler.fit_transform(df[['Age']])

print(df.head())



#2nd practical
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "Name": ["A","B","C","D","E","F","G"],
    "Math": [85,90,np.nan,70,60,75,88],
    "English": [78,np.nan,85,60,72,80,89],
    "Science": [92,88,84,np.nan,75,77,91]
})

df = df.fillna(df.mean(numeric_only=True))

df['Result'] = df['Math'].apply(lambda x: 1 if x >= 50 else 0)

df['Math_norm'] = (df['Math'] - df['Math'].min()) / (df['Math'].max() - df['Math'].min())

df['Mean'] = df[['Math','English','Science']].mean(axis=1)

df['Grade'] = df['Mean'].apply(
    lambda x: 'A' if x>=80 else ('B' if x>=60 else 'C')
)

print(df)


#3rd practical
import pandas as pd

df = pd.read_csv("Iris.csv")

print(df.head())

grouped = df.groupby('Species')

print(grouped['SepalLengthCm'].describe())

setosa = df[df['Species'] == 'Iris-setosa']
versicolor = df[df['Species'] == 'Iris-versicolor']
virginica = df[df['Species'] == 'Iris-virginica']

print(setosa.describe())
print(versicolor.describe())
print(virginica.describe())


#4th practical 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("housing.csv")

print(df.head())

X = df.drop('MEDV', axis=1)
y = df['MEDV']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = LinearRegression()

model.fit(x_train, y_train)

predictions = model.predict(x_test)

print(predictions)