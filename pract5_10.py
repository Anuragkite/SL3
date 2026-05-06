#5 Logisitic regression 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix

df = pd.read_csv('Social_Network_Ads.csv')

print(df.head())

le = LabelEncoder()

df['Gender_enc'] = le.fit_transform(df['Gender'])

X = df[['Age', 'EstimatedSalary', 'Gender_enc']]
y = df['Purchased']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = LogisticRegression()

model.fit(x_train, y_train)

predictions = model.predict(x_test)

cm = confusion_matrix(y_test, predictions)

print(cm)


#6th Naive Bayes
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix

df = pd.read_csv('Iris.csv')

X = df.drop('Species', axis=1)
y = df['Species']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = GaussianNB()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

cm = confusion_matrix(y_test, y_pred)

print(cm)



#7th NLP 


import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

document = """
Natural Language Processing is a subfield of Artificial Intelligence.
"""

tokens = word_tokenize(document)

print(tokens)

pos = pos_tag(tokens)

print(pos)

stop_words = set(stopwords.words('english'))

filtered = [w for w in tokens if w.lower() not in stop_words]

print(filtered)

stemmer = PorterStemmer()

stemmed = [stemmer.stem(w) for w in filtered]

print(stemmed)

lemmatizer = WordNetLemmatizer()

lemmatized = [lemmatizer.lemmatize(w) for w in filtered]

print(lemmatized)

text = [
    "Natural Language Processing",
    "Machine Learning"
]

vectorizer = TfidfVectorizer()

tfidf = vectorizer.fit_transform(text)

print(tfidf.toarray())


#8th Titanic Visualization

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("titanic_dataset.csv")

sns.countplot(x='Sex', data=df)
plt.show()

sns.countplot(x='Sex', hue='Survived', data=df)
plt.show()

sns.countplot(x='Pclass', hue='Survived', data=df)
plt.show()

plt.hist(df['Fare'], bins=20)
plt.show()

#9th Boxplot Visualization
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset('titanic')

sns.boxplot(
    x='sex',
    y='age',
    hue='survived',
    data=df
)

plt.show()

#10 IRis visualization

import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset('iris')

sns.scatterplot(x='sepal_length', y='sepal_width', hue='species', data=df)

plt.show()



#10 Iris visualization  


import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset('iris')

print(df.dtypes)

df.hist(figsize=(8,6))
plt.show()

df.plot(
    kind='box',
    subplots=True,
    layout=(2,2),
    figsize=(8,6)
)

plt.show()

Q1 = df['sepal_length'].quantile(0.25)
Q3 = df['sepal_length'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df['sepal_length'] < lower) |
    (df['sepal_length'] > upper)
]

print(outliers)