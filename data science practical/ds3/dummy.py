import pandas as pd
iris=pd.read_csv('iris.csv')
print(iris)
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
iris['code']=le.fit_transform(iris['species'])
print(iris)