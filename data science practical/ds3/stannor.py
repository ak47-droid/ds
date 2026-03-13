import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
df=pd.read_csv('wine.csv',header=None,usecols=[0,1,2],skiprows=1)
df.columns=['Alcohol','Malic acid','classlabel']
print("original dataFrame:")
print(df)
scaling=MinMaxScaler()
scaled_value=scaling.fit_transform(df[['Alcohol','Malic acid']])
df[['Alcohol','Malic acid']]=scaled_value
print("\n Dataframe after Minmax scaling")
print(df)
scaling=StandardScaler()
scaled_standardvalue=scaling.fit_transform(df[['Alcohol','Malic acid']])
df[['Alcohol','Malic acid']]=scaled_standardvalue
print("\n Dataframe after Standard scaling")
print(df)