import pandas as pd
df=pd.read_csv("titanic.csv")
print(df)
df.head(10)
print("Dataset after filling NA values with 0:")
df2=df.fillna(0)
print(df2)