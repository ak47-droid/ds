import pandas as pd
d=pd.read_csv("titanic.csv")
df=pd.DataFrame(d)
df2=df.loc[df['Age']>20]
print(df2)
