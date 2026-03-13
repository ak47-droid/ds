import pandas as pd
df = pd.read_csv("iris.csv")
print(df)
groups = df.groupby('species')
groups.get_group('versicolor')