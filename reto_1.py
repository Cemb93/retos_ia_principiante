import pandas as pd

df = pd.read_csv(r"https://archive.ics.uci.edu/static/public/186/data.csv")
print(df.head)

# subconjuto = df[df["quality"].isin([5,6,7])]

subconjuto=df[(df["quality"] == 5) | (df["quality"] == 6) | (df["quality"] == 7)]

print("Tamaño del nuevo dataframe: ", subconjuto.shape)