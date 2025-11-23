import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

df = pd.read_csv("https://archive.ics.uci.edu/static/public/186/data.csv")
print(df.head)

# * 2. Hacer un subconjunto con los registros con 'quality' igual a 5, 6, y 7.
quality = 'quality'
filter_one=df[(df[quality] == 5) | (df[quality] == 6) | (df[quality] == 7)]
print(filter_one)

# * 3. Hacer un subconjunto con los registros con 'quality' igual a 5, y 6.
filter_two=df[(df[quality] == 5) | (df[quality] == 6)]
print(filter_two)

# * 4. Definir X con las características desde 0-10
df_filtrado = filter_two.drop(columns=[quality, "color"])
X = df_filtrado.iloc[:, :11]
print(X.shape)


# * 4. Definir y con la característica 'quality'
y = df.loc[df[quality].isin([5, 6]), quality]
print(y.shape)

# * 5. Entrenar un MLPClassifier con los siguientes parámetros: hidden_layer_sizes=(10,10), random_state=10, activation='logistic'.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_escalado = scaler.fit_transform(X_train)
X_test_escalado = scaler.transform(X_test)

clf = MLPClassifier(
    hidden_layer_sizes=(10, 10),
    activation="logistic",
    random_state=10,
    max_iter=500
)

clf.fit(X_train_escalado, y_train)

train_score = clf.score(X_train_escalado, y_train)
test_score = clf.score(X_test_escalado, y_test)

print(f"💪 Accuracy entrenamiento: {train_score:.4f}")
print(f"🧪 Accuracy test: {test_score:.4f}")