#iris dataset 
from sklearn.datasets import load_iris
import pandas as pd 
iris=load_iris()
df=pd.DataFrame(iris.data,columns=iris.feature_names)
df["species"]=iris.target

df['species'] = df['species'].map({
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica'
})
import seaborn as sns
import matplotlib.pyplot as plt
sns.scatterplot(
    x='petal length (cm)',
    y='petal width (cm)',
    hue='species',
    data=df
)
plt.show()

from sklearn.model_selection import train_test_split
X=df.drop('species', axis=1)
y=df['species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
from sklearn.linear_model import LogisticRegression
model=LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train,y_train)
y_pred_knn = knn.predict(X_test)
from sklearn.metrics import accuracy_score

log_acc = accuracy_score(y_test, y_pred)
knn_acc = accuracy_score(y_test, y_pred_knn)

print("Logistic Regression Accuracy:", log_acc)
print("KNN Accuracy:", knn_acc)
from sklearn.metrics import classification_report

print("Logistic Regression Report")
print(classification_report(y_test, y_pred))

print("KNN Report")
print(classification_report(y_test, y_pred_knn))


