#spam mail detection
# import required libraries
import pandas as pd #handles dataset 
from sklearn.model_selection import train_test_split #fair evaluation
from sklearn.feature_extraction.text import TfidfVectorizer #turn text into numbers
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, f1_score
#load datset 
import pandas as pd
df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

#print(df.head())

#explore data EDA
#print(df['label'].value_counts())

#preprocess(lowercase, remove stopwords, clean punctuations)
#convert words to numbers (TF-IDF or bag of words)
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words='english'
)

X = vectorizer.fit_transform(df['message'])
y = df['label']
#Defined X (features) and y (labels)in above lines 
#test train split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#train classifier
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
model.fit(X_train, y_train)
# make predictions
from sklearn.metrics import accuracy_score, precision_score,f1_score,classification_report
y_pred = model.predict(X_test)


# evaluate using accuracy, precision and fi score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='spam')
f1 = f1_score(y_test, y_pred, pos_label='spam')
'''print("Accuracy:", accuracy)
print("Precision:", precision)
print("F1 Score:", f1)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))'''

# take input from user
user_message = input("Enter your message: ")

# transform the user input using the same TF-IDF vectorizer
user_vector = vectorizer.transform([user_message])

# predict using the trained model
prediction = model.predict(user_vector)[0]

# show result
if prediction == 'spam':
    print("The message is classified as: SPAM ")
else:
    print("The message is classified as: HAM ")




