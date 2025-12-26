import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
import base64, zlib, pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


eps = np.finfo(np.float64).eps

def predict(cipher_text, model, vectorizer):
    X = vectorizer.transform([cipher_text])
    
    prob = model.predict_proba(X)[0, 1]
    
    label = 1 if prob >= 0.5 else 0
    
    return label, prob

csv_file = "data/cipher_objective.csv"
df = pd.read_csv(csv_file)


df['class'] = df['class'].map({'default': 0, 'exit': 1})
y = df['class'].values.reshape(-1, )

vectorizer = CountVectorizer(analyzer='char', ngram_range=(2,4), max_features=10000)
X = vectorizer.fit_transform(df['text']).toarray()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Start training...")
model = LogisticRegression(max_iter=6000, tol =1e-5, random_state =42)
model.fit(X_train, y_train)
weights = model.coef_[0]
bias = model.intercept_[0]

print("Bias:", bias)
print("Weights shape:", weights.shape)


new_cipher = """}dQZU(Ddua:1B[I*p(+':@ALW`Nt{Do=oDN.)B6>uJqs4Tcv"Bg_v-W7nKk(iJr-Q/I^(.'Mxa<n~bUV1N,O~j6zPtdzb?Tw6Q.V"""
label, prob = predict(new_cipher, model, vectorizer)
if label == 1:
    print(f"Predicted: exit, probability={prob:.4f}")
else:
    print(f"Predicted: default, probability={prob:.4f}")
new_cipher2 = """dS\\jYPd?t1k:L-~d1<2M264/\\FnZ83!N:onosQ8qD.Q4Q7ZdX>At"KfBh&q=tUOK*t%:>uFFT|GOUbhteQhZ\\L\'7A<NZhK@._c|V"""
label, prob = predict(new_cipher2, model, vectorizer)
if label == 1:
    print(f"Predicted: exit, probability={prob:.4f}")
else:
    print(f"Predicted: default, probability={prob:.4f}")
new_cipher3 = """dS\\jYPd?t1k:L-~d1<2M264/\\FnZ83!N:onosQ8qD.Q4Q7ZdX>At"KfBh&q=tUOK*t%:>uFFT|GOUbhteQhZ\\L\'7A<NZhK@._c|V"""
label, prob = predict(new_cipher2, model, vectorizer)
if label == 1:
    print(f"Predicted: exit, probability={prob:.4f}")
else:
    print(f"Predicted: default, probability={prob:.4f}")

model_bundle = {"weights": weights, "bias": bias, "vocab": vectorizer.vocabulary_}

# Compress + encode
blob = base64.b64encode(zlib.compress(pickle.dumps(model_bundle))).decode()

# Print the inline loader code
print(f"""
import base64, zlib, pickle, numpy as np
def get_model():
    data = zlib.decompress(base64.b64decode('''{blob}'''))
    bundle = pickle.loads(data)
    weights = bundle['weights']
    bias = bundle['bias']
    vocab = bundle['vocab']
    return weights, bias, vocab
""")