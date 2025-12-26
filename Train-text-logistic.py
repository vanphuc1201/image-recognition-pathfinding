import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
import base64, zlib, pickle
import numpy as np


eps = np.finfo(np.float64).eps

def predict(cipher_text):
    X = vectorizer.transform([cipher_text]).toarray()
    
    prob = sigmoid(X @ weights + bias)[0,0]
    
    label = 1 if prob >= 0.5 else 0
    
    return label, prob

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def binary_cross_entropy(X, y, weights, bias):
    z = X @ weights + bias
    y_pred = sigmoid(z)
    return -np.mean(y*np.log(y_pred + eps) + (1-y)*np.log(1-y_pred + eps))

def train_logistic_regression(X, y, lr, delta_loss, max_iter=10000):
    n, d = X.shape
    weights = np.zeros((d, 1))
    bias = 0.0

    previous_loss = float('inf')
    for epoch in range(max_iter):
        z = X @ weights + bias
        y_pred = sigmoid(z)

        dw = (X.T @ (y_pred - y)) / n
        db = np.sum(y_pred - y) / n

        weights -= lr * dw
        bias -= lr * db

        current_loss = binary_cross_entropy(X, y, weights, bias)
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, loss={current_loss:.6f}")

        if abs(previous_loss - current_loss) < delta_loss:
            break
        previous_loss = current_loss

    return weights, bias

csv_file = "data/cipher_objective.csv"
df = pd.read_csv(csv_file)


df['class'] = df['class'].map({'default': 0, 'exit': 1})
y = df['class'].values.reshape(-1, 1)

vectorizer = CountVectorizer(analyzer='char', ngram_range=(3, 6), max_features=2000)
X = vectorizer.fit_transform(df['text']).toarray()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Start training...")
weights, bias = train_logistic_regression(X_train, y_train, lr=0.1, delta_loss=1e-6)

np.save("weights.npy", weights)
# Save bias separately
np.save("bias.npy", np.array([bias]))
np.save("vocab.npy", vectorizer.vocabulary_)

print("Bias:", bias)
print("Weights shape:", weights.shape)

new_cipher = """}dQZU(Ddua:1B[I*p(+':@ALW`Nt{Do=oDN.)B6>uJqs4Tcv"Bg_v-W7nKk(iJr-Q/I^(.'Mxa<n~bUV1N,O~j6zPtdzb?Tw6Q.V"""
label, prob = predict(new_cipher)
if label == 1:
    print(f"Predicted: exit, probability={prob:.4f}")
else:
    print(f"Predicted: default, probability={prob:.4f}")
new_cipher2 = """dS\\jYPd?t1k:L-~d1<2M264/\\FnZ83!N:onosQ8qD.Q4Q7ZdX>At"KfBh&q=tUOK*t%:>uFFT|GOUbhteQhZ\\L\'7A<NZhK@._c|V"""
label, prob = predict(new_cipher2)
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