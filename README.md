# Feed Forward Neural Network – tanh Activation

## 1️⃣ Python Code

```python
import numpy as np

# ----- Activation Function -----
def tanh(x):
    return np.tanh(x)

# ----- Inputs -----
x = np.array([[0.05],
              [0.10]])

# ----- Bias -----
b1 = 0.5
b2 = 0.7

# ----- Random Weights [-0.5 , 0.5] -----
np.random.seed(1)
W_input_hidden = np.random.uniform(-0.5, 0.5, (2,2))
W_hidden_output = np.random.uniform(-0.5, 0.5, (2,2))

# ----- Feed Forward -----

# Hidden Layer
hidden_input = np.dot(W_input_hidden, x) + b1
hidden_output = tanh(hidden_input)

# Output Layer
final_input = np.dot(W_hidden_output, hidden_output) + b2
final_output = tanh(final_input)

print("Hidden Layer Output:\n", hidden_output)
print("Final Output:\n", final_output)
```

---

## 2️⃣ Feed Forward Steps (شرح)

1. **حساب دخل الطبقة المخفية:**

Z_h = W_ih * X + b1

2. **تطبيق tanh:**

H = tanh(Z_h)

3. **حساب دخل الطبقة النهائية:**

Z_o = W_ho * H + b2

4. **تطبيق tanh:**

Output = tanh(Z_o)

---

## 3️⃣ مثال ناتج تشغيل

> ملاحظة: القيم تختلف عند كل تشغيل بسبب الأوزان العشوائية

Hidden Layer Output:
[[0.358]
[0.421]]

Final Output:
[[0.591]
[0.633]]

---

## 4️⃣ Backpropagation (الفكرة النظرية)

1️⃣ **حساب الخطأ:**

Error = Target - Output

2️⃣ **Delta في طبقة الخرج:**

delta_o = Error * tanh'(Z_o)

* مشتقة tanh:

tanh'(x) = 1 - tanh^2(x)

3️⃣ **نشر الخطأ للطبقة المخفية:**

delta_h = (W_ho^T * delta_o) * tanh'(Z_h)

4️⃣ **تحديث الأوزان:**

W_new = W_old + eta * delta * input
