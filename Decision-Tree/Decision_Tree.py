
import pandas as pd
import json
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split as tts
import matplotlib.pyplot as plt

# خواندن داده‌ها از فایل JSON
with open("Data.json", "r") as file:
    data = json.load(file)

# تبدیل داده‌های JSON به DataFrame
data_set = pd.DataFrame(data)

# تعیین ویژگی‌های ورودی (X) و خروجی هدف (y)
X = data_set[["Age", "Income", "Savings", "Credit_Score"]]
y = data_set["Purchased"]

# تقسیم داده‌ها به دو بخش آموزش و آزمایش
# 80 درصد داده‌ها برای آموزش و 20 درصد برای آزمایش
X_train, X_test, y_train, y_test = tts(
    X, y,
    test_size=0.20,
    random_state=42
)

# ایجاد مدل درخت تصمیم با حداکثر عمق 5
model = DecisionTreeClassifier(max_depth=5)

# آموزش مدل با داده‌های آموزشی
model.fit(X_train, y_train)

# پیش‌بینی خرید یا عدم خرید خودرو برای داده‌های آزمایشی
predictions = model.predict(X_test)

# نمایش نتایج پیش‌بینی
print("Predictions:", predictions)

# محاسبه دقت مدل
accuracy = accuracy_score(y_test, predictions)

# نمایش دقت مدل به صورت درصد
print("Accuracy:", accuracy * 100, "%")

# محاسبه ماتریس درهم‌ریختگی
cm = confusion_matrix(y_test, predictions)

# نمایش مقادیر ماتریس درهم‌ریختگی
print("\nConfusion Matrix:")
print(cm)

# رسم ماتریس درهم‌ریختگی
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(cmap=plt.cm.Blues, values_format='d')

# تعیین عنوان و نام محورهای نمودار
plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

# تنظیم فاصله عناصر نمودار و نمایش آن
plt.tight_layout()
plt.show()

# نمایش گزارش ارزیابی مدل
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# رسم نمودار درخت تصمیم
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,  # نام ویژگی‌ها روی شاخه‌های درخت
    class_names=[str(c) for c in model.classes_],  # نام کلاس‌های خروجی
    filled=True,             # رنگی کردن گره‌ها
    rounded=True,            # گرد کردن گوشه گره‌ها
    fontsize=10              # اندازه نوشته‌ها
)

# تعیین عنوان درخت تصمیم
plt.title("Decision Tree - Car Purchase Prediction")

# تنظیم نمودار و نمایش درخت
plt.tight_layout()
plt.show()
