
import pandas as pd
import matplotlib.pyplot as plt

# وارد کردن کتابخانه‌های مورد نیاز برای یادگیری ماشین
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# ایجاد مجموعه داده (Dataset)
# اطلاعات شامل مدت ورزش، سن، وزن، ضربان قلب و کالری مصرفی است
data = {
    'Duration': [20, 30, 40, 50, 60, 70, 80, 90, 100, 110],
    'Age': [20, 25, 30, 35, 40, 45, 50, 55, 60, 65],
    'Weight': [60, 65, 70, 75, 80, 85, 90, 95, 100, 105],
    'Heart_Rate': [100, 110, 120, 125, 130, 140, 145, 150, 155, 160],
    'Calories': [100, 150, 210, 260, 320, 380, 430, 500, 560, 620]
}

# تبدیل اطلاعات به یک جدول با استفاده از Pandas
df = pd.DataFrame(data)


# مشخص کردن ویژگی‌های ورودی (X)
# این ویژگی‌ها برای پیش‌بینی کالری استفاده می‌شوند
X = df[['Duration', 'Age', 'Weight', 'Heart_Rate']]

# مشخص کردن خروجی مورد نظر (y)
# هدف مدل پیش‌بینی میزان کالری مصرفی است
y = df['Calories']


# تقسیم داده‌ها به دو بخش آموزش و آزمایش
# 80 درصد برای آموزش و 20 درصد برای آزمایش استفاده می‌شود
# random_state=42 باعث ثابت ماندن نحوه تقسیم داده‌ها می‌شود
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ایجاد مدل رگرسیون خطی
model = LinearRegression()


# آموزش مدل با استفاده از داده‌های آموزشی
model.fit(X_train, y_train)


# پیش‌بینی میزان کالری برای داده‌های آزمایشی
y_pred = model.predict(X_test)


# محاسبه خطای میانگین مربعات
# هرچه مقدار MSE کمتر باشد، خطای پیش‌بینی کمتر است
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))


# محاسبه ضریب تعیین R2
# هرچه مقدار R2 به 1 نزدیک‌تر باشد، مدل بهتر داده‌ها را توضیح می‌دهد
print("R2 Score:", r2_score(y_test, y_pred))


# تعریف اطلاعات جدید برای پیش‌بینی کالری
# مدت ورزش 45 دقیقه، سن 25، وزن 75 و ضربان قلب 130
new_data = pd.DataFrame({
    'Duration': [45],
    'Age': [25],
    'Weight': [75],
    'Heart_Rate': [130]
})


# پیش‌بینی میزان کالری مصرفی برای اطلاعات جدید
prediction = model.predict(new_data)


# نمایش نتیجه پیش‌بینی
print("Predicted Calories Burned:", prediction[0])


# رسم نمودار مقایسه کالری واقعی و کالری پیش‌بینی‌شده
plt.scatter(y_test, y_pred, color='blue')

# مشخص کردن عنوان محور افقی
plt.xlabel('Actual Calories')

# مشخص کردن عنوان محور عمودی
plt.ylabel('Predicted Calories')

# تعیین عنوان نمودار
plt.title('Linear Regression - Calories Prediction')

# نمایش نمودار
plt.show()
