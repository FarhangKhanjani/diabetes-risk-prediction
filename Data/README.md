# Data

`diabetes.csv` is the Pima Indians Diabetes Dataset, originally collected by
the National Institute of Diabetes and Digestive and Kidney Diseases. It is
included in this folder. It is also available on Kaggle:

https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

768 rows, 9 columns. Each row is one patient: a woman of Pima Indian heritage,
aged 21 or older. The columns are Pregnancies, Glucose, BloodPressure,
SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age and Outcome.
Outcome is the label: 1 means diabetic, 0 means not.

Some columns contain zeros that are medically impossible and mean "not
measured": Glucose (5), BloodPressure (35), SkinThickness (227), Insulin (374)
and BMI (11). The analysis treats them as missing values.
