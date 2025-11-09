HIV/ANN Pipeline

Ushbu loyiha Sun’iy Neyron Tarmoqlar (ANN) va boshqa mashina o‘rganish metodlari yordamida HIV/OITS aniqlash va prognoz qilishga qaratilgan. Loyihaning asosiy maqsadi:

Sintetik yoki haqiqiy klinik ma’lumotlardan foydalangan holda HIV ijobiy holatlarni aniqlash.

Model yordamida turli algoritmlarni solishtirish (Logistic Regression, Random Forest, MLP).

Model samaradorligini baholash va eng yaxshi modelni aniqlash.

Foydalanilgan ma’lumotlar

Loyihada dastlab sintetik dataset yaratiladi: 2000 ta namuna, jumladan CD4, CD8, Viral Load, Age, Sex, Symptoms, WBC, HIV_Positive.

Haqiqiy loyiha uchun klinik ma’lumot bilan almashtirish mumkin.

Ma’lumotlar quyidagi ustunlarni o‘z ichiga oladi:

CD4, CD8, ViralLoad, Age, Sex, Symptoms, WBC

Target: HIV_Positive (0 yoki 1)

Loyihaning ishlash prinsipi

Ma’lumotni yaratish yoki yuklash:

Sintetik dataset numpy yordamida yaratiladi.

Barcha ustunlar ma’no jihatdan clipping orqali tozalanadi.

Train/Test split:

Stratifikatsiyalangan bo‘linish: 80% o‘qitish, 20% test.

Imbalance bilan ishlash:

Minority class (HIV_Positive=1) oversampling orqali balanslanadi.

Standartizatsiya:

StandardScaler yordamida barcha xususiyatlar normallashtiriladi.

Model yaratish va o‘qitish:

Logistic Regression

Random Forest

MLP (Keras yoki sklearn)

Model baholash:

Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC

Confusion Matrix va Classification Report

ROC kurvalari chiziladi

Visualizatsiya:

Confusion matrices

Keras MLP uchun train/val loss va accuracy grafigi

Random Forest feature importance

Model va skalerni saqlash:

joblib va keras yordamida chiqishlar saqlanadi.

Natijalar model_results_summary.csv faylga yoziladi.

Ishlash talablari

Python 3.10+

Kutubxonalar:

pip install numpy pandas scikit-learn matplotlib joblib tensorflow

Foydalanish

Faylni loyihaning asosiy papkasiga qo‘ying: hiv_ann_pipeline.py

Python skriptini ishga tushiring:

python hiv_ann_pipeline.py


Natijalar:

Konsolda modellarning baholash metricslari ko‘rsatiladi

ROC va Confusion Matrix grafigi chiziladi

hiv_models_outputs/ papkasida:

scaler.pkl

random_forest.pkl

logistic_regression.pkl

keras_mlp.h5 yoki sklearn_mlp.pkl

model_results_summary.csv


TensorFlow o‘rnatilmagan bo‘lsa, MLP sklearn yordamida ishlaydi.

Haqiqiy klinik ma’lumot bilan ishlashda anonimizatsiya va etik qoidalarga rioya qiling.

Oversampling yordamida imbalance muammosi kamaytiriladi, lekin haqiqiy ma’lumotlarda boshqa usullar ham qo‘llanishi mumkin (SMOTE, ADASYN).




HIV/ANN Pipeline
Project Objective

This project focuses on predicting HIV/AIDS positivity using Artificial Neural Networks (ANN) and other machine learning methods. The main goals are:

Detect HIV positive cases using synthetic or real clinical data.

Compare the performance of different algorithms (Logistic Regression, Random Forest, MLP).

Evaluate model performance and identify the best-performing model.

Data

Initially, a synthetic dataset is created: 2000 samples including CD4, CD8, Viral Load, Age, Sex, Symptoms, WBC, HIV_Positive.

For real-world applications, this can be replaced with clinical data.

Dataset columns include:

CD4, CD8, ViralLoad, Age, Sex, Symptoms, WBC

Target: HIV_Positive (0 or 1)

Workflow

Data creation or loading:

Synthetic dataset generated using numpy.

Clipping applied to remove unrealistic values.

Train/Test split:

Stratified split: 80% train, 20% test.

Handling imbalance:

Minority class (HIV_Positive=1) oversampled for balanced training.

Standardization:

Numerical features scaled using StandardScaler.

Model training:

Logistic Regression

Random Forest

MLP (Keras or sklearn)

Model evaluation:

Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC

Confusion Matrix and Classification Report

ROC curves plotted

Visualization:

Confusion matrices

Training/validation loss and accuracy for Keras MLP

Feature importance from Random Forest

Saving models and scaler:

Saved using joblib and keras.

Evaluation summary saved as model_results_summary.csv in hiv_models_outputs/.

Requirements

Python 3.10+

Libraries:

pip install numpy pandas scikit-learn matplotlib joblib tensorflow

Usage

Place hiv_ann_pipeline.py in the project folder.

Run the script:

python hiv_ann_pipeline.py


Outputs:

Model evaluation metrics printed in console

ROC and Confusion Matrix plots

hiv_models_outputs/ folder contains:

scaler.pkl

random_forest.pkl

logistic_regression.pkl

keras_mlp.h5 or sklearn_mlp.pkl

model_results_summary.csv

Notes

If TensorFlow is not installed, MLP will run using sklearn.

For real clinical datasets, anonymization and ethical guidelines should be applied.

Oversampling helps with class imbalance, but other methods (e.g., SMOTE, ADASYN) can also be used.