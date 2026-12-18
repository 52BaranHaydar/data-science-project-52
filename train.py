
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "data" / "telco.csv"
RANDOM_STATE = 42


def load_and_preprocess(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Ham veriyi okur, veri kalitesi sorunlarını temizler ve özellikleri hazırlar."""
    df = pd.read_csv(csv_path)

    # Benzersiz müşteri kimliği tahmin gücü taşımadığı için çıkarılır
    df = df.drop(columns=["customerID"])

    # İkili kategorik değişkenlerin 0/1 dönüşümü
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    # Ana hizmet (PhoneService / InternetService) bilgisi korunduğu için
    # alt servislerdeki 'No phone/internet service' değerleri 0 (ek hizmet yok) olarak kodlanır
    df["MultipleLines"] = df["MultipleLines"].map(
        {"Yes": 1, "No": 0, "No phone service": 0}
    )

    internet_addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for col in internet_addon_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0, "No internet service": 0})

    # Çok kategorili değişkenlerin one-hot dönüşümü
    df = pd.get_dummies(
        df,
        columns=["Contract", "InternetService", "PaymentMethod"],
        drop_first=False,
        dtype=int,
    )

    # TotalCharges metin olarak okunur; 11 boşluk değeri tenure=0 (yeni müşteri) kayıtlarıdır
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Hedef değişken (Churn)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn"])
    return X, y


def build_pipeline() -> Pipeline:
    """Seçilen final model pipeline'ını (StandardScaler + RandomForest) döndürür."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def main() -> None:
    X, y = load_and_preprocess(DATA_PATH)

    # Sınıf dengesizliğini (%73.5 No / %26.5 Yes) korumak için stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipe_rf = build_pipeline()

    # 5-katlı StratifiedKFold çapraz doğrulama (sadece eğitim setinde)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    cv_res = cross_validate(pipe_rf, X_train, y_train, cv=cv, scoring=scoring)

    print("=== TelcoTR Churn Modeli — Random Forest (max_depth=8, class_weight='balanced') ===")
    print(f"Veri boyutu: {len(X)} satır, {X.shape[1]} özellik (Eğitim: {len(X_train)}, Test: {len(X_test)})")
    print(f"Churn oranı (genel): %{y.mean() * 100:.2f} | Naif 'hep kalır' accuracy: %{(1 - y.mean()) * 100:.2f}\n")

    print("--- 5-Katlı Çapraz Doğrulama (Eğitim Seti Ortalaması) ---")
    print(f"CV Accuracy : {cv_res['test_accuracy'].mean():.4f}")
    print(f"CV Precision: {cv_res['test_precision'].mean():.4f}")
    print(f"CV Recall   : {cv_res['test_recall'].mean():.4f}")
    print(f"CV F1       : {cv_res['test_f1'].mean():.4f}")
    print(f"CV ROC-AUC  : {cv_res['test_roc_auc'].mean():.4f}")
    print(f"CV PR-AUC   : {cv_res['test_average_precision'].mean():.4f}\n")

    # Final eğitim ve test seti değerlendirmesi
    pipe_rf.fit(X_train, y_train)
    y_pred = pipe_rf.predict(X_test)
    y_proba = pipe_rf.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("--- Test Seti Sonuçları (Eşik = 0.50) ---")
    print(f"Accuracy    : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision   : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall      : {recall_score(y_test, y_pred):.4f}")
    print(f"F1          : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC     : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"PR-AUC      : {average_precision_score(y_test, y_proba):.4f}\n")

    print("Confusion Matrix:")
    print(cm)
    print(f"TN (Doğru Kalan): {tn} | FP (Yanlış Alarm): {fp} | FN (Kaçırılan Churn): {fn} | TP (Yakalanan Churn): {tp}\n")

    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Kaldı (0)", "Ayrıldı (1)"]))

    # En önemli 10 özellik
    importances = pd.Series(
        pipe_rf.named_steps["rf"].feature_importances_, index=X.columns
    ).sort_values(ascending=False)
    print("--- En Etkili 10 Özellik ---")
    for feat, val in importances.head(10).items():
        print(f"  {feat:<40s}: {val:.4f}")


if __name__ == "__main__":
    main()
