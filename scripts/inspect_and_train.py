import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.decomposition import PCA


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    data_path = os.path.join(base_dir, "..", "credit.csv")
    model_dir = os.path.join(base_dir, "..", "backend", "saved_models")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "svm_pipeline.pkl")

    # 1) Load dataset
    df = pd.read_csv(data_path)

    target_column = "credit_risk"
    y = df[target_column]
    x = df.drop(columns=[target_column])

    # Data Inspection
    # print("Shape:", df.shape)
    # print("Columns:", list(df.columns))
    # print("Target name:", df.columns[-1])
    # print("Target distribution:\n", y.value_counts())
    # print("Missing values:\n", df.isnull().sum())

    # *** Discuss about categorical data. I believe the data is already pre-processed to 
    # conver the categorical data to map it to the numeric values. (categorical/ordinal encoding)

    # 2) Split (80-20)
    # using fixed random_state (can be any number/seed value) so that model's accuracy should not change every time
    # Stratify makes sure we have same percentage of good/bad in train and test datasets
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Build model pipeline without PCA
    # PCA will be used specifically for visualization

    # StandardScaler: Since data can contain features on different we need to bring them to the same scale
    # This ensures all features contribute equally

    # RBF = Radial Basis Function (creates nonlinear boundaries).
    # Small C: smoother boundary, more bias
    # Large C: tries to classify every point correctly, less bias but more variance
    # C=1.0 is default and balanced.
    # Gamma controls influence of each training point.
    # High gamma: very wiggly boundary
    # Low gamma: smoother boundary
    # "scale" automatically sets it using number of features and variance

    model_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))
    ])

    # 4) Train
    model_pipeline.fit(x_train, y_train)

    # 5) Evaluate
    print("Train Accuracy:", model_pipeline.score(x_train, y_train))
    print("Test Accuracy:", model_pipeline.score(x_test, y_test))


    # PCA: To reduce 20 features into 2 dimensions for easy visualization.
    scaler = model_pipeline.named_steps["scaler"]
    x_train_scaled = scaler.transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    pca_viz = PCA(n_components=2, random_state=42)
    x_train_pca = pca_viz.fit_transform(x_train_scaled)
    x_test_pca = pca_viz.transform(x_test_scaled)

    print("Explained variance ratio:", pca_viz.explained_variance_ratio_)

    # SVM for visualization boundary only (trained in PCA space)
    svm_viz = SVC(kernel="rbf", C=1.0, gamma="scale")
    svm_viz.fit(x_train_pca, y_train)
    print("Viz Train Acc:", svm_viz.score(x_train_pca, y_train))
    print("Viz Test Acc:", svm_viz.score(x_test_pca, y_test))

    # PRECOMPUTE PCA POINTS FOR THE FULL DATASET (STATIC CSV)
    x_all_scaled = scaler.transform(x)
    x_pca_all = pca_viz.transform(x_all_scaled)
    y_all = y.astype(int).to_numpy()

    # 6) Save (single artifact)
    artifact = {
        "model_pipeline": model_pipeline,  # real predictor (no PCA)
        "pca_viz": pca_viz,                # PCA for visualization
        "svm_viz": svm_viz,                # boundary model in PCA space
        "x_pca_all": x_pca_all,            # precomputed PCA points for scatter
        "y_all": y_all,                    # labels aligned with x_pca_all
    }
    joblib.dump(artifact, model_path)
    print(f"Saved artifact to: {model_path}")


if __name__ == "__main__":
    main()