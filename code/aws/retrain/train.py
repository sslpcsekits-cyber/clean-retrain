"""SageMaker scikit-learn (1.2-1) training script. Reads features.csv from the 'train'
channel (must contain 'label'), writes model.joblib to the model directory."""
import glob
import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from my_features import to_model_matrix

if __name__ == "__main__":
    files = glob.glob(os.path.join(os.environ["SM_CHANNEL_TRAIN"], "*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    model = LogisticRegression(max_iter=2000).fit(to_model_matrix(df), df["label"])
    joblib.dump(model, os.path.join(os.environ["SM_MODEL_DIR"], "model.joblib"))
    print("trained on", len(df), "rows")
