import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import json

def save_evaluation(y_test, y_pred):
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    df_report = pd.DataFrame(report).transpose()
    df_report.to_csv("evaluation/classification_report.csv")

    with open("evaluation/metrics.json", "w") as f:
        json.dump(report, f, indent=4)

    print("✅ Evaluation metrics saved successfully")
