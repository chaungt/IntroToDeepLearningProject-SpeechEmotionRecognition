from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def calculate_metrics(y_true, y_pred, labels):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "uar": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(labels)))
        ).tolist()
    }