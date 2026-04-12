
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from src.logger import logger

class ModelEvaluator:

    def evaluate(self, model, X_test, y_test, threshold):
        logger.info(f"Evaluating model on {len(X_test)} test samples")
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        logger.info(f"Predictions made with threshold: {threshold}")
        auc_score = average_precision_score(y_test, y_proba)
        logger.info(f"PR-AUC score: {auc_score:.4f}")
        print(confusion_matrix(y_test, y_pred))
        print(classification_report(y_test, y_pred))
        print(f"PR-AUC: {auc_score:.4f}")
