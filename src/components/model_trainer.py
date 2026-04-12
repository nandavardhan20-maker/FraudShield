

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import joblib
import mlflow
import mlflow.sklearn
from sklearn.metrics import(
    classification_report,
    recall_score,
    confusion_matrix,
    precision_score,
    average_precision_score
)


from src.logger import logger
from src.config import Config


class ModelTrainer:

    def __init__(self, model_save_path):
        self.model_save_path = model_save_path


    def train(self, X_train, y_train,X_test,y_test, preprocessor):

        logger.info(f"Starting model training with {len(X_train)} samples")

        ratio = len(y_train[y_train==0]) / len(y_train[y_train==1])
        logger.info(f"Class balance ratio: {ratio:.2f}")

        #MLFlow Experiment Created
        logger.info(f"MlFlow initilized")
        mlflow.set_experiment("Fraud_Detection_XGBoost")
        with mlflow.start_run():
            model = XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                scale_pos_weight=ratio,
                subsample=1.0,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42
            )

            pipeline = Pipeline([
                ("preprocessing", preprocessor),
                ("model", model)
            ])

            logger.info("Training XGBoost model...")
            pipeline.fit(X_train, y_train)

            #Evaluatoin 
            logger.info("Evalutaion started in mlflow model_trainer")
            y_proba=pipeline.predict_proba(X_test)[:,1]
            y_pred = (y_proba >= Config.THRESHOLD).astype(int)

            pr_auc = average_precision_score(y_test, y_proba)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)

            #We will log the params in mlflow
            logger.info(f"Initialized logging model and metrics to MLFlow")
            mlflow.log_param("n_estimators", 200)
            mlflow.log_param("max_depth", 5)
            mlflow.log_param("learning_rate",0.1)
            mlflow.log_param("scale_pos_weight", ratio)
            mlflow.log_param("threshold",Config.THRESHOLD)
            logger.info(f"Logged Params sucessfully in MLflow")

            #we will log metrics in mlflow
            logger.info(f"Initilized logging the metrics in MLFlow")
            mlflow.log_metric("PR_AUC", pr_auc)
            mlflow.log_metric("Precision", precision)
            mlflow.log_metric("Recall", recall)

            #Logging the model into mlflow
            logger.info(f"Logging Model to MLFLOW")
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                registered_model_name="FraudDEtectionModel"

            )

            logger.info("Model REgestered Succesfully in MLFlow")
        
        joblib.dump(pipeline, self.model_save_path)
        logger.info(f"Model trained and saved to {self.model_save_path}")

        return pipeline
