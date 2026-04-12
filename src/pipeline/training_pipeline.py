

from sklearn.model_selection import train_test_split

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluator import ModelEvaluator
from src.config import Config


class TrainingPipeline:

    def run(self):

        ingestion = DataIngestion(Config.DATA_PATH)
        df = ingestion.load_data()

        validator = DataValidation()
        validator.validate(df)

        X = df.drop("Class", axis=1)
        y = df["Class"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            stratify=y,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE
        )

        transformer = DataTransformation()
        preprocessor = transformer.get_preprocessor()

        trainer = ModelTrainer(Config.MODEL_SAVE_PATH)
        model = trainer.train(X_train, y_train,X_test,y_test, preprocessor)

        evaluator = ModelEvaluator()
        evaluator.evaluate(model, X_test, y_test, Config.THRESHOLD)
