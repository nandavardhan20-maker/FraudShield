

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from src.logger import logger

class DataTransformation:

    def get_preprocessor(self):
        logger.info("Setting up data preprocessing pipeline")
        amount_features = ["Amount"]

        preprocessor = ColumnTransformer(
            transformers=[
                ("amount_scaler", StandardScaler(), amount_features)
            ],
            remainder="passthrough"
        )
        logger.info("Preprocessing pipeline ready")
        return preprocessor
