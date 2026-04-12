from src.logger import logger

class DataValidation:
     
    REQUIRED_COLUMNS=(
        ["Time", "Amount", "Class"] +
        [f"V{i}" for i in range(1, 29)]
    )

    def validate(self,df):
        logger.info("Validating dataset schema and quality")
        missing_cols= set(self.REQUIRED_COLUMNS)-set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing Columns: {missing_cols}")
        if df.isnull().sum().sum() !=0:
            raise ValueError("DataSets contains null values")
        logger.info("Dataset validation passed")

        return True