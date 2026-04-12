import pandas as pd 
from src.logger import logger

class DataIngestion:
    
    def __init__(self,file_path):
        self.file_path = file_path
    
    def load_data(self):
        logger.info(f"Loading data from {self.file_path}")
        df=pd.read_csv(self.file_path)
        logger.info(f"Loaded {df.shape[0]:,} rows and {df.shape[1]} columns")
        return df