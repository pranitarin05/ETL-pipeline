import pandas as pd
import numpy as np
import os
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder

class ETLPipeline:

    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.setup_logging()

    def setup_logging(self):
        os.makedirs("logs", exist_ok=True)
        logging.basicConfig(
            filename="logs/etl.log",
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )

    def extract(self):
        logging.info("Starting Data Extraction")

        file = self.file_path.strip()
        extension = os.path.splitext(file)[1].lower()

        if extension == ".csv":
            self.df = pd.read_csv(file)

        elif extension in [".xlsx", ".xls"]:
            self.df = pd.read_excel(file)

        elif extension == ".json":
            self.df = pd.read_json(file)

        elif extension == ".parquet":
            self.df = pd.read_parquet(file)

        elif extension == ".txt":
            self.df = pd.read_csv(file, delimiter=",")

        else:
            raise Exception(f"Unsupported file format: {extension}")

        logging.info(f"Data Extracted Successfully. Shape: {self.df.shape}")
        return self.df

    def clean_column_names(self):
        self.df.columns = (
            self.df.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
            .str.replace("[^a-zA-Z0-9_]", "", regex=True)
        )
        logging.info("Column names cleaned")

    def remove_duplicates(self):
        before = self.df.shape[0]
        self.df.drop_duplicates(inplace=True)
        after = self.df.shape[0]
        logging.info(f"Removed {before - after} duplicate rows")

    def handle_missing_values(self):
        for col in self.df.columns:
            if self.df[col].dtype == "object":
                if not self.df[col].mode().empty:
                    self.df[col].fillna(self.df[col].mode()[0], inplace=True)
                else:
                    self.df[col].fillna("unknown", inplace=True)
            else:
                self.df[col].fillna(self.df[col].median(), inplace=True)

        logging.info("Missing values handled")

    def fix_datatypes(self):
        for col in self.df.columns:
            try:
                self.df[col] = pd.to_datetime(self.df[col])
            except:
                try:
                    self.df[col] = pd.to_numeric(self.df[col])
                except:
                    pass
        logging.info("Data types optimized")

    def remove_outliers(self):
        numeric_cols = self.df.select_dtypes(include=np.number).columns

        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            self.df = self.df[(self.df[col] >= lower) & (self.df[col] <= upper)]

        logging.info("Outliers removed using IQR method")

    def encode_categorical(self):
        categorical_cols = self.df.select_dtypes(include="object").columns

        for col in categorical_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col].astype(str))

        logging.info("Categorical columns encoded")

    def scale_numeric(self):
        numeric_cols = self.df.select_dtypes(include=np.number).columns

        scaler = StandardScaler()
        self.df[numeric_cols] = scaler.fit_transform(self.df[numeric_cols])

        logging.info("Numeric columns scaled")

    def transform(self):
        logging.info("Starting Transformation Phase")

        self.clean_column_names()
        self.remove_duplicates()
        self.handle_missing_values()
        self.fix_datatypes()
        self.remove_outliers()
        self.encode_categorical()
        self.scale_numeric()

        logging.info("Transformation Completed")
        return self.df

    def load(self):
        os.makedirs("output", exist_ok=True)

        output_path = "output/cleaned_data.csv"
        self.df.to_csv(output_path, index=False)

        logging.info("Data saved to cleaned_data.csv")
        print("Data successfully saved inside 'output' folder as cleaned_data.csv")

    def run_pipeline(self):
        self.extract()
        self.transform()
        self.load()


if __name__ == "__main__":
    file_path = input("Enter your dataset file path: ")
    pipeline = ETLPipeline(file_path)
    pipeline.run_pipeline()
