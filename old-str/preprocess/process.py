import os
import pandas as pd
import numpy as np
from config.configuration import Config
from sklearn.preprocessing import LabelEncoder
class PreProcessing:
    
    def __init__(self,
                 train_data_path: str,
                 test_data_path: str,
                 train_output_path: str,
                 test_output_path: str,
                 drop_cols: list = []) -> tuple[list,list]:
        """Preprocessing class for loading, transforming, and exporting training and test datasets.

        Args:
            train_data_path (str): Path to the training dataset or directory containing the training data.
            test_data_path (str): Path to the test dataset or directory containing the test data.
            train_output_path (str): Destination path where the processed training dataset will be saved.
            test_output_path (str): Destination path where the processed test dataset will be saved.
            drop_cols (list[str]): List of column names to remove from both the training and test datasets during preprocessing.

        Returns:
            tuple[list, list]: A tuple containing:
                - The processed training dataset or its corresponding feature list.
                - The processed test dataset or its corresponding feature list.
        """
        
        self.train_data_path = train_data_path
        self.test_data_path = test_data_path
        self.train_output_path = train_output_path
        self.test_output_path = test_output_path

        self.chunksize = Config.config.defaults.chunk_size
    
        if not os.path.exists(train_output_path):
            os.makedirs(train_output_path)
        if not os.path.exists(test_output_path):
            os.makedirs(test_output_path)

        self.train_list = self.make_file_list([], train_data_path)
        self.test_list = self.make_file_list([], test_data_path)

        self.drop_cols = drop_cols if drop_cols else Config.config.defaults.drop_cols

        return self.train_list , self.test_list
        
    def make_file_list(self, reader_list: list, path: str):
        cur_path = os.walk(path)
        for root, directories, files in cur_path:
            for file in files:
                reader_list.append(os.path.join(root, file))

    def process_data(self, reader: pd.DataFrame, output_fn: str):

        # drop the columns not intended for use
        reader.drop(columns=self.drop_cols, inplace=True)

        # remove NaN
        reader.replace([np.inf, -np.inf], np.nan, inplace=True)
        reader.dropna(inplace=True)

        # drop duplicates
        reader.drop_duplicates(inplace=True)
        # rename the label for binary classification task
        # reader[" Label"] = reader[" Label"].replace({'BENIGN': 0})
        # reader[" Label"] = reader[" Label"].apply(lambda x: int(1) if x != int(0) else x)

        encoder = LabelEncoder()
        reader["Label"] = encoder.fit_transform(reader["Label"])

        # dump preprocessed data
        reader.to_csv(
            output_fn, header=(not os.path.exists(output_fn)), 
            index=False, mode='a'
        )

    def read_file(self, filelist: list, output_path: str) -> None:
        for file in filelist:

            # Skip the .~lock.UDPLag.csv# file in test set
            if file.split(sep='.')[1] == "csv":
                print(f"File reading now: {file}")
                filename = file.split(sep="\\")[1]
                output_fn = output_path + '/' + filename.split(sep='.')[0] + "_preprocessed.csv"
                
                with pd.read_csv(file, chunksize=self.chunksize, low_memory=False) as reader:
                    for chunk in reader:
                        chunk[" Protocol"].astype("int32")
                        self.process_data(chunk, output_fn)

    # read_file(train_list, TRAIN_OUTPUT_PATH)
    # read_file(test_list, TEST_OUTPUT_PATH)