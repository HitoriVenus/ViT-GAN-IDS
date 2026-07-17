import os
from pathlib import Path
from multiprocessing.pool import ThreadPool
from concurrent.futures import ThreadPoolExecutor, as_completed

class MultiReader:
    def __init__(self, dataset_directory:str) -> None:
        """Iinilitizes the MultiReader class with the dataset directory.

        Args:
            dataset_directory (str): The parent directory where the all datasets are stored.
        """
        self.dataset_directory = dataset_directory
        self.READ_EXTENTIONS = ["txt", "pcap", "parquet", "csv"]

    def relative_directories(self,
                             all_datasets:list = None,
                             parent_path:str = None) -> list:
        """Finds all the datasets in the directory and its subdirectories and stores them in a list.

        Args:
            all_datasets (list): A list to store all the datasets found in the directory.
            parent_path (str): default None. If None, main directory will use.
        Returns:
            list: A list of all the datasets found in the directory.
        """
        if all_datasets is None:
            all_datasets = []

        scan_path = Path(parent_path) if parent_path else Path(self.dataset_directory)

        for item in scan_path.iterdir():
            if item.is_dir():
                self.relative_directories(all_datasets=all_datasets, parent_path=str(item))
            elif item.suffix.lower() in ['.csv' , ".pcap", ".parquet", ".txt"]:
                all_datasets.append(str(item))

        return all_datasets

    def process_file(self, file_path:str):
        file_extension = os.path.splitext(file_path)[1]
        match file_extension:
            case ".txt":
                return self.txt_reader()
            case ".pcap":
                return self.pcap_reader()
            case ".parquet":
                return self.parquet_reader()
            case ".csv":
                return self.csv_reader()
            case _:
                return []

    def dataset_collector(self):
        all_datasets = []
        all_datasets = self.relative_directories(all_datasets)

        final_dataset = []
        with ThreadPoolExecutor(max_workers=len(self.READ_EXTENTIONS)) as executor:
            future_to_file = {executor.submit(self.process_file, file_path): file_path 
                            for file_path in all_datasets}
            
            for future in as_completed(future_to_file):
                result = future.result()
                if result:
                    final_dataset.extend(result)  # Use extend, not append
        
        return final_dataset

    def txt_reader(self):
        return [1]

    def pcap_reader(self):
        return [2]

    def parquet_reader(self):
        return [3]

    def csv_reader(self):
        pass
    

    def codes_maybe_need():
        pass
                # separate_datasets = {
        #     "txt": [],
        #     "pcap": [],
        #     "parquet": [],
        #     "csv": []
        # }

        # for dataset in all_datasets:
        #     _, file_extension = os.path.splitext(dataset)
        #     match file_extension:
        #         case ".txt":
        #             separate_datasets["txt"].append(dataset)
        #         case ".pcap":
        #             separate_datasets["pcap"].append(dataset)
        #         case ".parquet":
        #             separate_datasets["parquet"].append(dataset)
        #         case ".csv":
        #             separate_datasets["csv"].append(dataset)

        # tpool = ThreadPool(len(separate_datasets.keys()))
        # results = []

        # results.append(tpool.apply_async(self.txt_reader, separate_datasets["txt"]))
        # results.append(tpool.apply_async(self.pcap_reader, separate_datasets["pcap"]))
        # results.append(tpool.apply_async(self.parquet_reader, separate_datasets["parquet"]))
        # results.append(tpool.apply_async(self.csv_reader, separate_datasets["csv"]))

        # # Wait for all tasks to complete and get results
        # read_dataset = [r.get() for r in results]
        # tpool.close()
        # tpool.join()
        # final_dataset = [read_dataset]
        pass