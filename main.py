from preprocess.multi_reader import MultiReader

if __name__ == "__main__":
    # mr = MultiReader(dataset_directory="c:\\Users\\Yekta\\Desktop\\payannameh\\datasets")
    mr = MultiReader(dataset_directory="c:\\Users\\Yekta\\Desktop\\payannameh\\datasets\\CICIOT")
    loaded_dataset = mr.dataset_collector()