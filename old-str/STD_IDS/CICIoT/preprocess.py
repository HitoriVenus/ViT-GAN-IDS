import os
import pandas as pd
import numpy as np

TRAIN_DATAPATH = "c:\\Users\\Yekta\\Desktop\\payannameh\\datasets\\CICIoT\\CSV-03-11"
TEST_DATAPATH = "c:\\Users\\Yekta\\Desktop\\payannameh\\datasets\\CICIoT\\CSV-01-12"
TRAIN_OUTPUT_PATH = "./train"
TEST_OUTPUT_PATH = "./test"

if not os.path.exists(TRAIN_OUTPUT_PATH):
    os.makedirs(TRAIN_OUTPUT_PATH)
if not os.path.exists(TEST_OUTPUT_PATH):
    os.makedirs(TEST_OUTPUT_PATH)

def make_file_list(reader_list, path):
    cur_path = os.walk(path)
    for root, directories, files in cur_path:
        for file in files:
            reader_list.append(os.path.join(root, file))

train_list = ["c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\data\\train.csv"]
test_list = ["c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\data\\test.csv"]


# Meaning of each feature
# https://github.com/CanadianInstituteForCybersecurity/
# CICFlowMeter/blob/master/ReadMe.txt

# this list includes all spellings across CIC NIDS datasets
drop_cols = [
    "Flow ID",    
    " Fwd Header Length.1",
    " Source IP",
    " Source Port",
    " Destination IP",
    " Destination Port",
    " Timestamp",
    # CIC-DDoS other undocumented columns
    "Unnamed: 0", " Inbound", "SimillarHTTP" 
]

def process_data(label_map, reader: pd.DataFrame, output_fn: str):

    # drop the columns not intended for use
    reader.drop(columns=drop_cols, inplace=True, errors="ignore")

    # remove NaN
    reader.replace([np.inf, -np.inf], np.nan, inplace=True)
    reader.dropna(inplace=True)

    # drop duplicates
    reader.drop_duplicates(inplace=True)

    # rename the label for binary classification task
    # reader["Label"] = reader["Label"].replace({'BENIGN': 0})
    # reader["Label"] = reader["Label"].apply(lambda x: int(1) if x != int(0) else x)
    # print(reader["Label"])
    reader["Label"] = reader["Label"].map(label_map)

    # print("uniques" + str(reader["Label"].unique()))
    # print(str(reader["Label"].value_counts()))
    # with open("mapping.json", "a") as fp:
    #     fp.write(str(mapping))

    # dump preprocessed data
    reader.to_csv(
        output_fn, header=(not os.path.exists(output_fn)), 
        index=False, mode='a'
    )

CHUNKSIZE = 50000

def read_file(encoder, filelist: list[str], output_path: str) -> None:
    for file in filelist:

        # Skip the .~lock.UDPLag.csv# file in test set
        if file.split(sep='.')[1] == "csv":
            print(f"File reading now: {file}")
            filename = file.split(sep='.')[0].split(sep="\\")[-1]
            print(filename)
            output_fn = output_path + '/' + filename + "_preprocessed.csv"
            print(output_fn)

            with pd.read_csv(file, chunksize=CHUNKSIZE, low_memory=False) as reader:
                for chunk in reader:
                    # chunk["Protocol Type"].astype("int32")
                    process_data(encoder, chunk, output_fn)

file_list = train_list + test_list

label_set = set()
for file in file_list:
    for chunk in pd.read_csv(file,
                             usecols=["Label"],
                             chunksize=100000):

        label_set.update(chunk["Label"].dropna().unique())

labels = sorted(label_set)

label_map = {
    label: i
    for i, label in enumerate(labels)
}

read_file(label_map, train_list, TRAIN_OUTPUT_PATH)