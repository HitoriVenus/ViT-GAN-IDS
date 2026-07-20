import pandas as pd
import os
import numpy as np
# from IGTD.Scripts.IGTD_Functions import (table_to_image,
#                                          min_max_transform,
#                                          table_to_image)

from IGTD.IGTD_Functions_parallel import (table_to_image,
                                         min_max_transform, 
                                         generate_image_data_fast,
                                         generate_matrix_distance_ranking)

def train_pre():
    # =====================================================
    # Load CICIoT
    # =====================================================

    num_row = 16    # Number of pixel rows in image representation
    num_col = 16    # Number of pixel columns in image representation
    num = num_row * num_col # Number of features to be included for analysis, which is also the total number of pixels in image representation
    save_image_size = 3 # Size of pictures (in inches) saved during the execution of IGTD algorithm.
    max_step = 10000    # The maximum number of iterations to run the IGTD algorithm, if it does not converge.
    val_step = 300  # The number of iterations for determining algorithm convergence. If the error reduction rate
                    # is smaller than a pre-set threshold for val_step itertions, the algorithm converges.

    # Import the example data and linearly scale each feature so that its minimum and maximum values are 0 and 1, respectively.
    chunks = []
    for chunk in pd.read_csv(
            # "./STD_IDS/CICIoT/train/train_preprocessed.csv",
            r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\train_grouped.csv",
            chunksize=100000,
            low_memory=False):
        chunks.append(chunk)
    data = pd.concat(chunks, ignore_index=True)
    labels = data['Group_Encoded'].values
    features = data.drop(columns=['Label', 'Group_Encoded'])

    # Perform min-max transformation so that the maximum and minimum values of every feature become 1 and 0, respectively.
    norm_data = min_max_transform(features.values)
    with open("min-max.txt", "w") as fp:
        fp.write(str(norm_data))
    norm_data = pd.DataFrame(norm_data, columns=features.columns, index=features.index)

    # Run the IGTD algorithm using (1) the Euclidean distance for calculating pairwise feature distances and pariwise pixel
    # distances and (2) the absolute function for evaluating the difference between the feature distance ranking matrix and
    # the pixel distance ranking matrix. Save the result in Test_1 folder.
    fea_dist_method = 'Pearson'  # Changed from 'Euclidean'
    image_dist_method = 'Euclidean'
    error = 'abs'
    result_dir = r'c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\train_images'
    os.makedirs(name=result_dir, exist_ok=True)
    table_to_image(norm_data, [num_row, num_col], fea_dist_method, image_dist_method, save_image_size,
                max_step, val_step, result_dir, error, labels)

    # Run the IGTD algorithm using (1) the Pearson correlation coefficient for calculating pairwise feature distances,
    # (2) the Manhattan distance for calculating pariwise pixel distances, and (3) the square function for evaluating
    # the difference between the feature distance ranking matrix and the pixel distance ranking matrix.
    # Save the result in Test_2 folder.
    # fea_dist_method = 'Pearson'
    # image_dist_method = 'Manhattan'
    # error = 'squared'
    # norm_data = norm_data.iloc[:, :800]
    # result_dir = '../Results/Table_To_Image_Conversion/Test_2'
    # os.makedirs(name=result_dir, exist_ok=True)
    # table_to_image(norm_data, [num_row, num_col], fea_dist_method, image_dist_method, save_image_size,
    #                max_step, val_step, result_dir, error)
    del norm_data, data, labels, features, chunks
    gc.collect()

def test_pre():
    
    best_index = np.loadtxt(
        r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\train_images\abs\_index.txt",
        delimiter="\t",
        dtype=int
    )[-1]

    print(len(best_index))

    coordinate, _ = generate_matrix_distance_ranking(
        num_r=32,
        num_c=32,
        method='Euclidean',
        num=len(best_index)
    )

    chunk_size = 100000

    for chunk_id, chunk in enumerate(
        pd.read_csv(
            r"c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\preprocess_pipeline\test_balanced_grouped.csv",
            chunksize=chunk_size,
            low_memory=False
        )
    ):
        labels = chunk['Group_Encoded'].values
        chunk = chunk.drop(columns=['Label', 'Group_Encoded'])

        # chunk = chunk.drop(columns=['Label'])
        
        # same preprocessing as train
        norm_data = min_max_transform(chunk.values)

        image_folder = (
            r'c:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-1\test_images'
        )

        os.makedirs(image_folder, exist_ok=True)

        generate_image_data_fast(
            data=norm_data,
            index=best_index,
            num_row=32,
            num_column=32,
            coord=coordinate,
            image_folder=image_folder,
            file_name=f"{chunk_id}",
            labels=labels
        )

        print(f"Chunk {chunk_id} finished")

if __name__ == "__main__":
    import gc
    gc.collect()
    train_pre()
    test_pre()
    gc.collect()


