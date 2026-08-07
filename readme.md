```bash
python main.py -m SimpleViT --data-path c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\new-str\\step-1\\preprocess_pipeline\\one_path -nc 7 -is 16 -ps 1 -ch 1 -dim 64 -md 128 -dp 2 --heads 4 --cuda-id 0 --batch-size 1024 -e 5

python main.py -m SimpleViT --data-path c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\new-str\\step-1\\preprocess_pipeline\\one_path -nc 7 -is 16 -ps 1 -ch 1 -dim 32 -md 64 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5 --continue-train True


python main.py -m SimpleViT --data-path c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\new-str\\step-1\\preprocess_pipeline\\poisond_one_path -nc 7 -is 16 -ps 1 -ch 1 -dim 64 -md 128 -dp 2 --heads 4 --cuda-id 0 --batch-size 1024 -e 1

python main.py -m SimpleViT --data-path c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\new-str\\step-1\\preprocess_pipeline\\poisond_one_path\\lablel -nc 7 -is 16 -ps 1 -ch 1 -dim 64 -md 128 -dp 2 --heads 4 --cuda-id 0 --batch-size 1024 -e 1


python main.py -m SimpleViT --data-path c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\new-str\\step-1\\preprocess_pipeline\\poisond_one_path\\lablel -nc 7 -is 16 -ps 1 -ch 1 -dim 128 -md 256 -dp 4 --heads 8 --cuda-id 0 --batch-size 256 -e 1

python main.py -m SimpleViT --data-path c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\filtered_dataset -nc 7 -is 16 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5




python evaluate_model.py \
--model-path c:\\Users\\Einestein\\Desktop\\VIT-GAN\\github\\ViT-GAN-IDS\\new-str\\step-2\\STD_IDS\\checkpoints\\SimpleViT\\gan\\SimpleViT_BE3_BL0.9109_BA72.69.pt \
--data-path ../step-1/preprocess_pipeline/val_images \
--output-dir ../step-5/validation_results




python testing.py -m SimpleViT --data-path path_to_dataset -nc 2 -is 7 -ps 7 -ch \
1 -dim8 -md 8 -dp 1 --heads 1 --cuda-id cuda_device_id --batch-size 64 \
--test-mode 0 --test-model-path path_to_saved_model



python evaluate_model.py --model-path ../step-2/STD_IDS/checkpoints/SimpleViT/poisond/SimpleViT_BE1_BL0.9113_BA72.69.pt --data-path ../step-1/preprocess_pipeline/val_images --output-dir ./validation_results

```














```bash
python main.py -m SimpleViT --data-path "C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\one_path" -nc 3 -is 9 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5


python main.py -m SimpleViT --data-path "C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\one_path" -nc 3 -is 9 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5


python main.py -m SimpleViT --data-path "C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\one_path" -nc 7 -is 16 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5





python main.py -m SimpleViT --data-path "C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\poisond\one_path" -nc 3 -is 16 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5



python main.py -m SimpleViT --data-path "C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\filtered_3class" -nc 3 -is 16 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5



python main.py -m SimpleViT --data-path "C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\healthy\one_path" \
-nc 3 -is 9 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 50 --continue-train True \
--saved-model-path "C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\acc_base\checkpoint_epoch_4.pt"



python main.py -m SimpleViT --data-path "C:\Users\Einestein\Desktop\VIT-GAN\used_datasets\accuracy\healthy\one_path" -nc 3 -is 9 -ps 1 -ch 1 -dim 64 -md 128 -dp 1 --heads 2 --cuda-id 0 --batch-size 1024 -e 5 --continue-train True --saved-model-path "C:\Users\Einestein\Desktop\VIT-GAN\github\ViT-GAN-IDS\new-str\step-2\STD_IDS\checkpoints\SimpleViT\acc_base\model_only.pt"
```