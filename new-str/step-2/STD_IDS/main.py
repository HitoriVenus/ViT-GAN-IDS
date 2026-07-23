import torch
from training import training, data_preprocessing
import os
from parser.train_parser import train
import os,gc
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

torch.manual_seed(42)

if __name__ == "__main__":
    torch.cuda.empty_cache()
    gc.collect()
    # Set the model from command line arguments
    config = train(standalone_mode=False)
    if config == 0:
        exit()

    cur_dir = os.path.dirname(__file__)
    
    # Prepare the data loader
    data_loader = data_preprocessing.make_dataloader(config=config)

    # Prepare the training configurations of the model
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(config["model"].parameters(), lr=config.get('lr', 1e-5))
    
    # Start training
    training.train(
        data_loader, config["model"], criterion, optimizer, 
        epochs=config["epoch"], device=config["device"], 
        cur_dir=cur_dir, model_name=config["model_name"], 
        model_config=config["model_config"],
        resume_from=config.get('saved_model_path', None)  # Pass resume path
    )

    # Clear everything
    del data_loader
    del config
    torch.cuda.empty_cache()
    gc.collect()

    print("Memory released")