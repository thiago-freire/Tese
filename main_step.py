import os
import json
# os.environ['CUDA_LAUNCH_BLOCKING']="1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = "1"

from train_step import Trainer
from utils import loadDallysonData, loadData
from test import Tester
import numpy as np
from sklearn.model_selection import train_test_split, KFold
import optuna
# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def model(k = 3, batch_size = 35, epochs = 20,  
          n_folds = 5, albu_scale=3, 
          alfa_loss=0.5, alfa_class=[0.5, 0.5],
          run_name="exp01"):

    lr = 1e-4 #+ (batch_size - 10)*((1e-4 - 1e-2)/(25))    

    base = ""
    base_results = ""
    if os.name == 'posix':
        base = "/backup/thiago.freire/Dataset/processed/"
        base_results = "/backup/thiago.freire/results/tese/"
    else:
        base = "D:\\Datasets\\processed\\"
        base_results = "D:\\Documentos\\results\\tese\\"
        
    refuge = f"{base}REFUGE"
    origa = f"{base}ORIGA"
    drishti = f"{base}Drishti-GS"
    
    os.makedirs(f"{base_results}fold/", exist_ok=True)

    origa_paths, refuge_paths, drishti_paths = loadData(Refuge_path=refuge, Origa_path=origa, Drishti_path=drishti)

    if n_folds != 1:

        # kFold=KFold(n_splits=n_folds,random_state=42,shuffle=True)

        # dallyson_folds = []
        # for train_index, test_index in kFold.split(paths):
        #     dallyson_folds.append([train_index, test_index])

        # origa_folds = []
        # for train_index, test_index in kFold.split(origa_paths):
        #     origa_folds.append([train_index, test_index])

        # refuge_folds = []
        # for train_index, test_index in kFold.split(refuge_paths):
        #     refuge_folds.append([train_index, test_index])

        for i in range(5):
            if not os.path.isdir(f"{base_results}fold/fold_{i}"):
                os.mkdir(f"{base_results}fold/fold_{i}")

            # train = openHoldout(f"data_set/train_{i}.txt")
            # validation = openHoldout(f"data_set/val_{i}.txt")
            # test = openHoldout(f"data_set/test_{i}.txt")
                
            # origa_train, origa_test = origa_paths[origa_folds[i][0]], origa_paths[origa_folds[i][1]]
            # refuge_train, refuge_test = refuge_paths[refuge_folds[i][0]], refuge_paths[refuge_folds[i][1]]
            # train, test = paths[dallyson_folds[i][0]], paths[dallyson_folds[i][1]]

            # train = np.concatenate([origa_train, refuge_train], axis=0)
            # test = np.concatenate([origa_test, refuge_test], axis=0)

            # validation_size = len(test)/len(train)
            # train, validation = train_test_split(train, test_size=validation_size)
            print(f"Treino: {len(train)}\tValidação: {len(validation)}\tTeste: {len(test)}" )

            trainer = Trainer(train, validation, fold=i, scale=albu_scale, base_results=base_results, k=k)
            trainer.setHyperParam(lr=lr, batch_size=batch_size, epochs=epochs, 
                                  alfa_loss=alfa_loss, alfa_class=alfa_class)
            trainer.run()

            tester = Tester(test, fold=i, base_results=base_results, k=k)
            tester.run()

        # for i in range(kFold.get_n_splits()):
                
        #     origa_train, origa_test = origa_paths[origa_folds[i][0]], origa_paths[origa_folds[i][1]]
        #     refuge_train, refuge_test = refuge_paths[refuge_folds[i][0]], refuge_paths[refuge_folds[i][1]]
        #     # train, test = paths[dallyson_folds[i][0]], paths[dallyson_folds[i][1]]

        #     train = np.concatenate([origa_train, refuge_train], axis=0)
        #     test = np.concatenate([origa_test, refuge_test], axis=0)

        #     validation_size = len(test)/len(train)
        #     train, validation = train_test_split(train, test_size=validation_size)
        #     print(f"Treino: {len(train)}\tValidação: {len(validation)}\tTeste: {len(test)}" )

        #     old = "/backup/thiago.freire/Dataset/"
        #     new = f"{base_results}disc_dataset/"

        #     new_train = [[line[0].replace(old, new),line[1].replace(old, new)] for line in train]
        #     new_valid = [[line[0].replace(old, new),line[1].replace(old, new)] for line in validation]
        #     new_test = [[line[0].replace(old, new),line[1].replace(old, new)] for line in test]

        #     trainer = Trainer(new_train, new_valid, fold=i, scale=albu_scale, base_results=base_results, k=k, tipo='cup')
        #     trainer.setHyperParam(lr=lr, batch_size=batch_size, epochs=epochs, 
        #                           alfa_loss=alfa_loss)
        #     trainer.run()

        #     tester = Tester(new_test, fold=i, base_results=base_results, k=k, tipo='cup')
        #     tester.run()
        
    else: 

        run_dir = f"{base_results}runs/{run_name}/"
        config_path = f"{run_dir}config.json"
        os.makedirs(run_dir, exist_ok=True)

        if os.path.exists(config_path):
            # Retomada: mesmas amostras e mesmos hiperparâmetros da 1ª execução
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
            print(f"Retomando '{run_name}'. Valendo os hiperparâmetros salvos: {config['params']}")
        else:
            # train = np.concatenate([origa_paths, refuge_paths, drishti_paths], axis=0)
            train = origa_paths #np.concatenate([origa_paths, refuge_paths], axis=0)
            train, validation = train_test_split(train, test_size=0.15, random_state=42)
            train, test = train_test_split(train, test_size=len(validation), random_state=42)

            config = {
                "params": {"k": k, "batch_size": batch_size, "epochs": epochs, "lr": lr,
                           "albu_scale": albu_scale, "alfa_loss": alfa_loss, "alfa_class": alfa_class},
                "split": {"train": np.asarray(train).tolist(),
                          "validation": np.asarray(validation).tolist(),
                          "test": np.asarray(test).tolist()},
            }
            with open(config_path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            os.replace(config_path + ".tmp", config_path)

        p = config["params"]
        train, validation, test = (np.array(config["split"][n]) for n in ("train", "validation", "test"))

        print(f"Treino: {len(train)}\tValidação: {len(validation)}\tTeste: {len(test)}" )

        trainer = Trainer(train, validation, 7, scale=p["albu_scale"], base_results=base_results,
                          k=p["k"], run_dir=run_dir)
        trainer.setHyperParam(lr=p["lr"], batch_size=p["batch_size"], epochs=p["epochs"],
                              alfa_loss=p["alfa_loss"], alfa_class=p["alfa_class"])
        trainer.runSeg()
        trainer.run()

        tester = Tester(test, 7, base_results, p["k"])
        tester.run()

def objective(trial: optuna.Trial):

    k = trial.suggest_int("backbones", 2, 3)
    batch_size = trial.suggest_int(name="batch_size", low=10, high=30, step=5)
    epochs = 20  
    n_folds = 1
    albu_scale = trial.suggest_int("albumentations", 1, 4)
    alfa_loss = trial.suggest_float("alfa_loss", 0.4, 0.7)
    alfa_class = trial.suggest_float("alfa_class", 0.4, 0.7)

    iou_disc, iou_cup, dice_disc, dice_cup = model(k, batch_size, epochs, n_folds, 
                                                   albu_scale, alfa_loss, alfa_class,
                                                   run_name=f"trial_{trial.number}")
    
    return dice_cup, dice_disc

def runOptuna():


    study = optuna.create_study(
        storage="postgresql://postgres:postgres@192.168.200.169/optuna_thiago",  # Specify the storage URL here.
        study_name="Optimização do Modelo",
        load_if_exists=True,  # permite retomar o estudo
        directions=["maximize", "maximize"])

    study.optimize(objective, n_trials=12)

# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    model(k = 2, batch_size = 6, epochs = 200,
          n_folds = 1, albu_scale = 1, 
          alfa_loss = 0.61, alfa_class = [2.4, 1.6],
          run_name = "exp01")
            
    # iou_disc, iou_cup, dice_disc, dice_cup = model(n_folds=1)
    