import argparse
import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoImageProcessor

from models.ContextModel import ContextModel
from utils import (
    DownstreamDataset,
    set_random_seed, count_all_parameters, count_trainable_parameters, get_metrics, get_vision_model,
)

def create_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mark", type=str, default="", help="the mask for masking")

    parser.add_argument("--dataset", type=str, default="Shanghai", choices=["Shanghai", "Guangzhou", "Newyork"], help="which dataset")
    parser.add_argument("--test_dataset", type=str, default="Shanghai", choices=["Shanghai", "Guangzhou", "Newyork"], help="which dataset")
    parser.add_argument("--data_type",
                        type=str, default="pop", choices=["pop", "carbon", "nightlight"],
                        help="test file path, if None then only train and val")
    parser.add_argument("--test_only", action="store_true", help="only test if true")
    parser.add_argument("--save", action="store_true", help="only save the weight if true")
    # training
    parser.add_argument("--train_data_ratio", type=float, default=1.0, help="the rate of training data")
    parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
    parser.add_argument("--wd", type=float, default=0.0001, help="weight decay")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--epoch_num", type=int, default=100, help="epoch number")
    parser.add_argument("--patience", type=int, default=10, help="patience for early stopping")
    parser.add_argument("--add_contrastive_loss", action="store_true", help="whether add the contrastive loss")
    # retrieval
    parser.add_argument("--n_neighbours", type=int, default=50, help="neighbour number")
    parser.add_argument("--isPooled", type=bool, default=False, help="whether to use pooled embedding")
    parser.add_argument("--f_mem_path", type=str, default='./features_memory.pkl',
                        help="the path to store features memory")
    parser.add_argument("--l_mem_path", type=str, default='./labels_memory.npy',
                        help="the path to store labels memory")

    # model
    parser.add_argument("--alpha", type=float, default=0.5, help="the weight of img feature")
    parser.add_argument("--theta", type=float, default=5.0, help="the temperature of softmax")
    parser.add_argument("--dropout", type=float, default=0.5, help="dropout in linear probe")
    parser.add_argument("--hidden_dim", type=int, default=256, help="hidden dimension")
    # basic
    parser.add_argument("--seed", type=int, default=1216, help="random seed")
    parser.add_argument("--logging_dir", type=str, default="./logs/", help="logging directory")
    parser.add_argument("--pretrained_model_dir", type=str, default="vit_large_patch16_224_in21k",
                        choices=["clip_vit_base_patch32", "resnet_18", "resnet_152",
                                 "swin_base_patch4_window7_224", "swin_large_patch4_window7_224",
                                 "vit_base_patch16_224_in21k", "vit_large_patch16_224_in21k"],
                        help="the choice of vision model")

    parser.add_argument("--vision_model", type=str, default="vit_large_patch16_224_in21k",
                        choices=["clip_vit_base_patch32", "resnet_18", "resnet_152",
                                 "vit_base_patch16_224_in21k", "vit_large_patch16_224_in21k", "vit_base_patch32_224_in21k"],
                        help="the choice of vision model")

    parser.add_argument("--is_lora", type=bool, default=False, help="is the lora")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints/", help="checkpoint path")
    parser.add_argument("--device", type=str, default="cuda:0", help="the device to use")
    # data
    parser.add_argument("--train_dataset_ratio", type=float, default=0.7, help="ratio of training dataset")
    parser.add_argument("--val_dataset_ratio", type=float, default=0.1, help="ratio of validation dataset")
    parser.add_argument("--test_dataset_ratio", type=float, default=0.2, help="ratio of test dataset")
    args = parser.parse_args()

    return args


def create_datasets(args, imgProcessor):
    """To create train, val, test datasets."""
    if args.dataset in ['Beijing', "Shanghai", "Guangzhou", "Newyork"] and args.data_type in ['pop', 'carbon', 'nightlight']:
        data = pd.read_csv(f"./data/{args.dataset}/downstream/{args.dataset}_{args.data_type}_indicators.csv").values
        if args.dataset != args.test_dataset:
            test_data = pd.read_csv(f"./data/{args.test_dataset}/downstream/{args.test_dataset}_{args.data_type}_indicators.csv").values
    else:
        raise ValueError("dataset not found")

    # filter the minus data
    data = data[:, [0, -1]]
    data = data[data[:, -1] > 0]
    # split dataset into train, val, test
    np.random.shuffle(data)

    if args.dataset != args.test_dataset:
        test_data = test_data[:, [0, -1]]
        test_data = test_data[test_data[:, -1] > 0]
        np.random.shuffle(test_data)
    else:
        test_data = data

    train_data = data[: int(len(data) * args.train_dataset_ratio)]
    need_train_data_len = int(len(train_data) * args.train_data_ratio)
    train_data = train_data[-need_train_data_len:]

    val_data = data[int(len(data) * args.train_dataset_ratio): int(
        len(data) * (args.train_dataset_ratio + args.val_dataset_ratio))]
    test_data = test_data[int(len(test_data) * (args.train_dataset_ratio + args.val_dataset_ratio)):]

    # mean = np.mean(train_data[:, -1])
    # std = np.std(train_data[:, -1])

    # args.mean = mean
    # args.std = std

    # use the median and IQR to replace the mean and std
    # mean = np.median(train_data[:, -1])
    # std = np.quantile(train_data[:, -1], 0.75) - np.quantile(train_data[:, -1], 0.25)

    mean = None
    std = None

    # create datasets
    train_dataset = DownstreamDataset(args.dataset, train_data, imgProcessor, mean, std)
    val_dataset = DownstreamDataset(args.dataset, val_data, imgProcessor, mean, std)
    test_dataset = DownstreamDataset(args.test_dataset, test_data, imgProcessor, mean, std)

    return train_dataset, val_dataset, test_dataset, mean, std


def train_one_epoch(model, criterion, data, epoch, optimizer, args, logger):
    """To train one epoch."""
    device = args.device

    model.train()
    dataloader = data["train_loader"]

    train_loss = []
    train_mae = []
    train_rmse = []
    train_r2 = []

    loop = tqdm(enumerate(dataloader), total=len(dataloader), desc="Epoch {} Training".format(epoch))
    for batch_count, batch in loop:
        (x_img, x_poi, x_aug, y) = batch  # x_img: [bs, 3, 224, 224], x_poi: [bs, 14], x_aug: [bs, 3, 224, 224], y: [batch_size]
        x_img = x_img.to(device=device)
        x_poi = x_poi.to(device=device)
        x_aug = x_aug.to(device=device)
        y = y.to(device=device)

        optimizer.zero_grad()

        vision_output = model.vision_model(x_img)
        vision_output_aug = model.vision_model(x_aug)
        img_features = vision_output.pooler_output if args.isPooled else vision_output.last_hidden_state[:, 1:, :]
        img_q = img_features.clone()
        poi_q = x_poi.clone()
        key_img_features, key_poi_features, key_labels, scores = model.find_nearest_key_to_query(img_q, poi_q, train=True)
        # during training, remove the first
        # key_features = key_features[:, 1:, ...]
        # key_labels = key_labels[:, 1:, ...]
        # scores = scores[:, 1:, ...]
        # label_hat = model.cross_attention(img_features, key_features, key_labels)
        label_hat = model.cross_attention(img_features, key_img_features, key_labels, scores)

        predicts, mean_std, mean_std_aug = model(vision_output.pooler_output, label_hat, vision_output_aug.pooler_output)

        loss_retriever = criterion[0](predicts, y)
        # loss_normalizer = criterion[1](predicts, y * data['std'] + data['mean'])
        loss = loss_retriever
        # contrastive_loss = (criterion[1](mean_std, mean_std_aug.detach()) + criterion[1](mean_std_aug, mean_std.detach())) / 2
        contrastive_loss = criterion[1](mean_std, mean_std_aug)
        if args.add_contrastive_loss:
            loss += contrastive_loss

        train_loss.append(loss_retriever.item())
        loss.backward()

        optimizer.step()

        loop.set_description(f'Epoch [{epoch}/{args.epoch_num}]')
        metrics = get_metrics(y.detach().cpu().numpy(), predicts.detach().cpu().numpy())
        loop.set_postfix(loss=loss_retriever.item(), mae=metrics["mae"], rmse=metrics["rmse"], r2=metrics["r2"])

        train_mae.append(metrics["mae"])
        train_rmse.append(metrics["rmse"])
        train_r2.append(metrics["r2"])

    info = 'Epoch [{}/{}] Train Loss: {:.4f}, MAE: {:.4f}, RMSE: {:.4f}, R2: {:.4f}'
    info = info.format(epoch, args.epoch_num, np.mean(train_loss), np.mean(train_mae), np.mean(train_rmse),
                       np.mean(train_r2))
    logger.info(info)

    return np.mean(train_loss)


def evaluate(model, data, epoch, args, logger, test=False):
    label_hats = []
    lables = []

    idx = 0

    device = args.device
    dataloader = data["val_loader"] if not test else data["test_loader"]

    model.eval()
    with torch.no_grad():
        for i, (x_img, x_poi, _, y) in enumerate(tqdm(dataloader, desc='Evaluation loop')):
            x_img = x_img.to(device=device)
            x_poi = x_poi.to(device=device)
            # x_aug = x_aug.to(device=device)
            y = y.to(device=device)

            vision_output = model.vision_model(x_img)
            img_features = vision_output.pooler_output if args.isPooled else vision_output.last_hidden_state[:, 1:, :]
            y = y.to(device)
            ## copy the data of features to another variable
            img_q = img_features.clone()
            poi_q = x_poi.clone()
            key_img_features, key_poi_features, key_labels, scores = model.find_nearest_key_to_query(img_q, poi_q)
            # label_hat = model.cross_attention(img_features, key_features, key_labels)
            label_hat = model.cross_attention(img_features, key_img_features, key_labels, scores)

            predicts, _, _ = model(vision_output.pooler_output, label_hat)

            label_hats.append(predicts.detach().cpu())
            lables.append(y.detach().cpu())

        lables = torch.cat(lables)
        label_hats = torch.cat(label_hats)

        metrics = get_metrics(lables, label_hats)

        logger.info(f"{'Eval' if not test else 'Test'} Epoch: {epoch} " + " ".join(
            [f"{k}: {round(v, 4):.4f}" for k, v in metrics.items()]))

        return metrics


def main(args):
    param = f'lr_{args.lr}_wd_{args.wd}'.replace(".", "dot")

    # set_random_seed(24)
    set_random_seed(args.seed)

    # create logger
    if not os.path.exists(args.logging_dir):
        os.makedirs(args.logging_dir)

    logger = logging.getLogger()
    logger.setLevel(level=logging.INFO)

    if len(args.mark) > 0:
        args.mark += "_"
    logfile = args.logging_dir + f'{args.mark}{args.data_type}_{args.dataset}_{param}_{datetime.now().strftime("%Y-%m-%d-%H-%M-%S")}.log'
    handler = logging.FileHandler(logfile, mode='w')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)

    logger.addHandler(handler)
    logger.addHandler(console)

    logger.info(args)
    logger.info(param)
    logger.info("---------------------------")
    # create model
    # device = torch.device("cpu" if "cpu" in args.device else args.device)
    device = args.device

    if "pretrained" not in args.pretrained_model_dir:
        args.pretrained_model_dir = args.pretrained_model_dir.replace("_", "-")
        vision_model, imageProcessor = get_vision_model(args.pretrained_model_dir)
    else:
        if args.is_lora:
            args.vision_model = args.vision_model.replace("_", "-")
            vision_model, imageProcessor = get_vision_model(args.vision_model)
            vision_model = PeftModel.from_pretrained(vision_model, args.pretrained_model_dir)
        else:
            vision_model = AutoModel.from_pretrained(args.pretrained_model_dir, local_files_only=True)
            imageProcessor = AutoImageProcessor.from_pretrained(args.pretrained_model_dir, local_files_only=True)

    # create datasets
    train_dataset, val_dataset, test_dataset, mean, std = create_datasets(args, imageProcessor)

    # set_random_seed(args.seed)

    logger.info("train dataset size: {}".format(len(train_dataset)))
    logger.info("val dataset size: {}".format(len(val_dataset)))
    logger.info("test dataset size: {}".format(len(test_dataset)))

    # create dataloaders
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    data = {}
    data["train_loader"] = train_dataloader
    data["val_loader"] = val_dataloader
    data["test_loader"] = test_dataloader
    data["mean"] = mean
    data["std"] = std

    model = ContextModel(vision_model, train_dataloader, args.n_neighbours, device, args.hidden_dim, mean, std, # args.dropout, args.alpha,
                         args.f_mem_path, args.l_mem_path, args.isPooled, args.theta)

    for p in model.vision_model.parameters():
        p.requires_grad = False

    logger.info("model parameters: {}".format(count_all_parameters(model)))
    logger.info("model trainable parameters: {}".format(count_trainable_parameters(model)))

    # create optimizer
    trained_parameters = []
    for name, named_param in model.named_parameters():
        if "vision_model" in name:
            continue
        if named_param.requires_grad:
            trained_parameters.append(named_param)

    optimizer = torch.optim.Adam(trained_parameters, lr=args.lr, weight_decay=args.wd)

    criterion = [nn.L1Loss(), nn.L1Loss()]

    best_mae_val_loss = float("inf")
    best_epoch = 0

    model_save_path = args.checkpoint_dir + f"{args.pretrained_model_dir}_{args.dataset}_{args.data_type}/"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)

    counter = 0
    early_stop = False

    args.model_path = args.mark
    if args.test_only:
        args.epoch_num = 0

    if args.dataset != args.test_dataset:
        args.epoch_num = 0
        args.model_path = args.mark.replace(f"train_{args.dataset}_test3_{args.test_dataset}", f"train_{args.dataset}")

    if args.train_data_ratio != 1:
        args.epoch_num = 0
        args.model_path = args.mark.replace(f"train_{args.dataset}_factor_{str(args.train_data_ratio).replace('.', 'dot')}", f"train_{args.dataset}")

    train_losses = []
    val_losses = []
    for epoch in range(args.epoch_num):
        logger.info("Start epoch {}".format(epoch))

        train_loss = train_one_epoch(model, criterion, data, epoch, optimizer, args, logger)
        train_losses.append(train_loss)
        completed_epoch = epoch + 1

        cur_metrics = evaluate(model, data, completed_epoch, args, logger)
        val_losses.append(cur_metrics["mae"])

        # TODO maybe we should only save best checkpoints
        checkpoint_dict = {
            "epoch": completed_epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if cur_metrics["mae"] < best_mae_val_loss:
            counter = 0
            best_epoch = epoch
            torch.save(
                checkpoint_dict,
                # os.path.join(args.checkpoint_dir, f"epoch_{completed_epoch}.pt"),
                os.path.join(model_save_path, f"{args.model_path}{args.data_type}_{args.dataset}_{param}_best_model.pt"),
            )
            best_mae_val_loss = cur_metrics["mae"]

            logger.info("Best MAE Result: {}".format(cur_metrics["mae"]))
        else:
            counter += 1
            logger.info(f"early stop training {counter}/{args.patience}")
            if counter >= args.patience:
                early_stop = True
        if early_stop:
            logger.info("early stop, finishing training")
            break

    logger.info("finished training")
    logger.info("Best MAE Result: {} from the {}".format(best_mae_val_loss, param))
    logger.info("Current alpha {:.4f}".format(model.alpha.data.item()))
    logger.info("Current beta  {:.4f}".format(model.beta.data.item()))
    logger.info("Current theta  {:.4f}".format(model.theta.data.item()))
    logger.info("-------------------------------------------")
    logger.info("loading the parameter from the Best epoch {}".format(best_epoch))

    best_checkpoint = torch.load(os.path.join(model_save_path, f"{args.model_path}{args.data_type}_{args.dataset}_{param}_best_model.pt"), map_location=torch.device("cpu"))

    model.load_state_dict(best_checkpoint["state_dict"])
    model.to(device)
    evaluate(model, data, 0, args, logger, True)

    for path in [args.f_mem_path, args.l_mem_path]:
        if os.path.exists(path) and os.path.isfile(path):
            os.remove(path)

    # for draw
    steps = list(range(1, len(train_losses) + 1))
    plt.plot(steps, train_losses, label='Training Loss', color='red')
    plt.plot(steps, val_losses, label='Validation Loss', color='blue')
    # add title with label
    plt.title(
        f"{args.mark}{args.data_type}_{args.dataset}_{param}_{args.vision_model}")
    plt.xlabel('Steps')
    plt.ylabel('Loss')

    # show the image
    plt.legend()
    plt.savefig(logfile.replace(".log", ".png"))

    # plt.show()

    if not args.save and os.path.exists(os.path.join(model_save_path, f"{args.model_path}{args.data_type}_{args.dataset}_{param}_best_model.pt")):
        os.remove(os.path.join(model_save_path, f"{args.model_path}{args.data_type}_{args.dataset}_{param}_best_model.pt"))


if __name__ == "__main__":
    args = create_args()
    main(args)
