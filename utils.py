import json
import random
import os
from PIL import Image
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from torch.utils.data import Dataset
from transformers import CLIPImageProcessor, CLIPVisionModel, ResNetModel, AutoImageProcessor, ViTImageProcessor, \
    ViTModel, AutoModel


def get_vision_model(vision_model_name):
    if "clip" in vision_model_name:
        vision_model = CLIPVisionModel.from_pretrained(f"openai/{vision_model_name}",
                                                       cache_dir='./pretrained_model', local_files_only=True)
        imgProcessor = CLIPImageProcessor.from_pretrained(f"openai/{vision_model_name}",
                                                          cache_dir='./pretrained_model', local_files_only=True)
    elif "resnet" in vision_model_name:
        vision_model = ResNetModel.from_pretrained(f"microsoft/{vision_model_name}",
                                                   cache_dir='./pretrained_model', local_files_only=True)
        imgProcessor = AutoImageProcessor.from_pretrained(f"microsoft/{vision_model_name}",
                                                          cache_dir='./pretrained_model', local_files_only=True)
    elif "vit" in vision_model_name:
        vision_model = ViTModel.from_pretrained(f"google/{vision_model_name}",
                                                cache_dir='./pretrained_model', local_files_only=True)
        imgProcessor = ViTImageProcessor.from_pretrained(f"google/{vision_model_name}",
                                                         cache_dir='./pretrained_model', local_files_only=True)
    elif "swin" in vision_model_name:
        vision_model = AutoModel.from_pretrained(f"microsoft/{vision_model_name}",
                                                 cache_dir='./pretrained_model', local_files_only=True)
        imgProcessor = AutoImageProcessor.from_pretrained(f"microsoft/{vision_model_name}",
                                                          cache_dir='./pretrained_model', local_files_only=True)
    else:
        raise NotImplementedError(f"Unknown vision model {vision_model_name}")

    return vision_model, imgProcessor


def pearson_correlation(x, y):
    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) != len(y):
        raise ValueError("the length of x and y must be equal")

    x_mean = np.mean(x)
    y_mean = np.mean(y)

    covariance = np.sum((x - x_mean) * (y - y_mean))

    x_std = np.sqrt(np.sum((x - x_mean) ** 2))
    y_std = np.sqrt(np.sum((y - y_mean) ** 2))

    if x_std == 0 or y_std == 0:
        return 0

    pcc = covariance / (x_std * y_std)

    return pcc


def get_metrics(y_true, y_pred):
    metrics = {}
    metrics["mse"] = mean_squared_error(y_true, y_pred)
    metrics["mae"] = mean_absolute_error(y_true, y_pred)
    metrics["rmse"] = np.sqrt(metrics["mse"])
    metrics["r2"] = r2_score(y_true, y_pred)
    metrics["mape"] = mean_absolute_percentage_error(y_true, y_pred)
    metrics["pcc"] = pearson_correlation(y_pred, y_true)
    return metrics


def count_trainable_parameters(model):
    """To compute the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_all_parameters(model):
    """To compute the number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def set_random_seed(seed):
    """To set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def unwrap_model(model):
    if hasattr(model, "module"):
        return model.module
    else:
        return model


def get_clip_metrics(logits_per_image, logits_per_text):
    metrics = {}

    logits = {"image_to_text": logits_per_image, "text_to_image": logits_per_text}

    for name, cur_logits in logits.items():
        all_preds = []
        for logit in cur_logits:
            ground_truth = torch.arange(len(logit)).view(-1, 1)
            ranking = torch.argsort(logit, descending=True)
            preds = torch.where(ranking == ground_truth)[1]
            preds = preds.detach().cpu().numpy()
            all_preds.append(preds)
        all_preds = np.concatenate(all_preds, axis=0)
        metrics[f"{name}_mean_rank"] = all_preds.mean() + 1
        metrics[f"{name}_median_rank"] = np.floor(np.median(all_preds)) + 1
        for k in [1, 5, 10]:
            metrics[f"{name}_R@{k}"] = np.mean(all_preds < k)

    return metrics

    
class DownstreamDataset(Dataset):
    """Dataset for linear probe task.

    Args:
        dataset_name (str): The name of the dataset.
        downstream_data (np.array): dataframe of data
        imgProcessor (torchvision.transforms): image processor
    """

    def __init__(self, dataset_name, downstream_data=None, imgProcessor: CLIPImageProcessor = None, mean=None,
                 std=None):
        super().__init__()

        self.imageProcessor = imgProcessor  # image processor for CoCa

        self.img_tensors = []
        self.poi_tensors = []
        self.aug_img_tensors = []
        self.y = []

        with open(f"./data/{dataset_name}/downstream/{dataset_name}_poi_indicators.json", "r", encoding="utf-8") as f:
            self.poi_vectors = json.load(f)

        for idx, row in enumerate(downstream_data):
            _image_path = os.path.join(f"./data/{dataset_name}/images", f"{row[0]}.png")

            _im = Image.open(_image_path).convert("RGB")
            imgs_to_deal = [_im, _im.transpose(Image.FLIP_LEFT_RIGHT), _im.transpose(Image.FLIP_TOP_BOTTOM)]
            imgs_dealt = []
            for im in imgs_to_deal:
                im_t = imgProcessor.preprocess(im, return_tensors='pt')['pixel_values'][0]  # [3, 224, 224]
                imgs_dealt.append(im_t)
            self.img_tensors.append(imgs_dealt[0])

            self.poi_tensors.append(torch.tensor(self.poi_vectors[row[0]]))
            self.aug_img_tensors.append(random.choice(imgs_dealt[1:]))
            if mean is None and std is None:
                mean, std = 0, 1
            self.y.append((row[-1] - mean) / std)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.img_tensors[index], self.poi_tensors[index], self.aug_img_tensors[index], np.float32(self.y[index])
