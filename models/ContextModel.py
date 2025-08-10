import os
import pickle
import math
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
import torch.nn.functional as F


def denormalize(label_hat, mean, std):
    return label_hat * std + mean


class ContextModel(nn.Module):
    def __init__(self, vision_model, train_loader, n_neighbours, device, hidden_dim, mean=0.1, std=0.5, f_mem_path=None,
                 l_mem_path=None, isPooled=True, theta=5.0):
        super().__init__()
        self.mean = mean
        self.std = std

        self.isPooled = isPooled

        self.vision_model = vision_model
        self.device = device
        # frozen the  parameter
        self.vision_model = vision_model.to(self.device)

        self.n_neighbours = n_neighbours
        assert self.n_neighbours > 0, "the number of neighbours is less than 0"

        self.memory_size = None
        self.num_sampled_features = None
        self.f_mem_path = f_mem_path
        self.l_mem_path = l_mem_path

        self.create_memory(train_loader)
        self.save_memory()
        self.img_feature_memory = self.img_feature_memory.to(self.device)
        self.poi_feature_memory = self.poi_feature_memory.to(self.device)
        self.label_memory = self.label_memory.to(self.device)

        self.image_hidden_state_dim = vision_model.config.hidden_size
        self.hidden_dim = hidden_dim

        # cuda before nn.Parameter
        self.alpha = nn.Parameter(torch.tensor(0.5).to(self.device), requires_grad=True)
        self.beta = nn.Parameter(torch.tensor(0.5).to(self.device), requires_grad=True)
        self.theta = nn.Parameter(torch.tensor(theta).to(self.device), requires_grad=True)

        # single linear
        # self.de_normalizer = nn.Sequential(
        #     nn.Linear(self.image_hidden_state_dim, 2),
        #     nn.ReLU(),
        # ).to(self.device)

        # mlp
        self.de_normalizer = nn.Sequential(
            nn.Linear(self.image_hidden_state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 4, 2),
        ).to(self.device)

    def get_mean_std(self, image_embeds):
        if image_embeds is None:
            return None
        mean_std = self.de_normalizer(image_embeds)  # (bs, 2) or (bs, len, 2)
        if len(mean_std.shape) > 2:
            mean_std = torch.mean(mean_std, dim=1)
        return mean_std

    def forward(self, image_embeds, label_hat, image_embeds_aug=None):
        mean_std = self.get_mean_std(image_embeds)
        mean_std_aug = self.get_mean_std(image_embeds_aug)

        mean = self.mean * mean_std[:, 0]
        std = self.std * mean_std[:, 1]
        # mean = self.mean
        # std = self.std

        label_hat = denormalize(label_hat, mean, std)
        return label_hat, mean_std, mean_std_aug

    def create_memory(self, train_loader):
        img_feature_memory = list()
        poi_feature_memory = list()
        label_memory = list()
        idx = 0
        with torch.no_grad():
            for i, (x_img, x_poi, _, y) in enumerate(tqdm(train_loader, desc='Memory Creation loop')):
                x_img = x_img.to(self.device)
                x_poi = x_poi.to(self.device)
                x_img = x_img.to(self.device)
                y = y.to(self.device)
                vision_output = self.vision_model(x_img, return_dict=True)  # features of shape (BS, PS, D) or (BS, D)
                label = y  # labels of shape (BS,)
                if not self.isPooled:
                    features = vision_output.last_hidden_state[:, 1:, :]

                    normalized_features = features / torch.norm(features, dim=2, keepdim=True)
                    normalized_poi_features = x_poi / (torch.norm(x_poi, dim=1, keepdim=True) + 1e-8)
                    # normalized_features = normalized_features.flatten(0, 1)
                    img_feature_memory.append(normalized_features.detach().cpu())
                    poi_feature_memory.append(normalized_poi_features.detach().cpu())
                    label_memory.append(label.detach().cpu())
                else:
                    features = vision_output.pooler_output

                    normalized_features = features / torch.norm(features, dim=1, keepdim=True)
                    normalized_poi_features = x_poi / (torch.norm(x_poi, dim=1, keepdim=True) + 1e-8)

                    img_feature_memory.append(normalized_features.detach().cpu())
                    poi_feature_memory.append(normalized_poi_features.detach().cpu())
                    label_memory.append(label.detach().cpu())

            self.img_feature_memory = torch.cat(img_feature_memory)
            self.poi_feature_memory = torch.cat(poi_feature_memory)
            self.label_memory = torch.cat(label_memory)

            self.mean = torch.mean(self.label_memory)
            self.std = torch.std(self.label_memory)

            # self.mean = torch.median(self.label_memory)
            # self.std = torch.quantile(self.label_memory, 0.75) - np.quantile(self.label_memory, 0.25)

            self.label_memory = (self.label_memory - self.mean) / self.std

            self.memory_size = len(self.label_memory)

    def save_memory(self):
        if self.f_mem_path is not None:
            with open(self.f_mem_path, "wb") as f:
                pickle.dump((self.img_feature_memory.cpu(), self.poi_feature_memory.cpu()), f)
        if self.l_mem_path is not None:
            torch.save(self.label_memory.cpu(), self.l_mem_path)

    def load_memory(self):
        if self.f_mem_path is not None and self.l_mem_path is not None and os.path.isfile(
                self.f_mem_path) and os.path.isfile(self.l_mem_path):
            with open(self.f_mem_path, "rb") as f:
                img_feature_memory, poi_feature_memory = pickle.load(f)
            self.img_feature_memory = img_feature_memory.to(self.device)
            self.poi_feature_memory = poi_feature_memory.to(self.device)
            self.label_memory = torch.load(self.l_mem_path).to(self.device)
            return True
        return False

    def cross_attention(self, q, k, v, score=None, beta=0.02):
        """
        Args:
            :param train: whether training or not
            :param q: query tensor of shape (bs, d_k)
            :param v: key tensor of shape (bs, NN, d_k)
            :param k: value tensor of shape (bs, NN, label_dim)
            :param score: the attn score
            :param beta: scale factor
        """
        if score is not None:
            return self.cross_attention_from_score(score, v)
        if not self.isPooled:
            return self.cross_attention_colbert(q, k, v, beta)
        d_k = q.size(-1)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        q = q.unsqueeze(1)  ## (bs, 1, d_k)
        attn = torch.einsum("bld,bnd->bln", q, k) / beta
        attn = attn.squeeze(1)
        attn = F.softmax(attn, dim=-1)
        attn = attn.unsqueeze(-1)
        label_hat = torch.einsum("bns,bnk->bsk", attn, v)
        label_hat = label_hat.squeeze(-1)
        return label_hat

    def cross_attention_from_score(self, score, v):
        # attn = score / score.sum(dim=-1, keepdim=True)
        attn = F.softmax(score * self.theta, dim=-1)
        # threshold = 1 / self.n_neighbours
        # attn[attn < threshold] = 0
        # attn = attn / attn.sum(dim=-1, keepdim=True)
        attn = attn.unsqueeze(-1)
        label_hat = torch.einsum("bns,bnk->bsk", attn, v)
        label_hat = label_hat.reshape(-1)
        return label_hat

    def cross_attention_colbert(self, q, k, v, beta=0.02, mode='max'):
        d_k = q.size(-1)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        q = q.unsqueeze(1)  ## (bs, 1, num_patches, d_k)
        attn = torch.einsum("blnd,bmnd->blmn", q, k)
        attn = attn.squeeze(1)
        if mode == 'sum':
            attn = torch.sum(attn, dim=-1)
        elif mode == 'mean':
            attn = torch.mean(attn, dim=-1)
        elif mode == 'max':
            attn = torch.max(attn, dim=-1)[0]
        attn = F.softmax(attn * self.theta, dim=-1)
        attn = attn.unsqueeze(-1)
        label_hat = torch.einsum("bns,bnk->bsk", attn, v)
        label_hat = label_hat.reshape(-1)
        return label_hat

    def get_img_score(self, img_q, img_k, mode='max', train=False):
        if len(img_k.shape) == 3:
            similarity = torch.einsum('bnf,lf->bnl', img_q / torch.norm(img_q, dim=2, keepdim=True),
                                      img_k.flatten(0, 1))  # (BS, PS, (N * PS))
            similarity = similarity.reshape(img_q.shape[0], img_q.shape[1], img_k.shape[0], -1)
        else:
            similarity = torch.einsum('bnf,blf->bnl', img_q / torch.norm(img_q, dim=2, keepdim=True),
                                      img_k.flatten(1, 2))  # (BS, PS, (N * PS))
            similarity = similarity.reshape(img_q.shape[0], img_q.shape[1], img_k.shape[1], -1)
        if mode == 'max':
            similarity = torch.max(similarity, dim=-1)[0]
        elif mode == 'sum':
            similarity = torch.sum(similarity, dim=-1)
        elif mode == 'mean':
            similarity = torch.mean(similarity, dim=-1)
        similarity = torch.sum(similarity, dim=1)
        if train:
            max_index = torch.argmax(similarity, dim=-1)
            similarity[:, max_index] = -torch.inf
        img_score = F.softmax(similarity, dim=-1)
        return img_score

    def get_poi_score(self, poi_q, poi_k, train=False):
        if len(poi_k.shape) == 2:
            poi_similarity = torch.einsum(
                'bf,nf->bn', poi_q / (torch.norm(poi_q, dim=1, keepdim=True) + 1e-8), poi_k)
        else:
            poi_similarity = torch.einsum(
                'bf,bnf->bn', poi_q / (torch.norm(poi_q, dim=1, keepdim=True) + 1e-8), poi_k.flatten(1, 2))

        if train:
            max_index = torch.argmax(poi_similarity, dim=-1)
            poi_similarity[:, max_index] = -torch.inf
        poi_score = F.softmax(poi_similarity, dim=-1)  # (BS, N)
        return poi_score

    def get_label_score(self, img_q, poi_q, img_k, poi_k, mode, train=False):
        img_score = self.get_img_score(img_q, img_k, mode, train)
        poi_score = self.get_poi_score(poi_q, poi_k, train)

        # score = score / np.sqrt(query.size(-1))
        total_sum = self.alpha + self.beta + 1e-8
        score = (self.alpha / total_sum) * img_score + (self.beta / total_sum) * poi_score

        return score

    def search_nearest_neighbors(self, img_q, poi_q, random=False, mode='max', train=False):
        # if self.isPooled:
        #     img_score = torch.einsum(
        #         'bf,nf->bn',
        #         img_q / torch.norm(img_q, dim=1, keepdim=True),
        #         self.img_feature_memory
        #     )
        # else:
        #     img_score = self.get_img_score(img_q, self.img_feature_memory, mode, train)
        #
        # poi_score = img_score
        # if self.poi_feature_memory is not None:
        #     poi_score = self.get_poi_score(poi_q, self.poi_feature_memory, train)

        score = self.get_label_score(img_q, poi_q, self.img_feature_memory, self.poi_feature_memory, mode, train)

        sorted_score, sorted_idx = torch.sort(score, dim=-1, descending=True)

        if random:
            random_indices = np.random.choice(sorted_idx.shape[-1], size=self.n_neighbours, replace=False)
            selected = sorted_idx[:, random_indices]
            sorted_score = sorted_score[:, random_indices]
        else:
            selected = sorted_idx[:, :self.n_neighbours]  # B * n_neighbours
            sorted_score = sorted_score[:, :self.n_neighbours]  # B * n_neighbours
        return selected, sorted_score

    def find_nearest_key_to_query(self, img_q, poi_q, train=False):
        bs = img_q.shape[0]
        neighbors, scores = self.search_nearest_neighbors(img_q, poi_q, train=train)
        neighbors = neighbors.flatten()
        key_img_features = self.img_feature_memory[neighbors]
        key_img_features = key_img_features.reshape(bs, self.n_neighbors, -1) if self.isPooled \
            else key_img_features.reshape(bs, self.n_neighbours, -1, key_img_features.shape[-1])
        key_poi_features = self.poi_feature_memory[neighbors]
        key_poi_features = key_poi_features.reshape(bs, self.n_neighbors, -1) if self.isPooled \
            else key_poi_features.reshape(bs, self.n_neighbours, -1, key_poi_features.shape[-1])

        key_labels = self.label_memory[neighbors]
        key_labels = key_labels.reshape(bs, self.n_neighbours, -1)

        keys_scores = self.get_label_score(img_q, poi_q, key_img_features, key_poi_features, mode='max')
        return key_img_features, key_poi_features, key_labels, keys_scores
