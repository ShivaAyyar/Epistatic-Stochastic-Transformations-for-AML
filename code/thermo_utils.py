# -*- coding: utf-8 -*-
"""
Stochastic Thermometer Encoding Utilities
Contains encoding classes, models, attack algorithms, and evaluation functions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets import FashionMNIST
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats
from moran_genetic_algorithm import MoranGeneticAlgorithm

# ============================================================================
# DATASET WRAPPER
# ============================================================================

class FashionMNISTDataset(Dataset):
    def __init__(self, data_dir, train, download, transform=None):
        self.data = FashionMNIST(
            root=data_dir,
            train=train,
            transform=transform,
            download=download
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    @property
    def classes(self):
        return self.data.classes


# ============================================================================
# ENCODING TRANSFORMATIONS
# ============================================================================

class ThermometerEncoding:
    def __init__(self, levels=16):
        self.levels = levels

    def __call__(self, x):
        C, H, W = x.shape
        x = x.unsqueeze(-1)
        thresholds = torch.linspace(0, 1, self.levels, device=x.device)
        thresholds = thresholds.view(1, 1, 1, self.levels)
        encoded = (x > thresholds).float()
        encoded = encoded.permute(3, 0, 1, 2)
        return encoded.reshape(self.levels * C, H, W)


class OneHotEncoding:
    def __init__(self, levels=16):
        self.levels = levels

    def __call__(self, x: torch.Tensor):
        C, H, W = x.shape
        indices = torch.clamp((x * (self.levels - 1)).long(), min=0, max=self.levels - 1)
        one_hot = torch.nn.functional.one_hot(indices, num_classes=self.levels).float()
        return one_hot.permute(3, 0, 1, 2).reshape(self.levels * C, H, W)


class StochasticThermometerEncoding:
    def __init__(self, levels=16):
        self.levels = levels

    def __call__(self, x):
        C, H, W = x.shape
        x_expanded = x.unsqueeze(-1)
        thresholds = torch.linspace(0, 1, self.levels, device=x.device)
        encoded = (x_expanded > thresholds).float()
        idx = torch.rand(C, H, W, self.levels, device=x.device).argsort(dim=-1)
        shuffled = torch.gather(encoded, dim=-1, index=idx)
        shuffled = shuffled.permute(3, 0, 1, 2).reshape(self.levels * C, H, W)
        return shuffled


class StochasticOneHotEncoding:
    def __init__(self, levels=16):
        self.levels = levels

    def __call__(self, x: torch.Tensor):
        C, H, W = x.shape
        indices = torch.clamp((x * (self.levels - 1)).long(), min=0, max=self.levels - 1)
        one_hot = torch.nn.functional.one_hot(indices, num_classes=self.levels).float()
        perm_idx = torch.rand(C, H, W, self.levels, device=x.device).argsort(dim=-1)
        scrambled = torch.gather(one_hot, dim=-1, index=perm_idx)
        scrambled = scrambled.permute(3, 0, 1, 2).reshape(self.levels * C, H, W)
        return scrambled


class BitFlipThermometerEncoding:
    def __init__(self, levels=16):
        self.levels = levels

    def __call__(self, x):
        C, H, W = x.shape
        x_expanded = x.unsqueeze(-1)
        thresholds = torch.linspace(0, 1, self.levels, device=x.device)
        encoded = (x_expanded > thresholds).float()
        flip_mask = (torch.rand(C, H, W, 1, device=x.device) < 0.5).float()
        encoded = flip_mask * (1 - encoded) + (1 - flip_mask) * encoded
        encoded = encoded.permute(3, 0, 1, 2).reshape(self.levels * C, H, W)
        return encoded


class BitDropoutThermometerEncoding:
    def __init__(self, levels=16, silence_prob=0.5):
        self.levels = levels
        self.silence_prob = silence_prob

    def __call__(self, x):
        mask = torch.rand_like(x) > self.silence_prob
        encoded = x * mask
        return encoded


# ============================================================================
# MODELS
# ============================================================================

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(16 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class SmallCNN_Thermometer_or_One_Hot(nn.Module):
    def __init__(self, levels=16):
        super().__init__()
        self.conv1 = nn.Conv2d(levels, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(16 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ============================================================================
# DECODING FUNCTIONS
# ============================================================================

def decode_thermometer_to_raw(encoded_images, levels=16):
    """Convert thermometer encoded images back to raw [0,1] pixel values."""
    B, CL, H, W = encoded_images.shape
    C = CL // levels
    reshaped = encoded_images.reshape(B, C, levels, H, W)
    intensity = reshaped.sum(dim=2)
    raw_images = intensity / levels
    raw_images = torch.clamp(raw_images, 0.0, 1.0)
    return raw_images


def decode_onehot_to_raw(encoded_images, levels=16):
    """Convert one-hot encoded images back to raw [0,1] pixel values."""
    B, CL, H, W = encoded_images.shape
    C = CL // levels
    reshaped = encoded_images.reshape(B, C, levels, H, W)
    bin_indices = reshaped.argmax(dim=2)
    raw_images = bin_indices.float() / (levels - 1)
    raw_images = torch.clamp(raw_images, 0.0, 1.0)
    return raw_images


# ============================================================================
# ADVERSARIAL ATTACKS - PGD
# ============================================================================

def pgd_attack(model, images, labels, eps=0.3, alpha=0.01, steps=40, device="cuda"):
    """Standard PGD adversarial attack on continuous images in [0, 1]."""
    model.eval()
    images = images.to(device)
    labels = labels.to(device)
    
    adv_images = images + torch.empty_like(images).uniform_(-eps, eps)
    adv_images = torch.clamp(adv_images, 0, 1).detach()

    for _ in range(steps):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = torch.nn.functional.cross_entropy(outputs, labels)
        grad = torch.autograd.grad(loss, adv_images)[0]
        adv_images = adv_images + alpha * grad.sign()
        perturbation = torch.clamp(adv_images - images, min=-eps, max=eps)
        adv_images = torch.clamp(images + perturbation, 0, 1).detach()

    return adv_images


# ============================================================================
# ADVERSARIAL ATTACKS - LS-PGA
# ============================================================================

BIG = 1e6

def flatten_last_torch(x):
    """x: [B, C, H, W, L] -> [B, C*L, H, W]"""
    B, C, H, W, L = x.shape
    return x.permute(0, 1, 4, 2, 3).reshape(B, C*L, H, W)


def unflatten_last_torch(x, C, L):
    """x: [B, C*L, H, W] -> [B, C, H, W, L]"""
    B, CL, H, W = x.shape
    assert CL == C*L
    return x.reshape(B, C, L, H, W).permute(0, 1, 3, 4, 2)


def discretize_uniform_torch(x, levels, thermometer=False):
    """Returns [B, C, H, W, L]"""
    B, C, H, W = x.shape
    indices = torch.clamp((x * (levels - 1)).long(), min=0, max=levels-1)
    one_hot = F.one_hot(indices, num_classes=levels).float()
    if thermometer:
        rev = torch.flip(one_hot, dims=[-1]).cumsum(dim=-1)
        thermo = torch.flip(rev, dims=[-1])
        return thermo
    else:
        return one_hot


def thermometer_to_one_hot_torch(x):
    """x: [B,C,H,W,L] thermometer -> one-hot"""
    int_x = x.sum(dim=-1).long() - 1
    int_x = torch.clamp(int_x, min=0)
    return F.one_hot(int_x, num_classes=x.shape[-1]).float()


def one_hot_to_thermometer_torch(x):
    """x: [B,C,H,W,L] one-hot -> thermometer"""
    rev = torch.flip(x, dims=[-1]).cumsum(dim=-1)
    return torch.flip(rev, dims=[-1])


def discretize_range_torch(discretize_fn, levels, low, high, thermometer=False, flattened=False):
    """Returns flattened mask: [B, C*L, H, W] if flattened=True, otherwise [B,C,H,W,L]"""
    alphas = torch.linspace(0.0, 1.0, steps=levels, device=low.device)
    out = 0.0
    for alpha in alphas:
        v = (alpha * low + (1.0 - alpha) * high)
        q = discretize_fn(v, levels=levels, thermometer=thermometer)
        if thermometer:
            q = thermometer_to_one_hot_torch(q)
        out = out + q
    mask = (out > 0.0).float()
    if flattened:
        return flatten_last_torch(mask)
    return mask


def lspga_torch(x, model, discretize_fn=discretize_uniform_torch,
                projection_fn=lambda z: z, levels=16, steps=10, eps=8.0/255.0,
                attack_step=1.0, thermometer=False, noisy_grads=False,
                y=None, inv_temp=1.0, anneal_rate=1.2, device=None):
    """LS-PGA implementation in PyTorch"""
    if device is None:
        device = x.device

    x = x.to(device)
    B, C, H, W = x.shape

    low = torch.clamp(x - eps, 0.0, 1.0)
    high = torch.clamp(x + eps, 0.0, 1.0)

    flat_mask_unflattened = discretize_range_torch(
        discretize_fn, levels, low, high, thermometer=thermometer, flattened=False
    )
    mask = flat_mask_unflattened

    if noisy_grads:
        activation_logits = torch.randn_like(mask, device=device)
    else:
        activation_logits = torch.zeros_like(mask, device=device)

    activation_logits = activation_logits.clone().detach().requires_grad_(True)
    inferred_y = None

    for i in range(steps):
        masked_logits = activation_logits * mask - BIG * (1.0 - mask)
        activation_probs = F.softmax(inv_temp * masked_logits, dim=-1)

        if thermometer:
            activation_probs = activation_probs.flip(-1).cumsum(dim=-1).flip(-1)

        flat_activation = flatten_last_torch(activation_probs)
        projected = projection_fn(flat_activation)
        logits_discretized = model(projected)

        if i == 0 and y is None:
            inferred_y = torch.argmax(logits_discretized.detach(), dim=1)
            y_tensor = inferred_y
        else:
            y_tensor = y if y is not None else inferred_y

        if y_tensor is None:
            raise RuntimeError("y became None")
        loss = F.cross_entropy(logits_discretized, y_tensor)

        grad = torch.autograd.grad(loss, activation_logits, retain_graph=False, create_graph=False)[0]
        signed_grad = torch.sign(grad).detach()
        activation_logits = (activation_logits + attack_step * signed_grad).detach().requires_grad_(True)
        inv_temp = inv_temp * anneal_rate

    final_al = activation_logits * mask - BIG * (1.0 - mask)
    bit_to_activate = final_al.argmax(dim=-1)
    one_hot = F.one_hot(bit_to_activate, num_classes=levels).float()

    inp = one_hot
    if thermometer:
        inp = one_hot_to_thermometer_torch(one_hot)

    flattened_inp = flatten_last_torch(inp)
    return flattened_inp.detach()


# ============================================================================
# CROSS-MODEL EVALUATION
# ============================================================================

def evaluate_cross_model_adversarial(models_dict, test_loader, device, 
                                     eps=0.3, steps=7, max_batches=None, 
                                     attack_type='pgd'):
    """
    Evaluate each model against adversarial examples from all models.
    
    Args:
        models_dict: dict mapping model names to model objects
        test_loader: DataLoader for test set
        device: torch device
        eps: perturbation budget
        steps: attack steps (used for 'pgd', overridden to 1 for 'fgsm')
        max_batches: limit number of batches (None = all)
        attack_type: 'pgd', 'fgsm', or 'random'
    
    Returns:
        accuracy_matrix: dict with accuracy matrix
        perturbations: dict with perturbation directions for each model
        success_masks: dict with success/failure masks
    """
    # Set all models to eval mode
    for m in models_dict.values():
        m.eval()

    accuracy_matrix = {defender: {attacker: 0 for attacker in models_dict.keys()}
                       for defender in models_dict.keys()}

    perturbations = {name: [] for name in models_dict.keys()}
    success_masks = {
        defender: {attacker: [] for attacker in models_dict.keys()}
        for defender in models_dict.keys()
    }

    total_samples = 0
    batch_count = 0

    actual_steps = 1 if attack_type == 'fgsm' else steps if attack_type == 'pgd' else 0

    for images, labels in tqdm(test_loader, desc=f"Cross-model evaluation ({attack_type})"):
        if max_batches and batch_count >= max_batches:
            break
        batch_count += 1

        images = images.to(device)
        labels = labels.to(device)
        batch_size = images.shape[0]
        total_samples += batch_size

        adv_examples = {}

        if attack_type == 'random':
            for attacker_name in models_dict.keys():
                delta = torch.empty_like(images).uniform_(-eps, eps)
                adv_examples[attacker_name] = torch.clamp(images + delta, 0.0, 1.0)
                perturbations[attacker_name].append((adv_examples[attacker_name] - images).cpu())
        else:
            # Raw model
            adv_examples['raw'] = pgd_attack(
                models_dict['raw'], images, labels, eps=eps, steps=actual_steps, device=device
            )
            perturbations['raw'].append((adv_examples['raw'] - images).cpu())

            # One-hot model
            adv_onehot_encoded = lspga_torch(
                images, models_dict['one_hot'], eps=eps, steps=actual_steps,
                thermometer=False, device=device
            )
            adv_examples['one_hot_encoded'] = adv_onehot_encoded
            adv_examples['one_hot'] = decode_onehot_to_raw(adv_onehot_encoded)
            perturbations['one_hot'].append((adv_examples['one_hot'] - images).cpu())

            # Thermometer model
            adv_thermo_encoded = lspga_torch(
                images, models_dict['thermometer'], eps=eps, steps=actual_steps,
                thermometer=True, device=device
            )
            adv_examples['thermometer_encoded'] = adv_thermo_encoded
            adv_examples['thermometer'] = decode_thermometer_to_raw(adv_thermo_encoded)
            perturbations['thermometer'].append((adv_examples['thermometer'] - images).cpu())

            # Stochastic thermometer model
            adv_stoch_encoded = lspga_torch(
                images, models_dict['stochastic'], eps=eps, steps=actual_steps,
                thermometer=True, device=device
            )
            B, CL, H, W = adv_stoch_encoded.shape
            C, L = 1, 16
            idx = torch.rand(B, C, H, W, L, device=device).argsort(dim=-1)
            adv_stoch_scrambled = torch.gather(
                adv_stoch_encoded.reshape(B, C, L, H, W).permute(0, 1, 3, 4, 2),
                dim=-1, index=idx
            ).permute(0, 1, 4, 2, 3).reshape(B, CL, H, W)

            adv_examples['stochastic_encoded'] = adv_stoch_scrambled
            adv_examples['stochastic'] = decode_thermometer_to_raw(adv_stoch_encoded)
            perturbations['stochastic'].append((adv_examples['stochastic'] - images).cpu())

            # Bit flip thermometer model
            adv_bitflip_encoded = lspga_torch(
                images, models_dict['bit_flip'], eps=eps, steps=actual_steps,
                thermometer=True, device=device
            )
            B, CL, H, W = adv_bitflip_encoded.shape
            C, L = 1, 16
            x = adv_bitflip_encoded.reshape(B, C, L, H, W).permute(0, 1, 3, 4, 2)
            flip_mask = (torch.rand(B, C, H, W, 1, device=device) < 0.5).float()
            x = flip_mask * (1 - x) + (1 - flip_mask) * x
            adv_bitflip_scrambled = x.permute(0, 1, 4, 2, 3).reshape(B, CL, H, W)

            adv_examples['bit_flip_encoded'] = adv_bitflip_scrambled
            adv_examples['bit_flip'] = decode_thermometer_to_raw(adv_bitflip_encoded)
            perturbations['bit_flip'].append((adv_examples['bit_flip'] - images).cpu())

        # Test each defender against each attacker
        with torch.no_grad():
            for attacker in models_dict.keys():
                # Raw model
                pred = models_dict['raw'](adv_examples[attacker]).argmax(1)
                correct = (pred == labels)
                accuracy_matrix['raw'][attacker] += correct.sum().item()
                success_masks['raw'][attacker].append((~correct).cpu().numpy())

                # One-hot model
                if attack_type != 'random' and attacker == 'one_hot':
                    adv_input = adv_examples['one_hot_encoded']
                else:
                    adv_input = torch.stack([OneHotEncoding(levels=16)(img) 
                                           for img in adv_examples[attacker]]).to(device)
                pred = models_dict['one_hot'](adv_input).argmax(1)
                correct = (pred == labels)
                accuracy_matrix['one_hot'][attacker] += correct.sum().item()
                success_masks['one_hot'][attacker].append((~correct).cpu().numpy())

                # Thermometer model
                if attack_type != 'random' and attacker == 'thermometer':
                    adv_input = adv_examples['thermometer_encoded']
                else:
                    adv_input = torch.stack([ThermometerEncoding(levels=16)(img) 
                                           for img in adv_examples[attacker]]).to(device)
                pred = models_dict['thermometer'](adv_input).argmax(1)
                correct = (pred == labels)
                accuracy_matrix['thermometer'][attacker] += correct.sum().item()
                success_masks['thermometer'][attacker].append((~correct).cpu().numpy())

                # Stochastic model
                if attack_type != 'random' and attacker == 'stochastic':
                    adv_input = adv_examples['stochastic_encoded']
                else:
                    adv_input = torch.stack([StochasticThermometerEncoding(levels=16)(img) 
                                           for img in adv_examples[attacker]]).to(device)
                pred = models_dict['stochastic'](adv_input).argmax(1)
                correct = (pred == labels)
                accuracy_matrix['stochastic'][attacker] += correct.sum().item()
                success_masks['stochastic'][attacker].append((~correct).cpu().numpy())

                # Bit flip model
                if attack_type != 'random' and attacker == 'bit_flip':
                    adv_input = adv_examples['bit_flip_encoded']
                else:
                    adv_input = torch.stack([BitFlipThermometerEncoding(levels=16)(img) 
                                           for img in adv_examples[attacker]]).to(device)
                pred = models_dict['bit_flip'](adv_input).argmax(1)
                correct = (pred == labels)
                accuracy_matrix['bit_flip'][attacker] += correct.sum().item()
                success_masks['bit_flip'][attacker].append((~correct).cpu().numpy())

    # Normalize accuracies
    for defender in accuracy_matrix:
        for attacker in accuracy_matrix[defender]:
            accuracy_matrix[defender][attacker] /= total_samples

    # Concatenate perturbations and success masks
    for name in perturbations:
        perturbations[name] = torch.cat(perturbations[name], dim=0)

    for defender in success_masks:
        for attacker in success_masks[defender]:
            success_masks[defender][attacker] = np.concatenate(success_masks[defender][attacker])

    return accuracy_matrix, perturbations, success_masks


# ============================================================================
# SIMILARITY COMPUTATIONS
# ============================================================================

def compute_perturbation_cosine_similarities(perturbations):
    """Compute cosine similarity between perturbation directions from different models."""
    model_names = list(perturbations.keys())
    similarity_matrix = {m1: {m2: 0.0 for m2 in model_names} for m1 in model_names}

    flat_perts = {}
    for name, pert in perturbations.items():
        N = pert.shape[0]
        flat_perts[name] = pert.reshape(N, -1)

    for m1 in model_names:
        for m2 in model_names:
            pert1 = flat_perts[m1]
            pert2 = flat_perts[m2]

            dot_products = (pert1 * pert2).sum(dim=1)
            norms1 = torch.norm(pert1, dim=1) + 1e-8
            norms2 = torch.norm(pert2, dim=1) + 1e-8

            cosine_sims = dot_products / (norms1 * norms2)
            similarity_matrix[m1][m2] = cosine_sims.mean().item()

    return similarity_matrix


def compute_conditional_cosine_similarities(perturbations, success_masks):
    """Compute cosine similarities separately for successful and unsuccessful attacks."""
    model_names = list(perturbations.keys())

    successful_sims = {
        defender: {a1: {a2: None for a2 in model_names} for a1 in model_names}
        for defender in model_names
    }

    failed_sims = {
        defender: {a1: {a2: None for a2 in model_names} for a1 in model_names}
        for defender in model_names
    }

    counts = {
        defender: {attacker: (0, 0) for attacker in model_names}
        for defender in model_names
    }

    flat_perts = {}
    for name, pert in perturbations.items():
        N = pert.shape[0]
        flat_perts[name] = pert.reshape(N, -1)

    for defender in model_names:
        for attacker1 in model_names:
            mask_success = success_masks[defender][attacker1]
            mask_failed = ~mask_success

            n_success = mask_success.sum()
            n_failed = mask_failed.sum()
            counts[defender][attacker1] = (int(n_success), int(n_failed))

            for attacker2 in model_names:
                pert1 = flat_perts[attacker1]
                pert2 = flat_perts[attacker2]

                dot_products = (pert1 * pert2).sum(dim=1)
                norms1 = torch.norm(pert1, dim=1) + 1e-8
                norms2 = torch.norm(pert2, dim=1) + 1e-8
                cosine_sims = (dot_products / (norms1 * norms2)).numpy()

                if n_success > 0:
                    successful_sims[defender][attacker1][attacker2] = cosine_sims[mask_success].mean()

                if n_failed > 0:
                    failed_sims[defender][attacker1][attacker2] = cosine_sims[mask_failed].mean()

    return successful_sims, failed_sims, counts


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_cross_model_results(accuracy_matrix, similarity_matrix, title_suffix=''):
    """
    Visualize the cross-model evaluation results.
    """
    model_names = list(accuracy_matrix.keys())
    
    # Create accuracy matrix for heatmap
    acc_array = np.zeros((len(model_names), len(model_names)))
    for i, defender in enumerate(model_names):
        for j, attacker in enumerate(model_names):
            acc_array[i, j] = accuracy_matrix[defender][attacker]
    
    # Create similarity matrix for heatmap
    sim_array = np.zeros((len(model_names), len(model_names)))
    for i, m1 in enumerate(model_names):
        for j, m2 in enumerate(model_names):
            sim_array[i, j] = similarity_matrix[m1][m2]
    
    # Plot both heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Accuracy heatmap
    sns.heatmap(acc_array, annot=True, fmt='.3f', cmap='RdYlGn', 
                xticklabels=model_names, yticklabels=model_names,
                ax=ax1, cbar_kws={'label': 'Accuracy'},
                vmin=0, vmax=1)
    ax1.set_title(f'Cross-Model Adversarial Robustness\n(Defender vs Attacker) {title_suffix}', fontsize=14)
    ax1.set_xlabel('Attacker Model', fontsize=12)
    ax1.set_ylabel('Defender Model', fontsize=12)
    
    # Similarity heatmap
    sns.heatmap(sim_array, annot=True, fmt='.3f', cmap='coolwarm', 
                xticklabels=model_names, yticklabels=model_names,
                ax=ax2, cbar_kws={'label': 'Cosine Similarity'},
                vmin=-1, vmax=1, center=0)
    ax2.set_title(f'Perturbation Direction Similarity {title_suffix}', fontsize=14)
    ax2.set_xlabel('Model 1', fontsize=12)
    ax2.set_ylabel('Model 2', fontsize=12)
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed results
    print("\n" + "="*80)
    print(f"CROSS-MODEL ADVERSARIAL EVALUATION RESULTS {title_suffix}")
    print("="*80)
    print("\nAccuracy Matrix (rows=defender, cols=attacker):")
    print(f"{'Defender':<15}", end="")
    for attacker in model_names:
        print(f"{attacker:<12}", end="")
    print()
    print("-" * 80)
    
    for defender in model_names:
        print(f"{defender:<15}", end="")
        for attacker in model_names:
            acc = accuracy_matrix[defender][attacker]
            print(f"{acc:.4f}      ", end="")
        print()
    
    print("\n" + "="*80)
    print(f"PERTURBATION COSINE SIMILARITY MATRIX {title_suffix}")
    print("="*80)
    print(f"{'Model 1':<15}", end="")
    for m2 in model_names:
        print(f"{m2:<12}", end="")
    print()
    print("-" * 80)
    
    for m1 in model_names:
        print(f"{m1:<15}", end="")
        for m2 in model_names:
            sim = similarity_matrix[m1][m2]
            print(f"{sim:.4f}      ", end="")
        print()
    
    # Compute transferability metrics
    print("\n" + "="*80)
    print("TRANSFERABILITY ANALYSIS")
    print("="*80)
    
    for attacker in model_names:
        other_defenders = [d for d in model_names if d != attacker]
        avg_transfer = np.mean([accuracy_matrix[d][attacker] for d in other_defenders])
        print(f"{attacker:<15}: Avg accuracy on other models = {avg_transfer:.4f}")


def visualize_overall_conditional_similarities(perturbations, success_masks, title_suffix=''):
    """
    Visualize cosine similarity between pairs of attacker perturbations,
    separated by whether attacks were successful or failed against each defender.
    
    Creates two heatmaps (attackers x attackers), one for each condition:
    - Successful: average cosine similarity computed only over examples where attacks succeeded
    - Failed: average cosine similarity computed only over examples where attacks failed
    
    Args:
        perturbations: dict mapping model_name -> [N, C, H, W] tensor of perturbations
        success_masks: dict[defender][attacker] -> [N] boolean array (True = attack succeeded)
        title_suffix: suffix for plot title
    """
    model_names = list(perturbations.keys())
    n_models = len(model_names)
    
    # Flatten perturbations to [N, D]
    flat_perts = {}
    for name, pert in perturbations.items():
        N = pert.shape[0]
        flat_perts[name] = pert.reshape(N, -1)  # [N, C*H*W]
    
    # We'll create separate heatmaps for each defender
    # But let's start with one aggregate across all defenders
    
    # For each defender, create success/failed similarity matrices
    all_success_matrices = []
    all_failed_matrices = []
    
    for defender in model_names:
        success_sim = np.zeros((n_models, n_models))
        failed_sim = np.zeros((n_models, n_models))
        
        for i, attacker1 in enumerate(model_names):
            for j, attacker2 in enumerate(model_names):
                pert1 = flat_perts[attacker1]  # [N, D]
                pert2 = flat_perts[attacker2]  # [N, D]
                
                # Compute cosine similarity per sample
                dot_products = (pert1 * pert2).sum(dim=1)  # [N]
                norms1 = torch.norm(pert1, dim=1) + 1e-8  # [N]
                norms2 = torch.norm(pert2, dim=1) + 1e-8  # [N]
                cosine_sims = (dot_products / (norms1 * norms2)).numpy()  # [N]
                
                # Get success mask for attacker1 against this defender
                mask_success = success_masks[defender][attacker1]
                mask_failed = ~mask_success
                
                # Average over successful/failed examples
                if mask_success.sum() > 0:
                    success_sim[i, j] = cosine_sims[mask_success].mean()
                else:
                    success_sim[i, j] = np.nan
                
                if mask_failed.sum() > 0:
                    failed_sim[i, j] = cosine_sims[mask_failed].mean()
                else:
                    failed_sim[i, j] = np.nan
        
        all_success_matrices.append(success_sim)
        all_failed_matrices.append(failed_sim)
    
    # Average across all defenders (ignoring NaNs)
    avg_success = np.nanmean(all_success_matrices, axis=0)
    avg_failed = np.nanmean(all_failed_matrices, axis=0)
    
    # Create side-by-side heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Successful attacks
    sns.heatmap(avg_success, annot=True, fmt='.3f', cmap='coolwarm',
                xticklabels=model_names, yticklabels=model_names,
                ax=ax1, cbar_kws={'label': 'Avg Cosine Similarity'},
                vmin=-1, vmax=1, center=0, mask=np.isnan(avg_success))
    ax1.set_title(f'Successful Attacks\n(Averaged over all defenders) {title_suffix}', fontsize=14)
    ax1.set_xlabel('Attacker 2', fontsize=12)
    ax1.set_ylabel('Attacker 1', fontsize=12)
    
    # Failed attacks
    sns.heatmap(avg_failed, annot=True, fmt='.3f', cmap='coolwarm',
                xticklabels=model_names, yticklabels=model_names,
                ax=ax2, cbar_kws={'label': 'Avg Cosine Similarity'},
                vmin=-1, vmax=1, center=0, mask=np.isnan(avg_failed))
    ax2.set_title(f'Failed Attacks\n(Averaged over all defenders) {title_suffix}', fontsize=14)
    ax2.set_xlabel('Attacker 2', fontsize=12)
    ax2.set_ylabel('Attacker 1', fontsize=12)
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics per defender
    print(f"\nAttack Success Rates per Defender {title_suffix}:")
    print("-" * 80)
    print(f"{'Defender':<15}", end="")
    for attacker in model_names:
        print(f"{attacker:<12}", end="")
    print()
    print("-" * 80)
    
    for defender in model_names:
        print(f"{defender:<15}", end="")
        for attacker in model_names:
            mask = success_masks[defender][attacker]
            n_success = mask.sum()
            n_total = len(mask)
            pct = n_success / n_total * 100 if n_total > 0 else 0
            print(f"{pct:>5.1f}%      ", end="")
        print()


def compare_population_structures(
    model,
    train_loader,
    test_loader,
    fitness_func,
    genotype_length=12,
    population_size=30,
    max_new_genotypes=200,
    mutation_rate=0.1,
    sexual_reproduction_rate=0.2,
    device='cuda'
):
    """
    Compare different population structures by running Moran GA with each.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        test_loader: Test data loader
        fitness_func: Fitness evaluation function
        genotype_length: Number of transformations
        population_size: Population size (adjusted for each structure)
        max_new_genotypes: Stop after discovering this many new genotypes
        mutation_rate: Mutation rate
        sexual_reproduction_rate: Sexual reproduction rate
        device: 'cuda' or 'cpu'
    
    Returns:
        Dictionary with results for each structure
    """
    
    structures = {
        'complete': {'name': 'Complete (Well-Mixed)', 'color': 'blue'},
        'ring': {'name': 'Ring', 'color': 'green'},
        'lattice': {'name': '2D Lattice', 'color': 'red'},
        'star': {'name': 'Star', 'color': 'purple'},
        'island': {'name': 'Island (5 Subpopulations)', 'color': 'orange'}
    }
    
    results = {}
    
    print("=" * 80)
    print("COMPARING POPULATION STRUCTURES")
    print("=" * 80)
    print(f"\nParameters:")
    print(f"  Population size: {population_size}")
    print(f"  Max new genotypes: {max_new_genotypes}")
    print(f"  Mutation rate: {mutation_rate}")
    print(f"  Sexual reproduction rate: {sexual_reproduction_rate}")
    print()
    
    for structure_key, structure_info in structures.items():
        print(f"\n{'=' * 80}")
        print(f"Running: {structure_info['name']}")
        print(f"{'=' * 80}")
        
        # Adjust population size for lattice
        if structure_key == 'lattice':
            side = int(np.sqrt(population_size))
            actual_pop_size = side * side
            lattice_shape = (side, side)
        else:
            actual_pop_size = population_size
            lattice_shape = None
        
        # Create GA instance
        ga = MoranGeneticAlgorithm(
            genotype_length=genotype_length,
            population_size=actual_pop_size,
            mutation_rate=mutation_rate,
            sexual_reproduction_rate=sexual_reproduction_rate,
            num_generations=10000,  # Set high, will stop at max_new_genotypes
            structure=structure_key,
            lattice_shape=lattice_shape,
            fitness_evaluation_func=fitness_func,
            train_test_split=0.8,
            device=device,
            verbose=True,
            max_new_genotypes=max_new_genotypes
        )
        
        # Set up data
        ga.set_fitness_data(train_loader, test_loader, model)
        
        # Run
        result = ga.run()
        
        # Store results
        results[structure_key] = {
            'result': result,
            'name': structure_info['name'],
            'color': structure_info['color'],
            'ga': ga
        }
        
        print(f"\n{structure_info['name']} Results:")
        print(f"  Generations: {result['total_generations']}")
        print(f"  New genotypes: {result['new_genotypes_discovered']}")
        print(f"  Best fitness: {result['best_fitness']:.2f}%")
    
    return results


def plot_structure_comparison(results, save_path='structure_comparison.png'):
    """
    Plot max fitness vs generation for each structure.
    
    Args:
        results: Results dictionary from compare_population_structures
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Max fitness over time (generations)
    ax1 = axes[0, 0]
    for structure_key, data in results.items():
        stats = data['result']['generation_stats']
        generations = [s['generation'] for s in stats]
        max_fitness = [s['max_fitness'] for s in stats]
        ax1.plot(generations, max_fitness, 'o-', label=data['name'], 
                color=data['color'], linewidth=2, markersize=4)
    
    ax1.set_xlabel('Generation', fontsize=12)
    ax1.set_ylabel('Max Fitness (%)', fontsize=12)
    ax1.set_title('Max Fitness vs Generation', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Max fitness vs total genotypes evaluated
    ax2 = axes[0, 1]
    for structure_key, data in results.items():
        stats = data['result']['generation_stats']
        total_genotypes = [s['total_genotypes_evaluated'] for s in stats]
        max_fitness = [s['max_fitness'] for s in stats]
        ax2.plot(total_genotypes, max_fitness, 'o-', label=data['name'],
                color=data['color'], linewidth=2, markersize=4)
    
    ax2.set_xlabel('Total Genotypes Evaluated', fontsize=12)
    ax2.set_ylabel('Max Fitness (%)', fontsize=12)
    ax2.set_title('Max Fitness vs Genotypes Evaluated', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Mean fitness over time
    ax3 = axes[1, 0]
    for structure_key, data in results.items():
        stats = data['result']['generation_stats']
        generations = [s['generation'] for s in stats]
        mean_fitness = [s['mean_fitness'] for s in stats]
        ax3.plot(generations, mean_fitness, 'o-', label=data['name'],
                color=data['color'], linewidth=2, markersize=4)
    
    ax3.set_xlabel('Generation', fontsize=12)
    ax3.set_ylabel('Mean Fitness (%)', fontsize=12)
    ax3.set_title('Mean Fitness vs Generation', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Final comparison bar chart
    ax4 = axes[1, 1]
    structure_names = [data['name'] for data in results.values()]
    final_fitness = [data['result']['best_fitness'] for data in results.values()]
    colors = [data['color'] for data in results.values()]
    
    bars = ax4.bar(range(len(structure_names)), final_fitness, color=colors, 
                   edgecolor='black', linewidth=1.5)
    ax4.set_xticks(range(len(structure_names)))
    ax4.set_xticklabels(structure_names, rotation=45, ha='right')
    ax4.set_ylabel('Best Fitness (%)', fontsize=12)
    ax4.set_title('Final Best Fitness by Structure', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, final_fitness):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nComparison plot saved to: {save_path}")
    plt.show()
    
    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Structure':<30} {'Generations':<15} {'Best Fitness':<15} {'New Genotypes'}")
    print("-" * 80)
    for structure_key, data in results.items():
        result = data['result']
        print(f"{data['name']:<30} {result['total_generations']:<15} "
              f"{result['best_fitness']:<15.2f} {result['new_genotypes_discovered']}")
    print("=" * 80)