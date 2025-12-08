"""
Integration script for Moran Genetic Algorithm with Adversarial Defense Framework

This script integrates the death-birth Moran process with adversarial defense
using Expectation over Transformation (EoT) attacks.

KEY FEATURES:
- Uses pgd_attack_with_transforms() for EoT attacks (from main__1_.py)
- Each PGD step applies a random transformation before computing gradient
- Makes adversarial examples robust to the defense transformations
- Evaluates fitness as accuracy under EoT-based adversarial attack

TRANSFORMATION CLASSES:
All transformation classes are imported from main__1_.py:
- GaussianNoise: Adds Gaussian noise with specified std
- UniformNoise: Adds uniform noise with specified alpha
- SaltNoise: Adds bright pixels with specified probability
- PepperNoise: Adds dark pixels with specified probability  
- GammaAdjust: Applies random gamma adjustment in specified range

DEFAULT PARAMETERS (matching main__1_.py):
- pgd_epsilon: 0.151
- pgd_alpha: 0.005
- pgd_steps: 7
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
import numpy as np
from typing import List, Dict
import matplotlib.pyplot as plt

from moran_genetic_algorithm import MoranGeneticAlgorithm, Individual


# ============================================================================
# TRANSFORMATION CLASSES (from main__1_.py)
# ============================================================================

class GaussianNoise:
    """Add Gaussian noise to images"""
    def __init__(self, std=0.1):
        self.std = std

    def __call__(self, x):
        noise = torch.randn_like(x) * self.std
        return torch.clamp(x + noise, 0, 1)


class UniformNoise:
    """Add uniform noise to images"""
    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def __call__(self, x):
        noise = torch.empty_like(x).uniform_(-self.alpha, self.alpha)
        return torch.clamp(x + noise, 0, 1)


class SaltNoise:
    """Add salt noise (bright pixels) to images"""
    def __init__(self, prob=0.05):
        self.prob = prob

    def __call__(self, x):
        mask = (torch.rand_like(x) < self.prob).float()
        return torch.clamp(x + mask, 0, 1)


class PepperNoise:
    """Add pepper noise (dark pixels) to images"""
    def __init__(self, prob=0.05):
        self.prob = prob

    def __call__(self, x):
        mask = (torch.rand_like(x) < self.prob).float()
        return torch.clamp(x - mask, 0, 1)


class GammaAdjust:
    """Apply random gamma adjustment to images"""
    def __init__(self, gamma_range=(0.5, 1.5)):
        self.gamma_range = gamma_range

    def __call__(self, x):
        gamma = torch.empty(1).uniform_(*self.gamma_range).item()
        return torch.clamp(x ** gamma, 0, 1)


class GaussianBlur:
    """Apply Gaussian blur"""
    def __init__(self, kernel_size=5, sigma=1.5):
        self.kernel_size = kernel_size
        self.sigma = sigma

    def __call__(self, x):
        padding = self.kernel_size // 2
        x_padded = F.pad(x, [padding]*4, mode='reflect')
        x_blurred = F.avg_pool2d(x_padded, kernel_size=self.kernel_size, stride=1)
        return x_blurred


class RandomRotation:
    """Random rotation"""
    def __init__(self, max_angle=15):
        self.max_angle = max_angle

    def __call__(self, x):
        angle = torch.empty(1).uniform_(-self.max_angle, self.max_angle).item()
        from torchvision.transforms import functional as TF
        return TF.rotate(x, angle)


class RandomTranslation:
    """Random translation"""
    def __init__(self, max_translation=0.1):
        self.max_translation = max_translation

    def __call__(self, x):
        if x.dim() == 4:  # Batch: [B, C, H, W]
            _, _, h, w = x.shape
        else:  # Single: [C, H, W]
            _, h, w = x.shape
        tx = int(torch.empty(1).uniform_(-self.max_translation, self.max_translation).item() * w)
        ty = int(torch.empty(1).uniform_(-self.max_translation, self.max_translation).item() * h)
        x_translated = torch.roll(x, shifts=(ty, tx), dims=(-2, -1))
        return x_translated


class RandomErase:
    """Random erasing"""
    def __init__(self, prob=0.5, scale=(0.02, 0.1)):
        self.prob = prob
        self.scale = scale

    def __call__(self, x):
        if torch.rand(1).item() > self.prob:
            return x
        if x.dim() == 4:  # Batch: [B, C, H, W]
            _, _, h, w = x.shape
        else:  # Single: [C, H, W]
            _, h, w = x.shape
        area = h * w
        erase_area = torch.empty(1).uniform_(*self.scale).item() * area
        aspect_ratio = torch.empty(1).uniform_(0.3, 3.3).item()
        erase_h = int(np.sqrt(erase_area * aspect_ratio))
        erase_w = int(np.sqrt(erase_area / aspect_ratio))
        if erase_h < h and erase_w < w:
            top = torch.randint(0, h - erase_h + 1, (1,)).item()
            left = torch.randint(0, w - erase_w + 1, (1,)).item()
            x_erased = x.clone()
            if x.dim() == 4:
                x_erased[:, :, top:top+erase_h, left:left+erase_w] = 0
            else:
                x_erased[:, top:top+erase_h, left:left+erase_w] = 0
            return x_erased
        return x


class BrightnessAdjust:
    """Adjust brightness"""
    def __init__(self, factor_range=(0.5, 1.5)):
        self.factor_range = factor_range

    def __call__(self, x):
        factor = torch.empty(1).uniform_(*self.factor_range).item()
        return torch.clamp(x * factor, 0, 1)


class ContrastAdjust:
    """Adjust contrast"""
    def __init__(self, factor_range=(0.5, 1.5)):
        self.factor_range = factor_range

    def __call__(self, x):
        factor = torch.empty(1).uniform_(*self.factor_range).item()
        mean = x.mean()
        return torch.clamp((x - mean) * factor + mean, 0, 1)


class SharpnessAdjust:
    """Adjust sharpness"""
    def __init__(self, factor_range=(0.5, 2.0)):
        self.factor_range = factor_range

    def __call__(self, x):
        factor = torch.empty(1).uniform_(*self.factor_range).item()
        kernel = torch.tensor([[-1, -1, -1],
                               [-1,  9, -1],
                               [-1, -1, -1]], dtype=x.dtype).view(1, 1, 3, 3) / 9.0
        kernel = kernel.to(x.device)
        
        if x.dim() == 4:  # Batch: [B, C, H, W]
            # Expand kernel for each channel
            kernel = kernel.expand(x.shape[1], 1, 3, 3)
            x_padded = F.pad(x, [1, 1, 1, 1], mode='reflect')
            sharpened = F.conv2d(x_padded, kernel, groups=x.shape[1])
        else:  # Single: [C, H, W]
            kernel = kernel.expand(x.shape[0], 1, 3, 3)
            x_padded = F.pad(x, [1, 1, 1, 1], mode='reflect')
            sharpened = F.conv2d(x_padded.unsqueeze(0), kernel, groups=x.shape[0]).squeeze(0)
        
        return torch.clamp(x + factor * (sharpened - x), 0, 1)


# ============================================================================
# EoT ATTACK (from main__1_.py)
# ============================================================================

def pgd_attack_with_transforms(model, images, labels, transforms_list,
                               epsilon=0.3, alpha=0.01, num_steps=40, device='cuda'):
    """
    PGD attack with Expectation over Transformation (EoT).
    
    During each PGD step, applies a random transformation from the list
    before computing the gradient. This makes the adversarial example
    robust to the transformations.
    
    Args:
        model: target model
        images: input images
        labels: true labels
        transforms_list: list of transformation functions
        epsilon: maximum perturbation norm
        alpha: step size
        num_steps: number of PGD iterations
        device: cuda or cpu
        
    Returns:
        adversarial examples
    """
    images = images.clone().detach().to(device)
    labels = labels.clone().detach().to(device)
    
    # Initialize perturbation with random noise
    delta = torch.zeros_like(images).uniform_(-epsilon, epsilon)
    delta.data = torch.clamp(images + delta, 0, 1) - images
    delta.requires_grad = True
    
    criterion = nn.CrossEntropyLoss()
    
    for step in range(num_steps):
        # Apply random transformation (EoT)
        if len(transforms_list) > 0:
            # Clone to avoid in-place operations
            transformed = images + delta
            idx = torch.randint(0, len(transforms_list), (1,)).item()
            transformed = transforms_list[idx](transformed)
        else:
            transformed = images + delta
        
        # Forward pass
        outputs = model(transformed)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Update perturbation
        grad = delta.grad.detach()
        delta.data = delta + alpha * grad.sign()
        
        # Project to epsilon ball
        delta.data = torch.clamp(delta, -epsilon, epsilon)
        
        # Ensure valid image range
        delta.data = torch.clamp(images + delta, 0, 1) - images
        
        # Zero gradients
        delta.grad.zero_()
    
    return images + delta.detach()


# ============================================================================
# FITNESS EVALUATOR
# ============================================================================

class AdversarialFitnessEvaluator:
    """
    Evaluates the fitness of transformation combinations by measuring
    adversarial robustness using EoT attacks.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        pgd_epsilon: float = 0.151,
        pgd_alpha: float = 0.005,
        pgd_steps: int = 7,
        transformation_classes: List = None
    ):
        """
        Initialize the fitness evaluator.
        
        Args:
            model: Neural network to evaluate
            device: 'cuda' or 'cpu'
            pgd_epsilon: Maximum perturbation for PGD attack
            pgd_alpha: Step size for PGD attack
            pgd_steps: Number of PGD iterations
            transformation_classes: List of transformation class instances
        """
        self.model = model
        self.device = device
        self.pgd_epsilon = pgd_epsilon
        self.pgd_alpha = pgd_alpha
        self.pgd_steps = pgd_steps
        
        # Default transformations if not provided
        if transformation_classes is None:
            self.transformation_classes = [
                GaussianNoise(std=0.1),
                UniformNoise(alpha=0.1),
                SaltNoise(prob=0.025),
                PepperNoise(prob=0.025),
                GammaAdjust(gamma_range=(0.7, 1.3))
            ]
        else:
            self.transformation_classes = transformation_classes
        
        # Ensure model is in eval mode and on correct device
        self.model.eval()
        self.model.to(device)
    
    def evaluate_fitness(
        self, 
        genotype: np.ndarray, 
        data_loader: DataLoader,
        model: nn.Module,
        device: str
    ) -> float:
        """
        Evaluate fitness of a genotype using EoT attack.
        
        This function evaluates the adversarial accuracy when using the
        transformations specified by the genotype. It:
        1. Generates adversarial examples using PGD with EoT
        2. Applies random transformations to adversarial examples
        3. Measures accuracy on transformed adversarial examples
        
        Args:
            genotype: Binary array of active transformations
            data_loader: DataLoader with evaluation data
            model: Model to evaluate (passed by GA but we use self.model)
            device: Device (passed by GA but we use self.device)
            
        Returns:
            Fitness value (adversarial accuracy percentage)
        """
        # Select active transforms based on genotype
        active_transforms = [
            t for i, t in enumerate(self.transformation_classes) 
            if genotype[i] == 1
        ]
        
        self.model.eval()
        pgd_correct = 0
        total = 0
        
        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            batch_size = images.size(0)
            
            # Generate adversarial examples using PGD with EoT
            adv_images = pgd_attack_with_transforms(
                self.model, images, labels, active_transforms,
                epsilon=self.pgd_epsilon, alpha=self.pgd_alpha,
                num_steps=self.pgd_steps, device=self.device
            )
            
            # Test on adversarial examples (with random transforms)
            with torch.no_grad():
                if len(active_transforms) > 0:
                    # Apply random transformation to adversarial examples
                    transformed_adv = torch.stack([
                        active_transforms[torch.randint(0, len(active_transforms), (1,)).item()](img)
                        for img in adv_images
                    ])
                else:
                    transformed_adv = adv_images
                
                outputs_adv = self.model(transformed_adv)
                _, predicted_adv = outputs_adv.max(1)
                pgd_correct += predicted_adv.eq(labels).sum().item()
            
            total += batch_size
        
        pgd_acc = 100. * pgd_correct / total
        return pgd_acc


# Transformation classes are now defined above with the EoT attack


def run_moran_ga_search(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    transformation_names: List[str] = None,
    transformation_classes: List = None,
    population_size: int = 20,
    num_generations: int = 100,
    mutation_rate: float = 0.1,
    sexual_reproduction_rate: float = 0.2,
    structure: str = 'ring',
    device: str = 'cuda',
    pgd_epsilon: float = 0.151,
    pgd_alpha: float = 0.005,
    pgd_steps: int = 7
) -> Dict:
    """
    Run the Moran genetic algorithm to search for optimal transformations.
    
    Args:
        model: Neural network to defend
        train_loader: Training data loader
        test_loader: Test data loader
        transformation_names: Names of transformations
        transformation_classes: List of transformation class instances
        population_size: Number of individuals in population
        num_generations: Number of death-birth events
        mutation_rate: Probability of mutation
        sexual_reproduction_rate: Probability of sexual reproduction
        structure: Population structure ('ring', 'lattice', 'star', 'complete')
        device: 'cuda' or 'cpu'
        pgd_epsilon: Maximum perturbation for PGD attack
        pgd_alpha: Step size for PGD attack
        pgd_steps: Number of PGD iterations
        
    Returns:
        Dictionary with results
    """
    
    print("=" * 80)
    print("MORAN GENETIC ALGORITHM FOR ADVERSARIAL DEFENSE OPTIMIZATION")
    print("Using Expectation over Transformation (EoT) Attack")
    print("=" * 80)
    
    # Use default transformations if not provided
    if transformation_classes is None:
        transformation_classes = [
            GaussianNoise(std=0.1),
            UniformNoise(alpha=0.1),
            SaltNoise(prob=0.025),
            PepperNoise(prob=0.025),
            GammaAdjust(gamma_range=(0.7, 1.3))
        ]
    
    if transformation_names is None:
        transformation_names = ['Gaussian', 'Uniform', 'Salt', 'Pepper', 'Gamma']
    
    print(f"\nTransformations available:")
    for i, name in enumerate(transformation_names):
        print(f"  [{i}] {name}")
    
    print(f"\nEoT Attack Parameters:")
    print(f"  Epsilon: {pgd_epsilon}")
    print(f"  Alpha (step size): {pgd_alpha}")
    print(f"  PGD Steps: {pgd_steps}")
    
    # Create fitness evaluator with EoT attack
    fitness_evaluator = AdversarialFitnessEvaluator(
        model=model,
        device=device,
        pgd_epsilon=pgd_epsilon,
        pgd_alpha=pgd_alpha,
        pgd_steps=pgd_steps,
        transformation_classes=transformation_classes
    )
    
    # Create genetic algorithm
    ga = MoranGeneticAlgorithm(
        genotype_length=len(transformation_classes),
        population_size=population_size,
        mutation_rate=mutation_rate,
        sexual_reproduction_rate=sexual_reproduction_rate,
        num_generations=num_generations,
        structure=structure,
        fitness_evaluation_func=fitness_evaluator.evaluate_fitness,
        train_test_split=0.8,
        device=device,
        verbose=True
    )
    
    # Set up data for fitness evaluation
    ga.set_fitness_data(train_loader, test_loader, model)
    
    # Run the search
    print(f"\nStarting evolutionary search...")
    results = ga.run()
    
    # Analyze results
    print("\n" + "=" * 80)
    print("SEARCH RESULTS")
    print("=" * 80)
    
    best_genotype = results['best_genotype']
    best_fitness = results['best_fitness']
    
    print(f"\nBest transformation combination found:")
    print(f"  Fitness (Adversarial Accuracy with EoT): {best_fitness:.2f}%")
    print(f"  Genotype: {best_genotype}")
    print(f"\nActive transformations:")
    active_transforms = [transformation_names[i] for i, bit in enumerate(best_genotype) if bit == 1]
    if active_transforms:
        for transform in active_transforms:
            print(f"    - {transform}")
    else:
        print("    - None (baseline model)")
    
    # Evaluate on holdout set
    print(f"\nEvaluating on hold-out validation set...")
    holdout_loader = DataLoader(
        ga.holdout_dataset,
        batch_size=train_loader.batch_size,
        shuffle=False
    )
    holdout_fitness = fitness_evaluator.evaluate_fitness(
        best_genotype, holdout_loader, model, device
    )
    print(f"  Hold-out adversarial accuracy: {holdout_fitness:.2f}%")
    
    # Evaluate on final test set
    print(f"\nEvaluating on final test set...")
    test_fitness = fitness_evaluator.evaluate_fitness(
        best_genotype, test_loader, model, device
    )
    print(f"  Test adversarial accuracy: {test_fitness:.2f}%")
    
    # Visualize
    ga.visualize_results(results, save_path='moran_ga_adversarial_results.png')
    
    # Additional analysis: compare top genotypes
    print(f"\n" + "=" * 80)
    print("TOP 10 GENOTYPES DISCOVERED")
    print("=" * 80)
    
    sorted_genotypes = sorted(
        ga.fitness_cache.items(),
        key=lambda x: x[1],
        reverse=True
    )[:10]
    
    for rank, (genotype_tuple, fitness) in enumerate(sorted_genotypes, 1):
        genotype = np.array(genotype_tuple)
        active = [transformation_names[i] for i, bit in enumerate(genotype) if bit == 1]
        print(f"\n{rank}. Fitness: {fitness:.2f}%")
        print(f"   Genotype: {genotype}")
        print(f"   Active: {', '.join(active) if active else 'None'}")
    
    results['transformation_names'] = transformation_names
    results['holdout_fitness'] = holdout_fitness
    results['test_fitness'] = test_fitness
    
    return results


def main():
    """Example usage with EoT attack."""
    
    print("Moran GA for Adversarial Defense - Using EoT Attack")
    print("=" * 80)
    print("\nNOTE: This is a demonstration. Replace with your actual model and data.")
    print("\nTo use with your framework:")
    print("  1. Load your trained model")
    print("  2. Load your data loaders")
    print("  3. Optionally define custom transformation classes (or use defaults)")
    print("  4. Call run_moran_ga_search()")
    print("\nExample code:")
    print("""
    # Load your model (example from main__1_.py)
    model = FashionMNISTCNN()
    model.load_state_dict(torch.load('fashion_mnist_best.pth'))
    model.to(device)
    model.eval()
    
    # Load your data
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.FashionMNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.FashionMNIST(
        root='./data', train=False, download=True, transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Define transformations (or use defaults)
    transformation_names = ['Gaussian', 'Uniform', 'Salt', 'Pepper', 'Gamma']
    transformation_classes = [
        GaussianNoise(std=0.1),
        UniformNoise(alpha=0.1),
        SaltNoise(prob=0.025),
        PepperNoise(prob=0.025),
        GammaAdjust(gamma_range=(0.7, 1.3))
    ]
    
    # Run search with EoT attack
    results = run_moran_ga_search(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        transformation_names=transformation_names,
        transformation_classes=transformation_classes,
        population_size=20,
        num_generations=100,
        mutation_rate=0.1,
        sexual_reproduction_rate=0.2,
        structure='ring',
        device='cuda',
        pgd_epsilon=0.151,    # From main__1_.py defaults
        pgd_alpha=0.005,      # From main__1_.py defaults
        pgd_steps=7           # From main__1_.py defaults
    )
    
    # Access results
    print(f"Best genotype: {results['best_genotype']}")
    print(f"Best fitness: {results['best_fitness']:.2f}%")
    print(f"Test accuracy: {results['test_fitness']:.2f}%")
    """)
    
    print("\n" + "=" * 80)
    print("KEY FEATURES:")
    print("  - Uses Expectation over Transformation (EoT) attack")
    print("  - PGD attack with random transformations during gradient computation")
    print("  - Tests adversarial robustness against transformation-aware attacks")
    print("  - Default parameters from main__1_.py for consistency")
    print("=" * 80)


if __name__ == '__main__':
    main()
