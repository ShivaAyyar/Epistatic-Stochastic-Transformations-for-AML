"""
Death-Birth Moran Process Genetic Algorithm for Adversarial Defense Optimization

This implements a spatial genetic algorithm where:
- Cells occupy positions in a population structure
- Each step: randomly select a cell to die, adjacent cells compete to replace it
- Birth probability is proportional to fitness (accuracy under adversarial attack)
- Mutations can flip genotype bits during reproduction
- Sexual reproduction can combine genotypes from two parents
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import copy
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class Individual:
    """Represents an individual in the population with a genotype and fitness."""
    genotype: np.ndarray  # Binary array representing which transformations are active
    fitness: Optional[float] = None  # Accuracy under adversarial attack
    generation_born: int = 0
    
    def __hash__(self):
        return hash(tuple(self.genotype))
    
    def __eq__(self, other):
        return np.array_equal(self.genotype, other.genotype)


class MoranGeneticAlgorithm:
    """
    Death-Birth Moran process for genetic algorithm optimization.
    
    Population structure can be:
    - 'ring': 1D circular lattice
    - 'lattice': 2D toroidal grid
    - 'star': hub-and-spoke structure
    - 'complete': fully connected (well-mixed)
    """
    
    def __init__(
        self,
        genotype_length: int,
        population_size: int = 20,
        mutation_rate: float = 0.1,
        sexual_reproduction_rate: float = 0.2,
        num_generations: int = 100,
        structure: str = 'ring',
        lattice_shape: Optional[Tuple[int, int]] = None,
        fitness_evaluation_func=None,
        train_test_split: float = 0.8,
        device: str = 'cuda',
        verbose: bool = True,
        max_new_genotypes: Optional[int] = None,
        subpopulation_sizes: Optional[List[int]] = None
    ):
        """
        Initialize the Moran genetic algorithm.
        
        Args:
            genotype_length: Length of binary genotype (number of transformations)
            population_size: Number of individuals in population
            mutation_rate: Probability of mutation during reproduction (0-1)
            sexual_reproduction_rate: Probability of sexual reproduction (0-1)
            num_generations: Number of death-birth events to simulate
            structure: Population structure ('ring', 'lattice', 'star', 'complete', 'island')
            lattice_shape: For 'lattice' structure, specify (height, width)
            fitness_evaluation_func: Function to evaluate genotype fitness
            train_test_split: Fraction of data for fitness evaluation vs final testing
            device: 'cuda' or 'cpu'
            verbose: Print progress information
            max_new_genotypes: Stop after discovering this many new genotypes (overrides num_generations)
            subpopulation_sizes: For 'island' structure, list of subpopulation sizes
        """
        self.genotype_length = genotype_length
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.sexual_reproduction_rate = sexual_reproduction_rate
        self.num_generations = num_generations
        self.structure = structure
        self.lattice_shape = lattice_shape
        self.fitness_func = fitness_evaluation_func
        self.train_test_split = train_test_split
        self.device = device
        self.verbose = verbose
        self.max_new_genotypes = max_new_genotypes
        self.subpopulation_sizes = subpopulation_sizes
        
        # Setup population structure
        if structure == 'lattice':
            if lattice_shape is None:
                # Default to square lattice
                side = int(np.sqrt(population_size))
                self.lattice_shape = (side, side)
                self.population_size = side * side
            else:
                self.lattice_shape = lattice_shape
                self.population_size = lattice_shape[0] * lattice_shape[1]
        elif structure == 'island':
            if subpopulation_sizes is None:
                # Default: 5 subpopulations of equal size
                subpop_size = population_size // 6  # 5 outer + 1 central
                self.subpopulation_sizes = [subpop_size] * 5
                self.population_size = subpop_size * 6
            else:
                self.subpopulation_sizes = subpopulation_sizes
                self.population_size = sum(subpopulation_sizes) + 1  # +1 for central node
        
        # Initialize population storage
        self.population: List[Individual] = []
        
        # Track fitness evaluations and genotypes seen
        self.fitness_cache: Dict[tuple, float] = {}
        self.genotypes_seen: List[np.ndarray] = []
        self.generation_stats: List[Dict] = []
        
        # Split data for fitness evaluation
        self.prepare_fitness_data()
        
    def prepare_fitness_data(self):
        """Prepare separate datasets for fitness evaluation and final testing."""
        if self.fitness_func is None:
            print("Warning: No fitness evaluation function provided!")
            return
        
        # This will be set up based on your specific dataset
        # For now, just flag that data should be split
        self.fitness_data_ready = False
        
    def set_fitness_data(self, train_loader, test_loader, model):
        """
        Set the data loaders and model for fitness evaluation.
        
        Args:
            train_loader: DataLoader for training/fitness evaluation
            test_loader: DataLoader for final testing (reserved)
            model: Neural network model to evaluate
        """
        # Split train_loader into fitness evaluation (80%) and hold-out (20%)
        total_samples = len(train_loader.dataset)
        fitness_size = int(total_samples * self.train_test_split)
        holdout_size = total_samples - fitness_size
        
        from torch.utils.data import random_split, DataLoader
        fitness_dataset, self.holdout_dataset = random_split(
            train_loader.dataset, 
            [fitness_size, holdout_size]
        )
        
        self.fitness_loader = DataLoader(
            fitness_dataset, 
            batch_size=train_loader.batch_size,
            shuffle=False
        )
        self.test_loader = test_loader
        self.model = model
        self.fitness_data_ready = True
        
        if self.verbose:
            print(f"Fitness evaluation set: {fitness_size} samples")
            print(f"Hold-out validation set: {holdout_size} samples")
            print(f"Final test set: {len(test_loader.dataset)} samples")
    
    def initialize_population(self, initial_genotypes: Optional[List[np.ndarray]] = None):
        """
        Initialize population with random or specified genotypes.
        
        Args:
            initial_genotypes: Optional list of starting genotypes
        """
        self.population = []
        
        if initial_genotypes is not None:
            # Use provided genotypes
            for i in range(self.population_size):
                genotype = initial_genotypes[i % len(initial_genotypes)].copy()
                self.population.append(Individual(genotype, generation_born=0))
        else:
            # Random initialization - start with diverse population
            for i in range(self.population_size):
                # Random genotype with ~50% bits set
                genotype = np.random.randint(0, 2, size=self.genotype_length)
                self.population.append(Individual(genotype, generation_born=0))
        
        if self.verbose:
            print(f"Initialized population of {self.population_size} individuals")
            print(f"Genotype length: {self.genotype_length}")
    
    def evaluate_fitness(self, individual: Individual, generation: int) -> float:
        """
        Evaluate fitness of an individual (accuracy under adversarial attack).
        Uses caching to avoid redundant evaluations.
        
        Args:
            individual: Individual to evaluate
            generation: Current generation number
            
        Returns:
            Fitness value (adversarial accuracy)
        """
        genotype_tuple = tuple(individual.genotype)
        
        # Check cache first
        if genotype_tuple in self.fitness_cache:
            return self.fitness_cache[genotype_tuple]
        
        # New genotype - evaluate it
        if not self.fitness_data_ready or self.fitness_func is None:
            # Placeholder fitness if data not ready
            fitness = np.random.rand()
        else:
            # Call the fitness evaluation function
            fitness = self.fitness_func(
                individual.genotype,
                self.fitness_loader,
                self.model,
                self.device
            )
        
        # Cache the result
        self.fitness_cache[genotype_tuple] = fitness
        self.genotypes_seen.append(individual.genotype.copy())
        
        if self.verbose and len(self.fitness_cache) % 10 == 0:
            print(f"  Evaluated {len(self.fitness_cache)} unique genotypes "
                  f"(Generation {generation})")
        
        return fitness
    
    def get_neighbors(self, index: int) -> List[int]:
        """
        Get indices of neighboring individuals based on population structure.
        
        Args:
            index: Index of individual in population
            
        Returns:
            List of neighbor indices
        """
        if self.structure == 'complete':
            # All individuals are neighbors (well-mixed)
            return [i for i in range(self.population_size) if i != index]
        
        elif self.structure == 'ring':
            # Circular 1D lattice - 2 neighbors
            left = (index - 1) % self.population_size
            right = (index + 1) % self.population_size
            return [left, right]
        
        elif self.structure == 'lattice':
            # 2D toroidal grid - 8 neighbors (Moore neighborhood)
            height, width = self.lattice_shape
            row = index // width
            col = index % width
            
            neighbors = []
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    new_row = (row + dr) % height
                    new_col = (col + dc) % width
                    neighbors.append(new_row * width + new_col)
            
            return neighbors
        
        elif self.structure == 'star':
            # Hub-and-spoke: index 0 is hub, connected to all
            # Spokes only connected to hub
            if index == 0:
                # Hub connected to all spokes
                return list(range(1, self.population_size))
            else:
                # Spoke only connected to hub
                return [0]
        
        elif self.structure == 'island':
            # Island model: 5 well-mixed subpopulations connected via central node
            # Index 0 is central node
            # Indices 1 to sum(subpopulation_sizes) are distributed among 5 islands
            
            if index == 0:
                # Central node connects to all individuals
                return list(range(1, self.population_size))
            
            # Find which island this individual belongs to
            cumsum = 1  # Start after central node
            for island_idx, size in enumerate(self.subpopulation_sizes):
                if index < cumsum + size:
                    # Individual is in this island
                    # Connect to all in same island + central node
                    island_start = cumsum
                    island_end = cumsum + size
                    neighbors = list(range(island_start, island_end))
                    neighbors.append(0)  # Add central node
                    neighbors.remove(index)  # Remove self
                    return neighbors
                cumsum += size
            
            # Fallback (shouldn't reach here)
            return [0]
        
        else:
            raise ValueError(f"Unknown structure: {self.structure}")
    
    def mutate(self, genotype: np.ndarray) -> np.ndarray:
        """
        Mutate a genotype by flipping 1, 2, or 3 random positions.
        
        Args:
            genotype: Original genotype
            
        Returns:
            Mutated genotype
        """
        mutated = genotype.copy()
        
        # Randomly choose to flip 1, 2, or 3 positions
        num_flips = np.random.choice([1, 2, 3])
        
        # Select random positions to flip
        positions = np.random.choice(
            self.genotype_length, 
            size=min(num_flips, self.genotype_length), 
            replace=False
        )
        
        # Flip the bits
        for pos in positions:
            mutated[pos] = 1 - mutated[pos]
        
        return mutated
    
    def sexual_reproduction(
        self, 
        parent1_genotype: np.ndarray, 
        parent2_genotype: np.ndarray
    ) -> np.ndarray:
        """
        Perform sexual reproduction: offspring gets half from each parent.
        
        Args:
            parent1_genotype: Genotype of first parent
            parent2_genotype: Genotype of second parent
            
        Returns:
            Offspring genotype
        """
        offspring = np.zeros(self.genotype_length, dtype=int)
        
        # Randomly inherit each position from one parent or the other
        for i in range(self.genotype_length):
            if np.random.rand() < 0.5:
                offspring[i] = parent1_genotype[i]
            else:
                offspring[i] = parent2_genotype[i]
        
        return offspring
    
    def death_birth_step(self, generation: int) -> Dict:
        """
        Perform one death-birth step in the Moran process.
        
        1. Randomly select an individual to die (excluding top 25% fittest)
        2. Neighboring individuals compete to replace it (weighted by fitness)
        3. Winner may undergo mutation or sexual reproduction
        
        Args:
            generation: Current generation number
            
        Returns:
            Dictionary with statistics about this step
        """
        # Ensure all individuals have fitness evaluated
        for individual in self.population:
            if individual.fitness is None:
                individual.fitness = self.evaluate_fitness(individual, generation)
        
        # Identify top 25% fittest individuals (protected from death)
        sorted_indices = sorted(
            range(len(self.population)), 
            key=lambda i: self.population[i].fitness, 
            reverse=True
        )
        num_protected = max(1, len(self.population) // 4)  # At least 1 protected
        protected_indices = set(sorted_indices[:num_protected])
        
        # Get indices of individuals that can die (bottom 75%)
        eligible_for_death = [i for i in range(self.population_size) 
                             if i not in protected_indices]
        
        # Step 1: Randomly select individual to die (from eligible pool)
        death_index = np.random.choice(eligible_for_death)
        dead_individual = self.population[death_index]
        
        # Step 2: Get neighbors who can reproduce
        neighbor_indices = self.get_neighbors(death_index)
        
        # Evaluate fitness of all neighbors (use cached values when possible)
        neighbor_fitness = []
        for idx in neighbor_indices:
            if self.population[idx].fitness is None:
                self.population[idx].fitness = self.evaluate_fitness(
                    self.population[idx], generation
                )
            neighbor_fitness.append(self.population[idx].fitness)
        
        neighbor_fitness = np.array(neighbor_fitness)
        
        # Normalize fitness to get birth probabilities
        if neighbor_fitness.sum() > 0:
            birth_probs = neighbor_fitness / neighbor_fitness.sum()
        else:
            # All have zero fitness, use uniform
            birth_probs = np.ones(len(neighbor_indices)) / len(neighbor_indices)
        
        # Step 3: Select reproducing individual (weighted by fitness)
        reproducing_idx = np.random.choice(neighbor_indices, p=birth_probs)
        reproducing_individual = self.population[reproducing_idx]
        
        # Step 4: Create offspring genotype
        offspring_genotype = reproducing_individual.genotype.copy()
        
        # Determine reproduction type
        is_sexual = np.random.rand() < self.sexual_reproduction_rate
        is_mutation = np.random.rand() < self.mutation_rate
        
        if is_sexual and len(neighbor_indices) > 1:
            # Sexual reproduction with dead individual or another neighbor
            # Use dead individual as second parent (recombination during replacement)
            other_parent = dead_individual.genotype
            offspring_genotype = self.sexual_reproduction(
                reproducing_individual.genotype, 
                other_parent
            )
        
        if is_mutation:
            offspring_genotype = self.mutate(offspring_genotype)
        
        # Step 5: Create new individual and place in population
        new_individual = Individual(
            genotype=offspring_genotype,
            generation_born=generation
        )
        self.population[death_index] = new_individual
        
        # Collect statistics
        stats = {
            'generation': generation,
            'death_index': death_index,
            'reproducing_index': reproducing_idx,
            'reproducing_fitness': reproducing_individual.fitness,
            'is_sexual': is_sexual,
            'is_mutation': is_mutation,
            'genotype_changed': not np.array_equal(
                offspring_genotype, reproducing_individual.genotype
            ),
            'num_protected': num_protected,
            'was_protected': death_index in protected_indices  # Should always be False
        }
        
        return stats
    
    def get_population_statistics(self, generation: int) -> Dict:
        """
        Calculate statistics about the current population.
        
        Args:
            generation: Current generation number
            
        Returns:
            Dictionary of statistics
        """
        # Ensure all individuals have fitness evaluated
        for individual in self.population:
            if individual.fitness is None:
                individual.fitness = self.evaluate_fitness(individual, generation)
        
        fitnesses = [ind.fitness for ind in self.population]
        
        # Count unique genotypes
        unique_genotypes = set(tuple(ind.genotype) for ind in self.population)
        
        # Find most common genotype
        genotype_counts = defaultdict(int)
        for ind in self.population:
            genotype_counts[tuple(ind.genotype)] += 1
        
        most_common_genotype = max(genotype_counts.items(), key=lambda x: x[1])
        
        stats = {
            'generation': generation,
            'mean_fitness': np.mean(fitnesses),
            'max_fitness': np.max(fitnesses),
            'min_fitness': np.min(fitnesses),
            'std_fitness': np.std(fitnesses),
            'num_unique_genotypes': len(unique_genotypes),
            'most_common_genotype': most_common_genotype[0],
            'most_common_count': most_common_genotype[1],
            'total_genotypes_evaluated': len(self.fitness_cache)
        }
        
        return stats
    
    def run(self) -> Dict:
        """
        Run the complete Moran process genetic algorithm.
        
        Returns:
            Dictionary containing results and statistics
        """
        if len(self.population) == 0:
            self.initialize_population()
        
        if self.verbose:
            print(f"\nStarting Moran Process Genetic Algorithm")
            print(f"Population size: {self.population_size}")
            print(f"Structure: {self.structure}")
            if self.max_new_genotypes:
                print(f"Stopping criterion: {self.max_new_genotypes} new genotypes")
            else:
                print(f"Generations: {self.num_generations}")
            print(f"Mutation rate: {self.mutation_rate}")
            print(f"Sexual reproduction rate: {self.sexual_reproduction_rate}")
            print("=" * 60)
        
        # Initial population statistics
        initial_stats = self.get_population_statistics(0)
        self.generation_stats.append(initial_stats)
        initial_genotype_count = len(self.fitness_cache)
        
        if self.verbose:
            print(f"\nGeneration 0:")
            print(f"  Mean fitness: {initial_stats['mean_fitness']:.4f}")
            print(f"  Max fitness: {initial_stats['max_fitness']:.4f}")
            print(f"  Unique genotypes: {initial_stats['num_unique_genotypes']}")
        
        # Run death-birth steps
        gen = 0
        while True:
            gen += 1
            step_stats = self.death_birth_step(gen)
            
            # Check stopping criteria
            new_genotypes_discovered = len(self.fitness_cache) - initial_genotype_count
            
            # Stop if max_new_genotypes reached
            if self.max_new_genotypes and new_genotypes_discovered >= self.max_new_genotypes:
                if self.verbose:
                    print(f"\nStopping: Discovered {new_genotypes_discovered} new genotypes (threshold: {self.max_new_genotypes})")
                break
            
            # Stop if num_generations reached (only if max_new_genotypes not set)
            if not self.max_new_genotypes and gen >= self.num_generations:
                break
            
            # Collect population statistics periodically
            if gen % 10 == 0 or (self.max_new_genotypes and new_genotypes_discovered >= self.max_new_genotypes):
                pop_stats = self.get_population_statistics(gen)
                self.generation_stats.append(pop_stats)
                
                if self.verbose:
                    print(f"\nGeneration {gen}:")
                    print(f"  Mean fitness: {pop_stats['mean_fitness']:.4f}")
                    print(f"  Max fitness: {pop_stats['max_fitness']:.4f}")
                    print(f"  Unique genotypes in pop: {pop_stats['num_unique_genotypes']}")
                    print(f"  Total genotypes evaluated: {pop_stats['total_genotypes_evaluated']}")
                    if self.max_new_genotypes:
                        print(f"  New genotypes discovered: {new_genotypes_discovered}/{self.max_new_genotypes}")
        
        # Final evaluation
        final_stats = self.get_population_statistics(gen)
        
        if self.verbose:
            print("\n" + "=" * 60)
            print("FINAL RESULTS:")
            print(f"  Total generations: {gen}")
            print(f"  Total unique genotypes evaluated: {len(self.fitness_cache)}")
            print(f"  New genotypes discovered: {len(self.fitness_cache) - initial_genotype_count}")
            print(f"  Final mean fitness: {final_stats['mean_fitness']:.4f}")
            print(f"  Final max fitness: {final_stats['max_fitness']:.4f}")
            print(f"  Final population diversity: {final_stats['num_unique_genotypes']} unique genotypes")
        
        # Find best individuals
        best_individual = max(self.population, key=lambda x: x.fitness)
        
        results = {
            'best_individual': best_individual,
            'best_genotype': best_individual.genotype,
            'best_fitness': best_individual.fitness,
            'final_population': self.population,
            'generation_stats': self.generation_stats,
            'fitness_cache': self.fitness_cache,
            'all_genotypes_seen': self.genotypes_seen,
            'total_generations': gen,
            'new_genotypes_discovered': len(self.fitness_cache) - initial_genotype_count
        }
        
        return results
    
    def visualize_results(self, results: Dict, save_path: str = None):
        """
        Create visualizations of the evolutionary process.
        
        Args:
            results: Results dictionary from run()
            save_path: Optional path to save figures
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extract statistics over time
        generations = [s['generation'] for s in self.generation_stats]
        mean_fitness = [s['mean_fitness'] for s in self.generation_stats]
        max_fitness = [s['max_fitness'] for s in self.generation_stats]
        min_fitness = [s['min_fitness'] for s in self.generation_stats]
        diversity = [s['num_unique_genotypes'] for s in self.generation_stats]
        
        # Plot 1: Fitness over time
        ax1 = axes[0, 0]
        ax1.plot(generations, mean_fitness, 'b-', label='Mean Fitness', linewidth=2)
        ax1.plot(generations, max_fitness, 'g-', label='Max Fitness', linewidth=2)
        ax1.plot(generations, min_fitness, 'r-', label='Min Fitness', linewidth=2)
        ax1.fill_between(generations, min_fitness, max_fitness, alpha=0.2)
        ax1.set_xlabel('Generation', fontsize=12)
        ax1.set_ylabel('Fitness (Adversarial Accuracy)', fontsize=12)
        ax1.set_title('Fitness Evolution Over Time', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Population diversity
        ax2 = axes[0, 1]
        ax2.plot(generations, diversity, 'purple', linewidth=2)
        ax2.set_xlabel('Generation', fontsize=12)
        ax2.set_ylabel('Number of Unique Genotypes', fontsize=12)
        ax2.set_title('Population Diversity Over Time', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Final population fitness distribution
        ax3 = axes[1, 0]
        final_fitnesses = [ind.fitness for ind in results['final_population']]
        ax3.hist(final_fitnesses, bins=20, color='steelblue', edgecolor='black')
        ax3.axvline(results['best_fitness'], color='red', linestyle='--', 
                   linewidth=2, label=f'Best: {results["best_fitness"]:.4f}')
        ax3.set_xlabel('Fitness', fontsize=12)
        ax3.set_ylabel('Count', fontsize=12)
        ax3.set_title('Final Population Fitness Distribution', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Best genotype visualization
        ax4 = axes[1, 1]
        best_genotype = results['best_genotype']
        x_pos = np.arange(len(best_genotype))
        colors = ['green' if g == 1 else 'lightgray' for g in best_genotype]
        ax4.bar(x_pos, best_genotype, color=colors, edgecolor='black')
        ax4.set_xlabel('Transformation Index', fontsize=12)
        ax4.set_ylabel('Active (1) / Inactive (0)', fontsize=12)
        ax4.set_title(f'Best Genotype (Fitness: {results["best_fitness"]:.4f})', 
                     fontsize=14, fontweight='bold')
        ax4.set_xticks(x_pos)
        ax4.set_yticks([0, 1])
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()


def example_fitness_function(genotype, data_loader, model, device):
    """
    Example fitness evaluation function.
    
    Args:
        genotype: Binary array indicating which transformations to apply
        data_loader: DataLoader with samples to evaluate
        model: Neural network to evaluate
        device: 'cuda' or 'cpu'
        
    Returns:
        Fitness value (adversarial accuracy percentage)
    """
    # This is a placeholder - implement your actual adversarial evaluation here
    # The fitness should be the accuracy of the model under adversarial attack
    # when using the transformations specified by the genotype
    
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            
            # Apply transformations based on genotype
            # transformed_images = apply_transformations(images, genotype)
            
            # Evaluate model
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


if __name__ == '__main__':
    """Example usage"""
    
    print("Moran Process Genetic Algorithm for Adversarial Defense")
    print("=" * 60)
    
    # Example parameters
    genotype_length = 5  # e.g., 5 different transformation types
    
    # Create algorithm instance
    ga = MoranGeneticAlgorithm(
        genotype_length=genotype_length,
        population_size=20,
        mutation_rate=0.1,
        sexual_reproduction_rate=0.2,
        num_generations=100,
        structure='ring',  # Try: 'ring', 'lattice', 'star', 'complete'
        verbose=True
    )
    
    # Set up a simple fitness function for demonstration
    def simple_fitness(genotype, *args):
        # Fitness increases with number of active transformations (just for demo)
        return np.sum(genotype) / len(genotype) + np.random.rand() * 0.1
    
    ga.fitness_func = simple_fitness
    
    # Run the algorithm
    results = ga.run()
    
    # Visualize results
    ga.visualize_results(results, save_path='moran_ga_results.png')
    
    print("\n" + "=" * 60)
    print("Best genotype found:")
    print(results['best_genotype'])
    print(f"Best fitness: {results['best_fitness']:.4f}")
