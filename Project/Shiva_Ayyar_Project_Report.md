# Adversarial Examples Research Paper

## 1. Introduction

In 2013, Szegedy et al. identified that neural network classifiers can be sensitive to perturbations of their inputs, and termed these altered inputs "adversarial examples." These perturbations can be imperceptible to humans, yet fool an advanced classifier into mistaking the class with high confidence. As the growth of computer vision and related fields finds their way into Real-world applications, protecting against these adversarial examples becomes critical. Since the concept was coined in 2013, many groups have provided approaches both generate adversarial examples as well as protect classifiers by building in defenses against these attacks.

## 2. Related work

Goodfellow et al. provided a conceptual framework for understanding why adversarial examples form. They counter the previous theories blaming overfitting by highlighting the piece-wise linear behavior of neural networks, asserting that these linear decision boundaries allow for adversaries to easily take advantage of gradient based attacks. Using RBF networks, they show how non-linear activation functions can protect against attacks, and use the generalizability of adversarial examples across different networks to counter the overfitting hypothesis (Goodfellow et al. 2014). Madry et al. provides a different but complementary explanation of why adversarial examples occur by focusing on the features used by the model to classify inputs. They claim that, given models purely aim to minimize loss rather than truly understand what they are observing, the classifiers use a mix of robust and non-robust features to make classifications. Adversarial examples modify these non-robust features to fool models into misclassification. Their study provides the most effective defense to date by feeding the classifier adversarial examples during training to steer against non-robust features (2018). Buckman et al. attempted to evade adversarial attacks through a thermometer and one-hot encoding of input images. They demonstrate that these encodings reduce the linearity of decision boundaries to limit the effects of an adversarial attack. In combination with adversarial training, they were able to demonstrate robustness against the then dominant forms of attack (Buckman et al. 2018). Using a different approach to input transformations, Xie et al. demonstrate that stochastically modifying an input through randomly shrinking the image and padding the surrounding space, and adversarial attack only considering a single transformation could be protected against (2018). However, these two approaches by Buckman et al. and Xie et al. were shown ineffective by the improved attacks developed by Athalye et al. (2018). This paper argued that discrete encodings (eg. One-hot and thermometer) rely on shattering the gradient by introducing non-differentiable operations, thus by using a learned differentiable approximation, the discrete encodings could be fooled. To counter stochasticity, Athalye et al. define a new attack: Expectation over Transformation (EoT) which performs a greedy optimization of the expected value of loss across transformations. Further investigations into the usage of stochastic transformations showed promise in defenses such as BaRT (Raff et al. 2019) and AdvRT (Sitawarin et al. 2022). The former show effectiveness against a weak EoT attack, and AdvRT can survive a strong EoT attack. Both approaches use a combinatorially large potential set of transformations to choose from with the ability to apply multiple transformations before evaluating an image.

## 3. Methods

### 3.1 Defining adversarial attacks

#### 3.1.1 PGD, LS-PGA, and FSGM

The Projected Gradient Decent (PGD) attack can be described as follows (Madry et al. 2018):

$$x_0^{adv}=x, \quad x_{t+1}^{adv}=\text{Clip}_{x,\epsilon} \{x_t^{adv}+\alpha \cdot \text{sign}(\nabla_x L(x_t^{adv},y_{true}))\}$$

Essentially, this method performs iterative steps in the gradient direction of loss. The steps are of size alpha, with the constraint that the perturbation does not leave the ϵ-ball of the original example. The Logit Space Projected Gradient Ascent (LS-PGA) attack extends this method to account for discrete input encodings. The Fast Gradient Sign Method (FGSM) is equivalent to taking a single step in the gradient direction, thus PGD or LS-PGA with a single step of size ϵ.

#### 3.1.2 Expectation over Transformation Attack

The EoT attack (Athalye et al. 2018) can be described as follows:

$$x^{adv}=x+\arg\max_{\delta} E_T [L(f(t(x+\delta;T)),y_{true})]$$

For a neural network f and a set of possible transformations T, the adversarial perturbation is designed by taking the gradient on the expected value across transformations. This creates an expected loss which can be maximized through stepwise ascent similar to PGD. Though not formally noted here, this attack has the same constraint to remain within an ϵ-ball of the original image.

### 3.2 Aims of research project

There are two primary aims of this research endeavor: firstly, to provide further insight into why adversarial examples form and generalize, and secondly, using those insights, can we apply those insights in developing a stochastic defense against adversarial examples? To answer the first question, I trained small CNNs (two blocks each with a convolutional and max pooling layer) on the Fashion-MNIST dataset (4800 training, 1200 validation, 1000 test images). I chose Fashion-MNIST to have single-channel images to reduce computational overload and to avoid the overuse of standard MNIST (see this link). I train separate models for five different encodings.

- **Raw:** pixel values ranging between 0 and 1
- **One-hot:** bitstring of 000100 with the 1 denoting the bucket of the original pixel value (Buckman et al. 2018)
- **Thermometer:** bitstring of 111100 with 1s until the bucket of original pixel value (Buckman et al. 2018)
- **Stochastic Thermometer:** bitstring of 010111 where the traditional thermometer encoding is positionally scrambled pixelwise independently. This preserves the number of 1s in this encoding.
- **Bit Flipped Thermometer:** bitstring of 111100 or 000011 with equal probability of either, again chosen pixelwise independently.

Adversarial attacks were performed with PGD for the raw encoding and the discretized analogue LS-PGA for the bitstring encodings (Buckman et al. 2018). Adversarial images were compared across models to assess generalizability. In addition, I evaluated the utility of cosine similarity of perturbation directions in determining generalizability.

The second experiment trained a slightly larger CNN (three blocks each with a convolutional, batch norm, and max pooling layer) on clean Fashion-MNIST datasets. Before the model evaluates an image, a transformation is drawn uniformly from a predefined set to encode the image. This trained model was tested on adversarial examples generated from an EoT attack. Twelve transforms were taken from (Sitawarin et al. 2022) that apply to single-channel images which comprise the overall set of transformations. This approach of pre-training a model on clean images and testing on transformed and perturbed images was previously used by (Xie et al. 2018).

A genetic algorithm was developed to find the optimal subset of transformations to protect a model. Each "cell" in the population has a genotype of length twelve represented as a bitstring 001001001010, where a 1 indicates the presence of the transformation corresponding to that position. A spatially embedded death-birth Moran process was used to describe the evolution of the population (described in depth later). The fitness of an individual corresponds to its accuracy under adversarial attack (EoT attack with 7 iterations and ϵ=0.035).

## 4. Results, Discussion, and Analysis

### 4.1 Generalizability of adversarial examples is encoding specific

The two added stochastic image encodings, stochastic and bit flipped thermometer, were chosen to observe how stochastically encoded pixels might affect the model's robustness. Under both FGSM (ϵ=0.151) and PGD adversarial attack (ϵ=0.151, steps=7), the stochastically encoded images outperformed the raw model but performed worse than the one-hot and thermometer encoded images (Figure 1). Despite this poor performance, deeper analysis reveals information about the mechanisms behind adversarial examples. I propose that the stochastic thermometer encoding fails because of increased linearity with respect to input perturbations. The raw model shows slightly higher concordance in cosine similarity of perturbations with the stochastic thermometer model. In addition, the weights of the first convolutional layer in the stochastic thermometer model shows very low variance (Figure in Github). Intuitively this makes sense because the randomization during the stochastic encoding process forces all of the bitstring positions to be treated the same. These two evidences together support the Goodfellow et al. justification for adversarial examples (2014).

Certain models appear to create more generalizable images. The adversarial perturbations generated from the stochastic thermometer model appear to generalize well across all models, whereas the one-hot model appears to generate adversarial examples that work only for that model. With this difference in generalizability in mind, I attempt to create a relationship between adversarial perturbations and generalizability using cosine similarity (Figure 2, Table 1). The correlations in Table 1 indicate that as the cosine similarity between adversarial perturbations increases, the generalizability of the adversarial attack also increases, however none of the correlations hold statistical significance under multi-hypothesis testing.

To connect this idea with stochasticity, there may exist two transformations that have perturbations in opposite directions, preventing an adversary from reliably fooling a classifier.

### 4.2 Reframing stochastic transformations as an optimization problem

Madry et al. provides an optimization framework for describing the adversarial relationship between defender and attacker (2018). The goal of training is to find model parameters to minimize the adversarial loss p(θ) defined as:

$$p(\theta)=E_{(x,y)\sim D} [\max_{\delta \in \epsilon\text{-ball}} L(\theta,x+\delta,y_{true})]$$

Minimizing adversarial loss aims to find model parameters which reduce the maximum effect of an adversary on any new image from our data distribution D.

I expand on this approach by incorporating a stochastic transformation choice:

$$\min_{\theta,\tau} p(\theta,\tau), \quad \text{given } p(\theta,\tau)=E_{(x,y)\sim D} [\max_{\delta \in \epsilon\text{-ball}} L(\theta,\tau,x+\delta,y_{true})]$$

Where τ is a subset from our larger set of transformations T. However, as the scope of this paper is limited to just testing transformations after training on clean examples, the optimization problem simplifies to:

$$\min_{\tau} p(\tau), \quad \text{given } p(\tau)=E_{(x,y)\sim D} [\max_{\delta \in \epsilon\text{-ball}} L(\tau,x+\delta,y_{true})]$$

Since the model parameters θ have already been set, this variable leaves the optimization problem. In the next section, I propose a genetic algorithm as a method to solve this optimization problem.

### 4.3 Using evolution to guide search through space of transformations

In order to solve the combinatorially intractable problem of finding a subset of transformations, I turn to the principles of evolutionary biology. The interactions between different transformations are analogous to epistatic interactions between genes. These interactions are when the effects of two mutations (transformations) combine in a non-linear fashion, such as when they are individually ineffective, but together they have a strong effect. As reflected in equally messy biological fitness landscapes, there are many local maxima and minima within the fitness landscape of these transformation sets (Figure 3). I will use the principles determined by evolutionary research such as weak selection, high mutation rates, and population structure to inform a genetic search algorithm. A birth-death Moran process describes a population where every generation an individual dies and then is replaced using a weighted sampling of fitness values. This population can be embedded in different population structures (Servajean et al 2025). I explore five different population structures here: a 2D lattice, a ring, a complete graph, a star (isolated individuals connected at a central individual), and island structure (multiple cliques connected by a central individual). The popultion structure creates niches for mutations to arise, as cells can only reproduce into adjacent cells. Complete parameters for the genetic algorithm are contained within the code, but in brief, every birth, there was a 25% chance of mutating a genome position and a 25% chance of sexual reproduction. The top 25% of the population was protected from death. As the primary limiting factor is the number of unique genotypes tested, the simulations were set to run until 100 unique transformation sets were observed. Because of computational limitations, a very limited number of experiments were able to run. As shown in Figure 4, the Island population created the most fit individual, but further tests need to be run to assess significance. Statistics related to a null model (100 genotypes chosen at random) are provided in Figure 5. While the majority of genetic algorithm searches outperform the null model, especially considering multi-hypothesis testing, these results likely are not enough to determine significance. Lastly, I revisit the cosine similarity metric, which now shows significant correlation with accuracy (Figure 6). The average pairwise cosine similarity between the individual perturbations across all transformations within each genotype is plotted versus the accuracy of that genotype. These results clearly illustrate that transformations with opposite perturbation directions combine to create more effective defenses. Hence, I propose that a faster genetic algorithm could just search using the average pairwise cosine similarity as its objective function rather than having to recompute the expensive adversarial attacks.

## 5. Conclusion

This project has provided a theory backed approach to building a defense via a combination of transformations. It is important to note that this project does not aim to create a competitive defense, as the adversary used in this paper was greatly weaker than the state-of-the-art attacks. However, this approach could be extended further with adversarial training, as well as incorporating a genome position that allows for sequential transformations of variable length. This would address some of the challenges presented by the Bayesian optimization approach presented in (Sitawarin et al. 2022) as it struggled with categorical variables.

## 6. Figures

![Figure 1](figure1.png)
*Figure 1: Adversarial attacks generated with FGSM (eps=0.151) and PGD/LS-PGA (steps=7, eps=0.151). Perturbed images are tested across each model to evaluate generalizability. Cosine similarity for perturbtions for both FGSM nd PGD attacks*

![Figure 2](figure2.png)
*Figure 2: Cosine similarity between Attacker and Defender perturbations vs the accurcy of Attacker and Defender pair normalized by the average Defender accuracy score*

*Table 1: Pearson correlation of each individual series of defenders from Figure 2. No relationship holds significance under multi-hypothesis testing.*
![Table 1](table1.png)

![Figure 3](figure3.png)
*Figure 3: For four transformations, the complete set of combinations were evaluated. Epistatic interactions forming local maxima can be observed in genotype 1110. Arrows point towards genotypes of increasing fitness.*

![Figure 4](figure4.png)
*Figure 4: Results from genetic search algorithm on transformation space of 12 combinations.*

![Figure 5](figure5.png)
*Figure 5: Results from null model of choosing 100 genotypes at random and evaluating fitness.*

![Figure 6](figure6.png)
*Figure 6: The adversarial direction of each transformation was calculated. For a genotype containing specific transformations, the average cosine similarity between perturbations of each of these transformations was calculated.*

## 7. Generative AI Usage

Generative AI was used extensively in the coding process (links provided below to chat logs). This was an incredible experiment for me in using the various AIs to assist in a coding project. I found Claude's ability quite impressive compared to the other models. While the majority of coding was performed by AI, I maintain that all of the ideas and writing was performed entirely by myself (it's nice to feel as though I still have a use).

- https://claude.ai/share/44c33682-fb49-4b34-831e-98f6df2d4cd7
- https://claude.ai/share/a9ecd9ea-2716-4352-b73b-e81e035efcf0
- https://claude.ai/share/6dfbe5d0-2fe7-4674-b890-55574a493099

There is also a ChatGPT log I used which I would be happy to provide, but it is not rendering at the moment.

## References

Athalye, A., Carlini, N., & Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 80, 274-283. https://arxiv.org/abs/1802.00420

Buckman, J., Roy, A., Raffel, C., & Goodfellow, I. (2018). Thermometer encoding: One hot way to resist adversarial examples. In *International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=S18Su--CW

Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572*. https://arxiv.org/abs/1412.6572

Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1706.06083

Raff, E., Sylvester, J., Forsyth, S., & McLean, M. (2019). Barrage of random transforms for adversarially robust defense. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 6528-6537. https://openaccess.thecvf.com/content_CVPR_2019/html/Raff_Barrage_of_Random_Transforms_for_Adversarially_Robust_Defense_CVPR_2019_paper.html

Sitawarin, C., Golan-Strieb, Z. J., & Wagner, D. (2022). Demystifying the adversarial robustness of random transformation defenses. In *Proceedings of the 39th International Conference on Machine Learning (ICML)*, 162, 20232-20252. https://arxiv.org/abs/2207.03574

Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I., & Fergus, R. (2014). Intriguing properties of neural networks. In *International Conference on Learning Representations (ICLR)*. *arXiv preprint arXiv:1312.6199*. https://arxiv.org/abs/1312.6199

Xie, C., Wang, J., Zhang, Z., Ren, Z., & Yuille, A. (2018). Mitigating adversarial effects through randomization. In *International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=Sk9yuql0Z
