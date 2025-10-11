Research Diary Template
---------------------------

Answer all questions. For those which do not apply write "Not Applicable." Place the completed diary and all other resources indicated below in a folder "Week_n" in your cwru-courses repository, where n is 1 to 5. It is expected that you have spent at least 6 hours on this work (including the time spent preparing this diary).

1. Briefly summarize your knowledge of the area you are studying as of last week, and your plans for the current week from Q7 of your last diary. If this is the first diary write "Not Applicable."

Answer: Last week was my introduction to adversarial examples, gradient based methods to create them, and Buckman et al.'s approach to making a classifier more robust to adversarial examples. The premise of their idea was to interrupt the linearity of typical neural nets by discretizing the input by a highly non-linear function. This would make it harder for an adversary to manipulate examples as the mapping of input to decision is more rugged (perhaps?). My goal from last week's diary was to attempt to understand all of the plots in the Buckman et al. paper, and to read the previous Goodfellow et al. paper from 2014: Generative Adversarial Nets.

2. List all resources you have read or looked at this week, along with the time you spent on each one (to the nearest 1/2 hour is enough). For web pages, blog posts, videos etc, provide links and titles. For papers, provide links and citations. For AI tools, provide a transcript of your session in a separate file in the Week_n folder, and list the file name (as a link) here.

Answer: Interpreting the plots I couldn't understand last week from (Buckman, Jacob, et al. “Thermometer Encoding: One Hot Way to Resist Adversarial Examples.” Openreview.net, 15 Feb. 2018, [openreview.net/forum?id=S18Su--CW](https://openreview.net/forum?id=S18Su--CW).) - 1 hr.

Reading the previous Goodfellow paper on Generative Adversarial Nets (Goodfellow, Ian J, et al. “Generative Adversarial Networks.” ArXiv.org, 10 June 2014, [arxiv.org/abs/1406.2661](https://arxiv.org/abs/1406.2661).) - 3.5 hrs

Installing/learning how to use Jupyter - 0.5 hrs

Generating code via ChatGPT to recreate Goodfellow and reading . Chat log can be found via this [link](https://chatgpt.com/share/68e008bb-9810-8003-ab5a-ebf0d5872b16) - 1 hr

Completing my diary entry - 0.5 hrs

Looking at papers that cite the Buckman Paper, came across this: [Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples](https://github.com/cwru-courses/csds440-f25-ssa163/blob/main/Papers/Obfuscated_Gradients_Give_a_False_Sense_of_Security.pdf) Citation: Athalye, Anish, et al. “Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples.” ArXiv.org, 30 July 2018, arxiv.org/abs/1802.00420.

3. Summarize what you have learned **this week** from the resources above. Be clear, detailed and precise. It is ok to be uncertain about the content. Do **not** copy/paste content from any resource.

Answer: Here is a list of the plots I was able to understand from Buckman et al. with a short summary focusing on the axes/overall purpose of the plot. This was very new/challenging for me as I am quite unfamiliar with many of these metrics:

Figure 2: Shows convergence rate (how fast it takes for the model to learn/become accurate/build a solid concept)

Figure 4: Shows the accuracy as the number of discretization buckets changes

Figure 6: Shows how strong the gradient is as the iterations of the gradient based attacks increases: shows how the first few steps are not as informative, nor the later steps. However for the vanilla model, the steps continue to be informative.

I found the general idea of the GAN paper fascinating. From my understanding, you have two models, one is a generative model and the other is a discriminative model (classifier). It is the generative models job to create examples similar to the training set of examples, and it is the discriminative model's job to identify if an example given to it came from the original data set or from the generative model. This iterative process, where each model improves with the other, forces the generative model to improve until its outputs are indistinguishable from the training examples. I particularly found the faces generated from the model quite striking as the seemed to be almost rational faces -- something I would expect to be quite challenging for a simple-ish model to recreate. I clearly see how this ties into the next paper, as the generative model is like the adversary to the classifier. However, the tone is a bit differnt, as I wonder if in the GAN if either model gets too good before the other can respond, would the system break down and neither improves? Sort of like in evolution, if one species out competes the other, there is no more pressure to evolve.

4. Describe any new ideas you may have had as you were studying the resources, and if you did any follow ups to investigate these ideas.

Answer: I have been giving a bit more thought into what makes gradient approaches fail. Certainly the non-linear encodings that Buckman et al. use, but given my proposal from last week, what about stochastic encodings? As in if I take the thermometer encoding approach and scramble the vector positions. The distance ordering is thus still preserved, but perhaps this randomness will force the model to generalize (or perhaps fail at learning). As mentioned above and later, I got started trying to build a framework to test this using ChatGPT. I also found a paper titled [Adversarial attacks and defenses using feature-space stochasticity](https://www.sciencedirect.com/science/article/abs/pii/S0893608023004422) I would like to read on this topic. In addition, though it is a bit less concrete, I would also be interested in exploring the idea mentioned at the end of the last section -- can the discriminative or generative model lear too fast to where it inhibits the improvement of its complement.

5. If you implemented/ran any code or algorithms from the resources or while investigating any new ideas, describe what you did. Link to a jupyter notebook in your Week_n folder showing the runs. You may also include python files containing code in your Week_n folder. If so, their content should be described here. If you forked another repo or imported pre-built code, please provide a link. If an AI tool wrote part of the code, please provide a session transcript in the Week_n folder and link to it here. If any part of the code did not run or did not behave as expected, describe your best guess why and possible fixes.

Answer: To answer the previous questions about stochastic encoding, I hoped to re-create the Buckman et al. paper's results with thermometer encoding then implement a randomized thermometer encoding. I used ChatGPT to generate a framework for what this recreation would look like, as there was no published available code. I am still working through understanding what ChatGPT wrote before I try to run anything.

6. Summarize any specific points of confusion, uncertainty or difficulty from your reading or implementation that arose from your readings or implementations this week. This can partly overlap with your answer (3).

Answer: I had trouble interpreting Figure 7 of the Buckman et al. paper (logits vs epsilon). Perhaps It is the number of logits switched per each epsilon value, but I am unsure. Also, I am confused by negative epsilon values, as the infinity norm is always positive. In addition, the last set of plots are all church-window plots, which I could not interpret. I think these will be very useful in answering my question from last week about what does a linear boundary really mean, so I am very interested in learning how to interpret these seemingly complicated plots. I am still slowly working through ChatGPT's code, as I have never implemented a ML algorithm before, and I havent used python in a couple of years so it is going slowly.

7. List specific goals you would like to accomplish for next week and action items aligned with these goals based on your answers above. Be as specific as you can.

Answer: Firstly, I will try to understand the two plots that I did not understand, particularly the Church-window plots. Secondly, I will continue working through ChatGPT's implementation to eventually be able to test my randomized Thermometer Encoding (perhaps aim for week 4 for that). Lastly, I want to read through the Athalye et al. paper referenced above.