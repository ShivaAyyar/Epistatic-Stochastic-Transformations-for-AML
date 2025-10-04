Research Diary Template
---------------------------

Answer all questions. For those which do not apply write "Not Applicable." Place the completed diary and all other resources indicated below in a folder "Week_n" in your cwru-courses repository, where n is 1 to 5. It is expected that you have spent at least 6 hours on this work (including the time spent preparing this diary).

1. Briefly summarize your knowledge of the area you are studying as of last week, and your plans for the current week from Q7 of your last diary. If this is the first diary write "Not Applicable."

Answer: Not Applicable.

2. List all resources you have read or looked at this week, along with the time you spent on each one (to the nearest 1/2 hour is enough). For web pages, blog posts, videos etc, provide links and titles. For papers, provide links and citations. For AI tools, provide a transcript of your session in a separate file in the Week_n folder, and list the file name (as a link) here.

Answer: Reading and annotating the Assigned paper (Buckman, Jacob, et al. “Thermometer Encoding: One Hot Way to Resist Adversarial Examples.” Openreview.net, 15 Feb. 2018, openreview.net/forum?id=S18Su--CW.) Along side googling and ChatGPTing unknown terms/asking for explanations - 7 hrs.

The annotated paper can be found at [] and the ChatGPT log can be found at [].

Reading the comments on the openreview.net forum (openreview.net/forum?id=S18Su--CW) - .5 hrs

3. Summarize what you have learned **this week** from the resources above. Be clear, detailed and precise. It is ok to be uncertain about the content. Do **not** copy/paste content from any resource.

Answer: This topic was highly unfamiliar to me, so I had to start from the basics. I learned that an adversarial example is an example that has been tweaked by an adversary to fool a classifier. This can be acheived, by example, adding imperceptible noise to an image that to humans looks the same but a model will change its classification. ChatGPT helped me understand that this was not occuring during the training of the model, but in its usage after training. Next the paper explained how images are normally stored within a tensor of pixel values, and a One-Hot representation would instead bin the pixel values into buckets (uniform though later they say they explored weighted), represented by binary vectors with all 0s and a single 1 denoting the value. On the other hand, a thermometer encoding would represent the value as a binary vector with 0s up until the represented value and 1s after that. In essence, this paper is just saying that using a one-hot or thermometer encoding allows for robustness against adversarial attacks without sacrificing much accuracy on the clean examples. This conclusion took me about a third of the time to reach, while the rest was spent trying to understand the mathematical notation in the text and the ways that the paper was using to evaluate their hypothesis. Something I found very interesting was that the paper proposes that models are susceptible to adversarial attacks because they can be simplified to approximately linear -- I am still trying to understand what linear means in this context. By discretizing the input, the model would be less linear - hence they would be more resistant to gradient based white-box attacks (I also learned from Chat that white box means the adversary has acsess to the model's parameters whereas in black box the adversary is more restricted). 

4. Describe any new ideas you may have had as you were studying the resources, and if you did any follow ups to investigate these ideas.

Answer: 

5. If you implemented/ran any code or algorithms from the resources or while investigating any new ideas, describe what you did. Link to a jupyter notebook in your Week_n folder showing the runs. You may also include python files containing code in your Week_n folder. If so, their content should be described here. If you forked another repo or imported pre-built code, please provide a link. If an AI tool wrote part of the code, please provide a session transcript in the Week_n folder and link to it here. If any part of the code did not run or did not behave as expected, describe your best guess why and possible fixes.

Answer: M/A

6. Summarize any specific points of confusion, uncertainty or difficulty from your reading or implementation that arose from your readings or implementations this week. This can partly overlap with your answer (3).

Answer: What does linear mean in the context that they are describing the models? This directly ties into the Figure 9 plots, which I would like to be able to interpret. I had trouble interpreting many of the plots (likely just because of my unfamiliarity with ML papers). 

7. List specific goals you would like to accomplish for next week and action items aligned with these goals based on your answers above. Be as specific as you can.

Answer: 