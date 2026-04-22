# Tredence Case Study: Self-Pruning Neural Network 🧠✂️

Welcome to my submission for the Tredence case study! 

For this project, I decided to tackle a fascinating problem in deep learning: **making a neural network teach itself which connections are useless, and automatically dropping them during training.**

Instead of building a massive, bulky model, I built a custom Multi-Layer Perceptron (MLP) from scratch that dynamically prunes its own weights while it learns the CIFAR-10 image dataset.

## What's actually happening here?
Normally, neural networks use all of their connections, even if the connection isn't really contributing anything helpful. 

To fix this, I added a "gate" (a value scaled by a Sigmoid function between 0 and 1) to every single weight in the network. During training, I applied an **L1 Penalty** to these gates. This essentially applies a constant downward pressure on the gates, heavily encouraging the optimizer to just shut them down entirely (drop the value to 0.0). 

The network is forced into a balancing act: it has to decide whether keeping a connection open is mathematically worth the penalty. If it's not, the gate closes, the connection disappears, and the network becomes lighter and faster!

## The Wild Results 🚀
It worked surprisingly well! I tested the model under different penalty strengths (Lambdas).

The coolest result came from `Lambda = 0.0001` run:
- The network safely pruned away **99.51% of its entire brain**.
- Even while operating on just **~0.5%** of its original connections (only about 4,000 active parameters), it still successfully solved the image classification task, achieving a 44.1% accuracy compared to the baseline 10% random guessing on the CIFAR-10 dataset.

## How to Navigate this Repo
If you want to see exactly how I built it or run it yourself:
1. 📄 **[Report.md](./Report.md)**: Read this for a full breakdown of the math, the L1 penalty trick, and a full summary of the results.
2. 🐍 **[submission_code.py](./submission_code.py)**: The actual code where I built the custom `PrunableLinear` layers and the training loop.
3. ⚙️ **[requirements.txt](./requirements.txt)**: Standard environment setup if you want to run the code.

Thanks for checking out my work! Feel free to reach out if you have any questions about the approach.
