# Tredence Case Study: Self-Pruning Neural Network

Welcome to my submission for the Tredence case study. 

For this project, I wanted to tackle a really interesting problem in deep learning: figuring out how to make a neural network teach itself which connections are useless, so it can automatically drop them while it trains.

Instead of just building a massive, bulky model, I put together a custom Multi-Layer Perceptron (MLP) from scratch that dynamically prunes its own weights as it learns the CIFAR-10 image dataset.

## What is actually happening here?

Normally, neural networks use all of their connections, even if a connection isn't really contributing anything helpful to the final prediction. 

To solve this, I added a "gate" (a value scaled by a Sigmoid function between 0 and 1) to every single weight in the network. During training, I applied an L1 penalty to these gates. This essentially puts a constant downward pressure on the gates, heavily encouraging the optimizer to just shut them down entirely by dropping their value to exactly 0.0. 

The network is forced into a balancing act: it has to decide whether keeping a connection open is mathematically worth taking the penalty. If the connection isn't doing much, the gate closes, the connection disappears, and the network becomes lighter and faster.

## The Results

The approach worked surprisingly well when testing the model under different penalty strengths (Lambdas).

The most interesting result came from the `Lambda = 0.0001` training run:
- The network safely pruned away 99.51% of its entire structure.
- Even while operating on just 0.5% of its original connections (only about 4,000 active parameters), it still successfully managed to learn the image classification task, achieving a 44.1% accuracy compared to the baseline 10% random guessing on CIFAR-10.

## Navigating the Repository

If you want to see exactly how the implementation works or run it yourself:

1. **[Report.md](./Report.md)**: Read this for a full breakdown of the math, the L1 penalty trick, and a detailed summary of the results.
2. **[submission_code.py](./submission_code.py)**: The actual code where I built the custom PrunableLinear layers and the training loop.
3. **[requirements.txt](./requirements.txt)**: Standard environment setup if you want to run the code locally.

Thanks for checking out my work. Feel free to reach out if you have any questions about the approach or the code!
