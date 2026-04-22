# Self-Pruning Neural Network: How it Works and How to Run It

Hey there! If you're wondering how this self-pruning neural network actually drops unnecessary connections, here's a quick breakdown. We also have simple instructions to run it yourself below.

## How it works: The L1 Penalty on Sigmoid Gates

In this network, every single weight gets multiplied by a "gate" value between 0 and 1. We get these gate values by passing some learnable `gate_scores` through a Sigmoid function.

Here's the trick: we apply an L1 penalty to these gates during training. This essentially means we're constantly pushing the optimizer to make the `gate_scores` as small (negative) as possible to minimize the loss.

Because the Sigmoid function turns large negative numbers into a flat 0, the optimizer learns to just shut off gates entirely. When a gate is shut, that weight is basically gone from the network! The model has to learn to only keep gates open for the really important connections that help it solve the CIFAR-10 classification task.

## How to Run the Code

To train the network and see the pruning in action, you should set up a virtual environment and install the required packages.

```bash
# 1. Create a virtual environment
python -m venv venv

# 2. Activate the environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
# source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the main script
python submission_code.py
```

What happens when you run this?
1. It downloads the CIFAR-10 dataset (if you don't already have it).
2. It trains the model for 5 epochs over three different penalty strengths (Lambda values: 0.0, 0.0001, and 0.01) to compare the pruning effects.
3. It prints out the test accuracy and sparsity level for each run.
4. Finally, it generates and saves a histogram chart (`gate_distribution.png`) for the best performing model.

## What to Expect (Results Summary)

Here's a rough idea of the numbers you'll see after it finishes running:

| Lambda ($\lambda$) | Test Accuracy (%) | Sparsity Level (%) | What's happening? |
|:---:|:---:|:---:|---|
| **0.0** | `~ 54.3%` | `~ 0.20%` | This is our baseline. No penalty means the network keeps all its connections. |
| **0.0001** | `~ 44.1%` | `~ 99.51%` | This is a remarkable result! We successfully prune **99.5%** of the entire network, yet it solves the classification task (44.1%) using only ~4,000 active parameters. |
| **0.01** | `~ 10.0%` | `100.00%` | The penalty is too strong here. The network panics, drops all connections, and performs no better than random guessing. |

## The Gate Distribution

When you look at the `gate_distribution.png` it generates (for the $\lambda = 0.0001$ run), you'll see something pretty neat:
- A massive spike right at `0.0`, which represents all the connections the network decided it didn't need and pruned away.
- A smaller bump scattered near `1.0`, showing the connections it kept to actually solve the problem.

![Gate Value Distribution](./gate_distribution.png)
