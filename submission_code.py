import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import math
import matplotlib.pyplot as plt

class PrunableLinear(nn.Module):
    """
    A custom linear layer that learns to prune its own weights dynamically during training.
    It does this by associating a learnable 'gate score' with each weight parameter.
    """
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight and bias parameters
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Learnable gate scores, same shape as weights
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initializes the parameters. We use Kaiming initialization for the weights
        and initialize gate scores to a slightly positive value so the gates start
        fully open (close to 1).
        """
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
        
        # Initialize gate scores uniformly so they pass through sigmoid as ~1.0
        # A value of 2.0 or 3.0 is a good starting point.
        nn.init.constant_(self.gate_scores, 2.0) 

    def forward(self, x):
        """
        Forward pass applying the dynamic pruning mechanism via gates.
        """
        # Constrain gates to [0, 1]
        gates = torch.sigmoid(self.gate_scores)
        
        # Element-wise multiplication to prune the weights
        pruned_weights = self.weight * gates
        
        return nn.functional.linear(x, pruned_weights, self.bias)

class SelfPruningMLP(nn.Module):
    """
    A simple feed-forward neural network using PrunableLinear layers for CIFAR-10.
    """
    def __init__(self, input_size=3*32*32, hidden_sizes=[256, 128], num_classes=10):
        super(SelfPruningMLP, self).__init__()
        self.flatten = nn.Flatten()
        
        # Building the network architecture dynamically based on hidden sizes
        layers = []
        in_size = input_size
        for h in hidden_sizes:
            layers.append(PrunableLinear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
            
        self.features = nn.Sequential(*layers)
        self.classifier = PrunableLinear(in_size, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = self.features(x)
        x = self.classifier(x)
        return x

def calculate_sparsity_loss(model):
    """
    Computes the L1 penalty on the gate values across all PrunableLinear layers.
    This encourages the network to force gate scores towards negative infinity,
    making the gate values (after sigmoid) exactly zero.
    """
    l1_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            l1_loss += torch.sum(gates)
    return l1_loss

def calculate_sparsity_level(model, threshold=1e-2):
    """
    Computes the percentage of weights that are effectively pruned (gate < threshold).
    """
    total_weights = 0
    pruned_weights = 0
    
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total_weights += gates.numel()
                pruned_weights += torch.sum(gates < threshold).item()
                
    if total_weights == 0:
        return 0.0
    return (pruned_weights / total_weights) * 100

def train_self_pruning_network(lmbda, epochs=5, device="cuda" if torch.cuda.is_available() else "cpu"):
    """
    Trains the self-pruning network on CIFAR-10 with a specified lambda for the sparsity loss.
    """
    print(f"\n--- Training with lambda = {lmbda} ---")
    
    # Load CIFAR-10 Dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)
    
    model = SelfPruningMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            classification_loss = criterion(outputs, labels)
            sparsity_loss = calculate_sparsity_loss(model)
            
            total_loss = classification_loss + lmbda * sparsity_loss
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
        # Evaluation phase at the end of each epoch
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in testloader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        test_acc = 100 * correct / total
        sparsity = calculate_sparsity_level(model)
        
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(trainloader):.4f} - Test Acc: {test_acc:.2f}% - Sparsity: {sparsity:.2f}%")
        
    return model, test_acc, sparsity

if __name__ == "__main__":
    # Define trade-off parameters to explore
    lambdas_to_test = [0.0, 0.0001, 0.01]
    
    results = []
    best_model = None
    best_lambda = 0.0
    highest_sparsity_with_accuracy = -1
    
    # Train and evaluate for each lambda
    for l in lambdas_to_test:
        model, acc, sparsity = train_self_pruning_network(l, epochs=5)
        results.append((l, acc, sparsity))
        
        # Keep track of a good model for plotting (e.g. good sparsity while maintaining decent accuracy)
        if sparsity > 10.0 and acc > 40.0 and sparsity > highest_sparsity_with_accuracy:
            highest_sparsity_with_accuracy = sparsity
            best_model = model
            best_lambda = l

    # If no model gracefully balanced both, just grab the heavily pruned one
    if best_model is None:
        best_model = model
        best_lambda = l

    # Print summarizing table
    print("\n" + "="*50)
    print(f"{'Lambda':<10} | {'Test Accuracy (%)':<20} | {'Sparsity Level (%)':<20}")
    print("-" * 50)
    for l, acc, sp in results:
        print(f"{l:<10} | {acc:<20.2f} | {sp:<20.2f}")
    print("=" * 50)
    
    # Generate the distribution plot for the best model
    all_gates = []
    for module in best_model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy().flatten()
            all_gates.extend(gates)
            
    plt.figure(figsize=(8, 5))
    plt.hist(all_gates, bins=50, color='skyblue', edgecolor='black')
    plt.title(f"Gate Value Distribution (Lambda = {best_lambda})")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.75)
    plt.savefig("gate_distribution.png")
    print(f"\nPlot saved as 'gate_distribution.png' for Lambda={best_lambda}")
