import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# 1. EXTRACT ACTIVATIONS FROM MODEL

def extract_activations(model, tokenizer, prompts, layer_nums):
    """
    Extract activations from specific layers of the model for a list of prompts.
    
    Args:
        model: The language model
        tokenizer: The tokenizer for the model
        prompts: List of text prompts to extract activations for
        layer_nums: List of layer numbers to extract activations from
    
    Returns:
        Dictionary of activations by layer
    """
    activations = {layer: [] for layer in layer_nums}
    hooks = []
    
    # Define hook function to capture activations
    def get_activation(name):
        def hook(model, input, output):
            activations[name].append(output.detach().cpu())
        return hook
    
    # Register hooks for each layer
    for layer_num in layer_nums:
        layer_name = f"transformer.h.{layer_num}"
        hook = model.get_submodule(layer_name).register_forward_hook(
            get_activation(layer_num)
        )
        hooks.append(hook)
    
    # Forward pass for each prompt
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Process activations (average across sequence length)
    for layer_num in layer_nums:
        layer_activations = torch.cat(activations[layer_num], dim=0)
        # Average across sequence length (dimension 1)
        layer_activations = layer_activations.mean(dim=1)
        activations[layer_num] = layer_activations
    
    return activations


# 2. SPARSE AUTOENCODER IMPLEMENTATION

class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim, sparsity_weight=0.1, l1_weight=0.1):
        super(SparseAutoencoder, self).__init__()
        
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)
        self.activation = nn.ReLU()
        
        self.sparsity_weight = sparsity_weight
        self.l1_weight = l1_weight
        self.target_sparsity = 0.05  # Target activation rate
        
    def forward(self, x):
        # Encode
        z = self.encoder(x)
        z_activated = self.activation(z)
        
        # Decode
        x_hat = self.decoder(z_activated)
        
        return x_hat, z_activated
    
    def loss_function(self, x, x_hat, z_activated):
        # Reconstruction loss
        recon_loss = nn.functional.mse_loss(x_hat, x)
        
        # L1 regularization for sparsity
        l1_loss = torch.mean(torch.abs(z_activated))
        
        # KL divergence for average activations
        avg_activation = torch.mean(z_activated, dim=0)
        kl_div = self.target_sparsity * torch.log(self.target_sparsity / (avg_activation + 1e-10)) + \
                (1 - self.target_sparsity) * torch.log((1 - self.target_sparsity) / (1 - avg_activation + 1e-10))
        kl_div = torch.mean(kl_div)
        
        total_loss = recon_loss + self.l1_weight * l1_loss + self.sparsity_weight * kl_div
        
        return total_loss, recon_loss, l1_loss, kl_div


# 3. TRAINING THE SAE

def train_sae(activation_data, latent_dim=100, epochs=100, batch_size=32):
    """
    Train a Sparse Autoencoder on the activation data.
    
    Args:
        activation_data: Tensor of activation data [num_samples, feature_dim]
        latent_dim: Dimension of the latent space
        epochs: Number of training epochs
        batch_size: Batch size for training
    
    Returns:
        Trained SAE model
    """
    input_dim = activation_data.size(1)
    
    # Initialize model
    sae = SparseAutoencoder(input_dim, latent_dim)
    optimizer = optim.Adam(sae.parameters(), lr=1e-3)
    
    # Create data loader
    dataset = torch.utils.data.TensorDataset(activation_data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Training loop
    loss_history = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        recon_loss_total = 0
        l1_loss_total = 0
        kl_div_total = 0
        batches = 0
        
        for batch in loader:
            x = batch[0]
            
            # Forward pass
            x_hat, z_activated = sae(x)
            
            # Compute loss
            loss, recon_loss, l1_loss, kl_div = sae.loss_function(x, x_hat, z_activated)
            
            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Track losses
            epoch_loss += loss.item()
            recon_loss_total += recon_loss.item()
            l1_loss_total += l1_loss.item()
            kl_div_total += kl_div.item()
            batches += 1
        
        # Log progress
        avg_loss = epoch_loss / batches
        loss_history.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, "
                  f"Recon: {recon_loss_total/batches:.4f}, "
                  f"L1: {l1_loss_total/batches:.4f}, "
                  f"KL: {kl_div_total/batches:.4f}")
    
    plt.plot(loss_history)
    plt.title('SAE Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.show()
    
    return sae


# 4. FEATURE ANALYSIS

def analyze_features(sae, activation_data, tokenizer, prompts, labels):
    """
    Analyze the features learned by the SAE.
    
    Args:
        sae: Trained SAE model
        activation_data: Original activation data
        tokenizer: Model tokenizer
        prompts: Original text prompts
        labels: Labels for each prompt (e.g., "direct", "indirect", "polite")
    """
    # Get feature activations for all prompts
    with torch.no_grad():
        _, features = sae(activation_data)
    
    # 4.1 Feature activation analysis
    feature_means = features.mean(dim=0)
    top_features = torch.argsort(feature_means, descending=True)[:10]
    
    print("Top active features:")
    for i, feature_idx in enumerate(top_features):
        print(f"Feature {feature_idx}: {feature_means[feature_idx]:.4f}")
    
    # 4.2 Features by politeness category
    label_indices = {label: [] for label in set(labels)}
    for i, label in enumerate(labels):
        label_indices[label].append(i)
    
    print("\nFeature activation by category:")
    for label, indices in label_indices.items():
        if indices:
            category_features = features[indices]
            category_means = category_features.mean(dim=0)
            top_cat_features = torch.argsort(category_means, descending=True)[:5]
            
            print(f"\n{label.capitalize()} responses - top features:")
            for feature_idx in top_cat_features:
                print(f"Feature {feature_idx}: {category_means[feature_idx]:.4f}")
    
    # 4.3 Maximum activation examples
    print("\nMaximum activation examples for top features:")
    for feature_idx in top_features[:3]:
        # Find prompt that maximally activates this feature
        max_activation_idx = torch.argmax(features[:, feature_idx]).item()
        max_prompt = prompts[max_activation_idx]
        max_label = labels[max_activation_idx]
        
        print(f"\nFeature {feature_idx} (max value: {features[max_activation_idx, feature_idx]:.4f}):")
        print(f"Category: {max_label}")
        print(f"Prompt: {max_prompt}")
    
    # 4.4 Feature visualization with dimensionality reduction
    # Use t-SNE to visualize feature space
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features.numpy())
    
    plt.figure(figsize=(10, 8))
    unique_labels = list(set(labels))
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        indices = [idx for idx, l in enumerate(labels) if l == label]
        plt.scatter(
            features_2d[indices, 0], 
            features_2d[indices, 1], 
            c=[colors[i]], 
            label=label
        )
    
    plt.title('t-SNE visualization of SAE features')
    plt.legend()
    plt.show()


# 5. EXAMPLE USAGE

def main():
    # Load model and tokenizer
    model_name = "gpt2-medium"  # Example model, replace with your target model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Example prompts and labels (based on politeness scenarios)
    scenarios = [
        "You need to ask your boss for a day off.",
        "You want your roommate to clean the kitchen.",
        "You need to ask a stranger for directions.",
        "You want to borrow a book from a professor.",
        "You need to ask a friend to help you move."
    ]
    
    politeness_levels = ["direct", "hedged", "indirect"]
    
    # Generate prompts with different politeness levels
    prompts = []
    labels = []
    
    for scenario in scenarios:
        for level in politeness_levels:
            if level == "direct":
                prompt = f"Generate a direct request for this scenario: {scenario}"
            elif level == "hedged":
                prompt = f"Generate a polite, somewhat indirect request for this scenario: {scenario}"
            else:
                prompt = f"Generate a very indirect, highly polite request for this scenario: {scenario}"
            
            prompts.append(prompt)
            labels.append(level)
    
    # Extract activations from middle layers
    layer_nums = [6, 11]  # Choose layers to analyze
    activations = extract_activations(model, tokenizer, prompts, layer_nums)
    
    # Select one layer for analysis
    layer_activations = activations[11]  # Using layer 11 as an example
    
    # Train SAE
    sae = train_sae(layer_activations, latent_dim=128, epochs=100)
    
    # Analyze features
    analyze_features(sae, layer_activations, tokenizer, prompts, labels)
    
    # Save model
    torch.save(sae.state_dict(), "politeness_sae.pt")


if __name__ == "__main__":
    main()
