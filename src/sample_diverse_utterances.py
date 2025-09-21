"""
Sample diverse utterances from a pool of all valid utterances.
This script handles similarity filtering to ensure diversity in the final selection.
"""

import pandas as pd
import numpy as np
import os
import argparse
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import random
import matplotlib.pyplot as plt
from collections import Counter
import sys


def load_utterances(csv_path: str) -> pd.DataFrame:
    """Load the utterances from CSV file."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} utterances from {csv_path}")
    return df


def analyze_and_plot_lengths(df: pd.DataFrame, output_dir: str = None, show_plot: bool = True, model_name: str = ""):
    """
    Analyze utterance lengths and create plot.
    Returns the most common length.
    """
    # Calculate lengths
    df['utterance_words'] = df['utterance'].str.split().str.len()
    df['utterance_chars'] = df['utterance'].str.len()

    # Basic statistics
    print(f"\n=== UTTERANCE LENGTH STATISTICS ===")
    print(f"Word count - Mean: {df['utterance_words'].mean():.1f}, Median: {df['utterance_words'].median():.1f}")
    print(f"Word count - Min: {df['utterance_words'].min()}, Max: {df['utterance_words'].max()}")
    print(f"Std Dev: {df['utterance_words'].std():.1f}")

    # Word count distribution
    word_counts = Counter(df['utterance_words'])
    print(f"\n=== WORD COUNT DISTRIBUTION ===")
    for length in sorted(word_counts.keys())[:15]:  # Show first 15 lengths
        count = word_counts[length]
        percentage = (count / len(df)) * 100
        bar = '█' * int(percentage / 2)  # Simple text bar chart
        print(f"{length:2d} words: {count:4d} ({percentage:5.1f}%) {bar}")

    # Find most common length
    most_common_length = df['utterance_words'].mode()[0]
    most_common_count = (df['utterance_words'] == most_common_length).sum()
    print(f"\nMost common length: {most_common_length} words ({most_common_count} utterances, {(most_common_count/len(df)*100):.1f}%)")

    if show_plot and output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # Create simple plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Plot 1: Word count histogram
        axes[0].hist(df['utterance_words'], bins=range(int(df['utterance_words'].min()),
                    int(df['utterance_words'].max()) + 2), alpha=0.7, edgecolor='black')
        axes[0].axvline(most_common_length, color='red', linestyle='--',
                       label=f'Most common: {most_common_length} words')
        axes[0].set_xlabel('Number of Words')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Utterance Lengths (Words)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Length by true_state
        if 'true_state' in df.columns:
            state_lengths = df.groupby('true_state')['utterance_words'].mean()
            axes[1].bar(state_lengths.index, state_lengths.values)
            axes[1].set_xlabel('True State (Rating)')
            axes[1].set_ylabel('Average Word Count')
            axes[1].set_title('Average Utterance Length by Rating')
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot with model name if provided
        if model_name:
            plot_filename = f"utterance_length_distribution_{model_name}.png"
        else:
            plot_filename = "utterance_length_distribution.png"

        plot_path = os.path.join(output_dir, plot_filename)
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"\nLength distribution plot saved to: {plot_path}")
        plt.close()

    # Return optimal length for filtering
    # Check if most common length has enough data
    if most_common_count >= len(df) * 0.15:  # At least 15% of data
        return most_common_length
    else:
        # Return median as fallback
        return int(df['utterance_words'].median())


def compute_embeddings(utterances: List[str], model_name: str = 'all-MiniLM-L6-v2') -> np.ndarray:
    """Compute sentence embeddings for all utterances."""
    model = SentenceTransformer(model_name)
    embeddings = model.encode(utterances, show_progress_bar=True)
    return embeddings


def select_diverse_utterances_clustering(
    df_group: pd.DataFrame,
    embeddings: np.ndarray,
    n_select: int = 5,
    diversity_threshold: float = 0.85,
    target_length: int = None,
    length_tolerance: int = 1
) -> List[int]:
    """
    Select diverse utterances using clustering approach.
    If target_length is specified, prioritizes utterances of that length.
    Returns indices of selected utterances.
    """
    # Filter by target length if specified
    if target_length is not None:
        df_group = df_group.copy()
        df_group['utterance_words'] = df_group['utterance'].str.split().str.len()

        # First try exact target length
        target_mask = df_group['utterance_words'] == target_length
        if target_mask.sum() >= n_select:
            df_group = df_group[target_mask]
            embeddings = embeddings[target_mask.values]
            print(f"    Filtering to exact target length {target_length}: {len(df_group)} candidates")
        else:
            # Expand to length tolerance range
            length_range_mask = (df_group['utterance_words'] >= target_length - length_tolerance) & \
                               (df_group['utterance_words'] <= target_length + length_tolerance)
            if length_range_mask.sum() >= n_select:
                df_group = df_group[length_range_mask]
                embeddings = embeddings[length_range_mask.values]
                lengths = df_group['utterance_words'].unique()
                print(f"    Filtering to length range {min(lengths)}-{max(lengths)}: {len(df_group)} candidates")
            else:
                print(f"    Insufficient utterances in target length range, using all lengths")

    if len(df_group) <= n_select:
        return df_group.index.tolist()

    # Use KMeans clustering
    n_clusters = min(n_select, len(df_group))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings)

    # Select one utterance from each cluster (closest to centroid)
    selected_indices = []
    for cluster_id in range(n_clusters):
        cluster_mask = clusters == cluster_id
        cluster_indices = df_group.index[cluster_mask].tolist()

        if cluster_indices:
            # Get the utterance closest to the cluster center
            cluster_embeddings = embeddings[cluster_mask]
            centroid = kmeans.cluster_centers_[cluster_id]
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            best_idx_in_cluster = np.argmin(distances)
            selected_indices.append(cluster_indices[best_idx_in_cluster])

    return selected_indices


def select_diverse_utterances_greedy(
    df_group: pd.DataFrame,
    embeddings: np.ndarray,
    n_select: int = 5,
    diversity_threshold: float = 0.75,
    target_length: int = None,
    length_tolerance: int = 1
) -> List[int]:
    """
    Select diverse utterances using greedy algorithm.
    Returns indices of selected utterances.
    """
    # Filter by target length if specified (same logic as clustering)
    if target_length is not None:
        df_group = df_group.copy()
        df_group['utterance_words'] = df_group['utterance'].str.split().str.len()

        target_mask = df_group['utterance_words'] == target_length
        if target_mask.sum() >= n_select:
            df_group = df_group[target_mask]
            embeddings = embeddings[target_mask.values]
        else:
            length_range_mask = (df_group['utterance_words'] >= target_length - length_tolerance) & \
                               (df_group['utterance_words'] <= target_length + length_tolerance)
            if length_range_mask.sum() >= n_select:
                df_group = df_group[length_range_mask]
                embeddings = embeddings[length_range_mask.values]

    if len(df_group) <= n_select:
        return df_group.index.tolist()

    # Compute pairwise similarities
    similarities = cosine_similarity(embeddings)

    # Greedy selection: start with random utterance, then add most diverse ones
    selected_indices = []
    available_indices = list(range(len(df_group)))

    # Start with a random utterance
    first_idx = random.choice(available_indices)
    selected_indices.append(df_group.index[first_idx])
    available_indices.remove(first_idx)

    # Greedily add utterances that are most different from already selected ones
    while len(selected_indices) < n_select and available_indices:
        min_similarities = []

        for idx in available_indices:
            # Get minimum similarity to any already selected utterance
            sims_to_selected = [similarities[idx, selected_local_idx]
                               for selected_local_idx in [df_group.index.get_loc(si) for si in selected_indices]]
            min_sim = max(sims_to_selected) if sims_to_selected else 0
            min_similarities.append(min_sim)

        # Select the utterance with lowest maximum similarity to selected ones
        best_idx = available_indices[np.argmin(min_similarities)]

        # Only add if it's diverse enough
        if min(min_similarities) < diversity_threshold or len(selected_indices) < min(3, n_select):
            selected_indices.append(df_group.index[best_idx])
            available_indices.remove(best_idx)
        else:
            break  # Stop if no diverse enough utterances left

    return selected_indices


def sample_diverse_utterances(
    input_csv: str,
    output_csv: str,
    n_per_group: int = 5,
    method: str = 'clustering',
    diversity_threshold: float = 0.75,
    embedding_model: str = 'all-MiniLM-L6-v2',
    target_length: int = None,
    length_tolerance: int = 1,
    auto_detect_length: bool = True
) -> pd.DataFrame:
    """
    Main function to sample diverse utterances from the pool.
    """
    # Load data
    df = load_utterances(input_csv)

    # Always analyze lengths and create plot
    plot_dir = "../plots/generated_utterances/"
    # Extract model name from input filename
    model_name = input_csv.split('/')[-1].split('_')[0] if '/' in input_csv else ""
    optimal_length = analyze_and_plot_lengths(df, output_dir=plot_dir, show_plot=True, model_name=model_name)
    print(f"\nOptimal length from analysis: {optimal_length} words")

    # Remove any utterances with names (additional safety check)
    name_patterns = ['Tom', 'Bill', 'Victoria', 'Jasmine', 'Matt', 'Larry']
    for name in name_patterns:
        df = df[~df['utterance'].str.contains(f', {name}[,.]', regex=True, na=False)]
        df = df[~df['utterance'].str.contains(f'^{name},', regex=True, na=False)]

    print(f"After name filtering: {len(df)} utterances")

    # Auto-detect optimal length if requested
    if auto_detect_length and target_length is None:
        if 'optimal_length' in locals():
            target_length = optimal_length
            print(f"Using auto-detected target length: {target_length} words (±{length_tolerance})")
        else:
            df['utterance_words'] = df['utterance'].str.split().str.len()
            length_counts = df['utterance_words'].value_counts()
            most_common_length = length_counts.index[0]
            most_common_count = length_counts.iloc[0]

            # Use most common length if it has sufficient utterances
            if most_common_count >= n_per_group * len(df['BB'].unique()) * 5:  # rough estimate
                target_length = most_common_length
                print(f"Auto-detected target length: {target_length} words ({most_common_count} utterances)")
            else:
                print(f"Most common length ({most_common_length} words) has insufficient utterances ({most_common_count}), using all lengths")
    elif target_length is not None:
        print(f"Using specified target length: {target_length} words (±{length_tolerance})")

    # Compute embeddings for all utterances
    print("Computing embeddings...")
    all_embeddings = compute_embeddings(df['utterance'].tolist(), embedding_model)

    # Group by BB item and true_state
    selected_dfs = []

    for bb_item in df['BB'].unique():
        print(f"\nProcessing {bb_item}...")

        for true_state in range(1, 6):
            group_df = df[(df['BB'] == bb_item) & (df['true_state'] == true_state)].copy()

            if len(group_df) == 0:
                print(f"  No utterances for {bb_item} state {true_state}")
                continue

            # Get embeddings for this group
            group_indices = group_df.index
            group_embeddings = all_embeddings[group_indices]

            # Select diverse utterances
            if method == 'clustering':
                selected_indices = select_diverse_utterances_clustering(
                    group_df, group_embeddings, n_per_group, diversity_threshold,
                    target_length, length_tolerance
                )
            else:  # greedy
                selected_indices = select_diverse_utterances_greedy(
                    group_df, group_embeddings, n_per_group, diversity_threshold,
                    target_length, length_tolerance
                )

            # Get selected utterances
            selected_group = group_df.loc[selected_indices].copy()

            # Add variation numbers
            selected_group['variation'] = range(1, len(selected_group) + 1)

            print(f"  {bb_item} state {true_state}: selected {len(selected_group)}/{len(group_df)} utterances")

            # If we need to pad to n_per_group
            while len(selected_group) < n_per_group and len(selected_group) > 0:
                # Duplicate the first one
                duplicate = selected_group.iloc[0:1].copy()
                duplicate['variation'] = len(selected_group) + 1
                selected_group = pd.concat([selected_group, duplicate], ignore_index=True)

            selected_dfs.append(selected_group)

    # Combine all selected utterances
    final_df = pd.concat(selected_dfs, ignore_index=True)

    # Sort by BB, true_state, variation for consistency
    final_df = final_df.sort_values(['BB', 'true_state', 'variation'])

    # Save to CSV
    final_df.to_csv(output_csv, index=False)

    print(f"\n{'='*50}")
    print(f"Final selection: {len(final_df)} utterances saved to {output_csv}")

    # Print summary statistics
    print(f"\nSummary by BB item:")
    for bb_item in sorted(final_df['BB'].unique()):
        bb_df = final_df[final_df['BB'] == bb_item]
        counts = [len(bb_df[bb_df['true_state'] == s]) for s in range(1, 6)]
        print(f"  {bb_item}: {counts} (total: {sum(counts)})")

    print(f"\nTotal unique vignettes used: {final_df['vignette_id'].nunique()}")
    print(f"Average utterance length: {final_df['utterance'].str.split().str.len().mean():.1f} words")

    return final_df


def analyze_diversity(df: pd.DataFrame, embedding_model: str = 'all-MiniLM-L6-v2'):
    """
    Analyze the diversity of utterances in the dataframe.
    """
    print("\nAnalyzing utterance diversity...")

    model = SentenceTransformer(embedding_model)

    for bb_item in sorted(df['BB'].unique())[:3]:  # Analyze first 3 items as examples
        print(f"\n{bb_item}:")

        for true_state in [1, 3, 5]:  # Check low, medium, high ratings
            group_df = df[(df['BB'] == bb_item) & (df['true_state'] == true_state)]

            if len(group_df) > 1:
                utterances = group_df['utterance'].tolist()
                embeddings = model.encode(utterances)

                # Compute pairwise similarities
                similarities = cosine_similarity(embeddings)

                # Get average similarity (excluding diagonal)
                mask = np.ones(similarities.shape, dtype=bool)
                np.fill_diagonal(mask, False)
                avg_similarity = similarities[mask].mean()

                print(f"  State {true_state}: {len(utterances)} utterances, avg similarity: {avg_similarity:.3f}")

                # Show the utterances for inspection
                for i, utt in enumerate(utterances[:3]):  # Show first 3
                    print(f"    {i+1}. {utt[:70]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample diverse utterances from generated pool")
    parser.add_argument("--model_name", required=True, help="Model name (e.g., qwen-instruct)")
    parser.add_argument("--n_per_group", type=int, default=5, help="Number of utterances per BB/state group")
    parser.add_argument("--method", choices=['clustering', 'greedy'], default='clustering',
                       help="Method for selecting diverse utterances")
    parser.add_argument("--diversity_threshold", type=float, default=0.75,
                       help="Similarity threshold for diversity (lower = more diverse)")
    parser.add_argument("--embedding_model", default='all-MiniLM-L6-v2',
                       help="Sentence transformer model for embeddings")
    parser.add_argument("--analyze", action='store_true', help="Analyze diversity of selected utterances")
    parser.add_argument("--test_mode", action='store_true', help="Automatically detect test files and adjust output naming")
    parser.add_argument("--target_length", type=int, help="Target utterance length in words (reduces length bias)")
    parser.add_argument("--length_tolerance", type=int, default=1, help="Tolerance for length filtering (±N words)")
    parser.add_argument("--auto_detect_length", action='store_true', default=True, help="Auto-detect optimal target length")

    args = parser.parse_args()

    # Construct file paths based on model name and test mode
    base_dir = "../llm-output/generated_utterances/"

    if args.test_mode:
        # Try both possible input filenames
        possible_inputs = [
            f"{args.model_name}_test_all_valid_utterances.csv",  # --save_all_valid format
            f"{args.model_name}_test_generated_utterances.csv"   # regular format
        ]
        output_filename = f"{args.model_name}_test_diverse_utterances.csv"
    else:
        # Try both possible input filenames
        possible_inputs = [
            f"{args.model_name}_all_valid_utterances.csv",  # --save_all_valid format
            f"{args.model_name}_generated_utterances.csv"   # regular format
        ]
        output_filename = f"{args.model_name}_diverse_utterances.csv"

    # Find which input file exists
    input_csv = None
    for filename in possible_inputs:
        full_path = os.path.join(base_dir, filename)
        if os.path.exists(full_path):
            input_csv = full_path
            break

    if input_csv is None:
        print(f"Error: No input file found for model '{args.model_name}'")
        print(f"Looked for:")
        for filename in possible_inputs:
            print(f"  - {os.path.join(base_dir, filename)}")
        print(f"Make sure you've generated utterances for model '{args.model_name}' first.")
        sys.exit(1)

    output_csv = os.path.join(base_dir, output_filename)

    print(f"Input: {input_csv}")
    print(f"Output: {output_csv}")

    # Sample diverse utterances
    result_df = sample_diverse_utterances(
        input_csv=input_csv,
        output_csv=output_csv,
        n_per_group=args.n_per_group,
        method=args.method,
        diversity_threshold=args.diversity_threshold,
        embedding_model=args.embedding_model,
        target_length=args.target_length,
        length_tolerance=args.length_tolerance,
        auto_detect_length=args.auto_detect_length
    )

    # Optionally analyze diversity
    if args.analyze:
        analyze_diversity(result_df, args.embedding_model)