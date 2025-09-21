"""
Simple utterance generator that creates natural responses for your existing pipeline.
Use this to replace the 8 canned utterances with model-generated ones.
"""

import pandas as pd
import os
import random
import re
from typing import List
from models import Model
import argparse
import torch
from lmformatenforcer import JsonSchemaParser
from pydantic import BaseModel
from typing import List as TypingList


class UtteranceResponse(BaseModel):
    utterances: TypingList[str]


def generate_freeform_hf_batch_with_format_enforcement(model, prompts: list, batch_size: int = 4) -> list:
    """
    Batch generation for HF models with format enforcement for utterance generation.
    """
    import torch
    from tqdm import tqdm
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

    all_responses = []

    # Create format enforcer and prefix function
    parser = JsonSchemaParser(UtteranceResponse.model_json_schema())
    prefix_function = build_transformers_prefix_allowed_tokens_fn(model.tokenizer, parser)

    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating utterances with format enforcement"):
        batch_prompts = prompts[i:i + batch_size]

        # Tokenize batch
        inputs = model.tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        if hasattr(model.model, 'device'):
            inputs = {k: v.to(model.model.device) for k, v in inputs.items()}

        # Generate batch with format enforcement
        with torch.no_grad():
            outputs = model.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=model.tokenizer.pad_token_id or model.tokenizer.eos_token_id,
                eos_token_id=model.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                prefix_allowed_tokens_fn=prefix_function  # Add format enforcement
            )

        # Decode each output
        for j, output in enumerate(outputs):
            input_length = inputs['input_ids'].shape[1]
            generated_text = model.tokenizer.decode(
                output[input_length:],
                skip_special_tokens=True
            )
            all_responses.append(generated_text.strip())

    return all_responses


def generate_freeform_hf_batch(model, prompts: list, batch_size: int = 4) -> list:
    """
    Batch generation for HF models for much faster processing.
    """
    import torch
    from tqdm import tqdm

    all_responses = []

    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating in batches"):
        batch_prompts = prompts[i:i + batch_size]

        # Tokenize batch
        inputs = model.tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        if hasattr(model.model, 'device'):
            inputs = {k: v.to(model.model.device) for k, v in inputs.items()}

        # Generate batch
        with torch.no_grad():
            outputs = model.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=model.tokenizer.pad_token_id or model.tokenizer.eos_token_id,
                eos_token_id=model.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1
            )

        # Decode each output
        for j, output in enumerate(outputs):
            input_length = inputs['input_ids'].shape[1]
            generated_text = model.tokenizer.decode(
                output[input_length:],
                skip_special_tokens=True
            )
            all_responses.append(generated_text.strip())

    return all_responses


def create_prompt_template(vignette: str, speaker: str, listener: str) -> str:
    """Create a consistent prompt template for utterance generation with JSON format."""

    return f"""You will be given a scenario that involves a speaker and a listener. The scenario describes the speaker's feelings toward some performance or product (e.g., a poem recital), on a scale from 1 to 5 stars (e.g., 2 out of 5 stars) -- this is the true state of the speaker's feelings.

    Your job is to simulate the speaker and generate exactly 5 different natural utterances that the speaker might say to the listener.

    IMPORTANT RULES:
    1. Return ONLY a JSON object with an "utterances" array containing exactly 5 strings
    2. Each utterance must be a complete sentence (at least 4-8 words)
    3. Do NOT include any meta-text, explanations, or commentary
    4. NEVER include ANY names in the utterances - not the speaker's name ({speaker}), not the listener's name ({listener}), not any names at all
    5. Do NOT include ratings, stars, or numbers in the utterances
    6. Make each utterance sound natural and conversational
    7. End each utterance with a period
    8. Vary the utterances - they should express similar sentiment but using different words and structures

    These are examples of GOOD utterances (complete thoughts, no names):
    - "It was quite dry and the flavor was bland."
    - "The texture wasn't what I was expecting."
    - "It's decent but lacks some depth and creativity."
    - "Your work shows real promise and potential."
    - "Absolutely beautiful composition with amazing melody."

    These are examples of BAD utterances (contain names or are incomplete):
    - "Tom, that was really good." (contains name)
    - "I really enjoyed it, Jasmine." (contains name)
    - "Your poem captured the essence beautifully, Victoria." (contains name)
    - "could say" (fragment)
    - "It was." (too short)

    Here is the scenario:
    {vignette}

    Question: What is something the speaker might say to the listener? (Remember: NO NAMES in the utterance)

    Response (JSON format): """


def parse_json_utterances(response: str, max_words: int = 12) -> list:
    """
    Parse utterances from JSON format response.
    Returns list of cleaned utterances.
    """
    import json
    
    try:
        # Try to parse as JSON
        data = json.loads(response.strip())
        if isinstance(data, dict) and 'utterances' in data:
            utterances = data['utterances']
        elif isinstance(data, list):
            utterances = data
        else:
            # Fallback to old parsing method
            return parse_and_clean_utterances(response, max_words)
    except json.JSONDecodeError:
        # Fallback to old parsing method
        return parse_and_clean_utterances(response, max_words)
    
    cleaned = []
    for utterance in utterances:
        if isinstance(utterance, str):
            clean = clean_single_utterance(utterance.strip(), max_words)
            if clean and is_valid_utterance(clean):
                cleaned.append(clean)
    
    return cleaned


def parse_and_clean_utterances(response: str, max_words: int = 12) -> list:
    """
    Parse multiple utterances from numbered list format (1. 2. 3.).
    Returns list of cleaned utterances.
    """
    # Extract utterances from numbered lists (1. 2. 3.)
    numbered_pattern = r'(?:^|\n)\s*\d+\.\s*([^\n]+?)(?=\s*\d+\.|$)'
    numbered_matches = re.findall(numbered_pattern, response, re.MULTILINE | re.DOTALL)

    if numbered_matches:
        utterances = numbered_matches
    else:
        # Fallback: treat entire response as single utterance
        utterances = [response.strip()]

    cleaned = []
    for utterance in utterances:
        clean = clean_single_utterance(utterance.strip(), max_words)
        if clean and is_valid_utterance(clean):
            cleaned.append(clean)

    return cleaned


def clean_single_utterance(utterance: str, max_words: int = 50) -> str:
    """
    Aggressively clean a single utterance, removing all meta-commentary and artifacts.
    """
    # Basic cleanup
    utterance = utterance.strip()

    # Remove model tokens and meta-text prefixes
    model_tokens = [r'<s>', r'</s>', r'\[INST\]', r'\[/INST\]', r'<<SYS>>', r'<</SYS>>']
    for token in model_tokens:
        utterance = re.sub(token, '', utterance, flags=re.IGNORECASE)

    # Remove common meta-text prefixes
    prefixes_to_remove = [
        r'^\s*Here are \d+ (?:possible )?utterances?:?\s*',
        r'^\s*Utterance \d+:?\s*',
        r'^\s*\d+\.\s*Utterance:?\s*',
        r'^\s*Bob (?:might |would |could )?says?:?\s*',
        r'^\s*Bob:?\s*',
        r'^\s*Response:?\s*',
        r'^\s*Answer:?\s*',
        r'^\s*\-\s*',  # Leading dash
    ]

    for pattern in prefixes_to_remove:
        utterance = re.sub(pattern, '', utterance, flags=re.IGNORECASE)

    # Remove quotes and clean whitespace
    utterance = utterance.strip('"\' ').strip()
    utterance = ' '.join(utterance.split())

    # CRITICAL FIX: Split on first period followed by space or another period to handle malformed utterances
    # This handles cases like "It was good. .Human: What did you think?"
    # or "The flavor was nice. .You are given a comment..."
    period_split = re.split(r'\.\s*\.', utterance, maxsplit=1)
    if len(period_split) > 1:
        # Take only the first part before the double period
        utterance = period_split[0].strip()
    else:
        # Also split on single period followed by capital letter or "Human:"
        single_period_split = re.split(r'\.\s+(?:[A-Z]|Human:|Assistant:|You are|What is)', utterance, maxsplit=1)
        if len(single_period_split) > 1:
            utterance = single_period_split[0].strip()

    # Add period if missing
    if utterance and not utterance[-1] in '.!?':
        utterance += '.'

    return utterance


def is_valid_utterance(utterance: str) -> bool:
    """
    Check if an utterance is valid (complete thought, not just fragments).
    """
    # Remove quotes and extra whitespace
    clean_utt = utterance.strip('"\' ').strip()

    # Must have at least 3 words
    words = clean_utt.split()
    if len(words) < 3:
        return False

    # Reject if it's just numbers or symbols
    if re.match(r'^[\d\s\.\-\+\*]+$', clean_utt):
        return False

    # Reject if it contains obvious meta-text indicators or names
    meta_indicators = [
        'utterance', 'bob might say', 'john might say', 'here are', 'possible',
        'out of 5', 'out of', 'star', 'rating', 'response', 'answer', 'do not include',
        'human:', 'assistant:', 'you are given', 'available sentiments',
        'write only', 'generate a sentiment', 'what is something',
        # Add common names from the dataset to reject
        'tom,', 'bill,', 'victoria,', 'jasmine,', 'matt,', 'larry,',
        ', tom.', ', bill.', ', victoria.', ', jasmine.', ', matt.', ', larry.',
        ', tom!', ', bill!', ', victoria!', ', jasmine!', ', matt!', ', larry!'
    ]
    clean_lower = clean_utt.lower()
    for indicator in meta_indicators:
        if indicator in clean_lower:
            return False

    # Reject if it's just incomplete fragments
    fragment_patterns = [
        r'^[\-\*]\s*$',  # Just dashes or asterisks
        r'^\d+\.$',      # Just "1." etc
        r'^[IYou]+\s*\.$',  # Just "I." or "You."
        r'^[:\-"\s]+$', # Just punctuation
    ]

    # Check for incomplete sentences (ends with incomplete word or dangling preposition)
    incomplete_endings = [
        r'\s+a$', r'\s+an$', r'\s+the$', r'\s+to$', r'\s+of$', r'\s+for$',
        r'\s+with$', r'\s+in$', r'\s+on$', r'\s+at$', r'\s+by$', r'\s+was$',
        r'\s+were$', r'\s+is$', r'\s+are$', r'\s+had$', r'\s+has$', r'\s+have$',
        r'\s+but$', r'\s+and$', r'\s+or$', r'\s+so$', r'\s+it$', r'\s+I$',
        r'\s+you$', r'\s+he$', r'\s+she$', r'\s+they$', r'\s+that$', r'\s+which$',
        r'\s+really$', r'\s+quite$', r'\s+very$', r'\s+more$', r'\s+most$',
        r'\s+some$', r'\s+any$', r'\s+could$', r'\s+would$', r'\s+should$',
        r'\s+bit$', r'\s+lot$'
    ]

    # Check for incomplete endings
    for pattern in incomplete_endings:
        if re.search(pattern, clean_utt, re.IGNORECASE):
            return False

    for pattern in fragment_patterns:
        if re.match(pattern, clean_utt):
            return False

    return True


def generate_responses(model, prompts: list, temperature: float = 0.7, use_format_enforcement: bool = True, batch_size: int = 16) -> list:
    """Generate responses using either HF or API models."""
    if model.model_type == "hf":
        if use_format_enforcement:
            return generate_freeform_hf_batch_with_format_enforcement(model, prompts, batch_size=batch_size)
        else:
            return generate_freeform_hf_batch(model, prompts, batch_size=batch_size)
    else:
        # For API models, process individually
        responses = []
        from tqdm import tqdm
        for prompt in tqdm(prompts, desc="Generating API responses"):
            api_responses, _ = model.generate(
                model_name=model.model_name,
                model_path=model.model_path if hasattr(model, 'model_path') else None,
                messages=[prompt],
                temp=temperature,
                mc_options=["a"],
                max_tokens=200,
                n=1
            )
            responses.append(api_responses[0] if api_responses else "")
        return responses


def generate_utterances_for_existing_pipeline(
    model,
    csv_path: str,
    output_dir: str = "../llm-output/generated_utterances/",
    model_name: str = "model",
    save_all_valid: bool = True,
    test_mode: bool = False
) -> pd.DataFrame:
    """
    Generate natural utterances with full metadata for each scenario.
    If save_all_valid=True, saves all valid utterances without limiting to 5 per state.
    If test_mode=True, only generates utterances for 3 BB items (for quick testing).
    No retry logic - generates sufficient utterances upfront for faster processing.
    """
    from tqdm import tqdm
    os.makedirs(output_dir, exist_ok=True)

    # Load all scenarios
    df = pd.read_csv(csv_path)
    df_third = df[df['framing'] == 'third'].copy()

    print("Preparing prompts...")

    # Get unique BB items (should be 13)
    unique_bb_items = df_third['BB'].unique()
    print(f"Found {len(unique_bb_items)} unique BB items: {sorted(unique_bb_items)}")

    # In test mode, only use first 3 items
    if test_mode:
        unique_bb_items = sorted(unique_bb_items)[:3]
        print(f"TEST MODE: Using only {len(unique_bb_items)} items: {unique_bb_items}")

    # Dictionary to track utterances per BB item and true_state
    utterance_tracker = {bb: {state: [] for state in range(1, 6)} for bb in unique_bb_items}

    # If saving all valid utterances, use a different structure
    all_valid_utterances = [] if save_all_valid else None

    # Prepare all prompts and metadata first
    all_prompts = []
    all_metadata = []

    for bb_item in unique_bb_items:
        print(f"Generating utterances for {bb_item}...")

        # Generate more utterances for each true_state to ensure we have enough good ones
        for true_state in [1, 2, 3, 4, 5]:
            # Get scenarios for this BB item and true_state combination
            matching_scenarios = df_third[(df_third['BB'] == bb_item) & (df_third['true_state'] == true_state)]
            if len(matching_scenarios) == 0:
                continue

            # Sample up to 8 different vignettes to generate more utterances
            num_to_sample = min(8, len(matching_scenarios))
            sampled_scenarios = matching_scenarios.sample(n=num_to_sample, random_state=42)

            # Generate one utterance from each sampled scenario
            for i, (_, scenario) in enumerate(sampled_scenarios.iterrows()):
                base_vignette = scenario['vignette']
                vignette_id = scenario['vignette_id']
                speaker = scenario['SP']  # Use actual speaker name from CSV
                listener = scenario['LS']  # Use actual listener name from CSV

                prompt = create_prompt_template(base_vignette, speaker, listener)

                all_prompts.append(prompt)
                all_metadata.append({
                    'vignette_id': vignette_id,
                    'model_name': model_name,
                    'true_state': true_state,
                    'BB': bb_item,
                    'SP': speaker,
                    'LS': listener,
                    'framing': 'third',
                    'variation': i + 1  # Track which variation this is
                })

    # Generate all responses at once
    print(f"Generating initial {len(all_prompts)} utterances with batch size {args.batch_size if 'batch_size' in args else 16}...")
    responses = generate_responses(model, all_prompts, batch_size=args.batch_size if 'batch_size' in args else 16)

    # Process responses and organize by BB item and true_state
    for metadata, response in zip(all_metadata, responses):
        # Parse multiple utterances from each response (try JSON first, fallback to numbered list)
        utterances = parse_json_utterances(response)
        bb_item = metadata['BB']
        true_state = metadata['true_state']

        # Add each valid utterance
        for i, utterance in enumerate(utterances):
            utt_metadata = metadata.copy()
            utt_metadata['utterance'] = utterance

            if save_all_valid:
                # Save all valid utterances with unique IDs
                utt_metadata['utterance_id'] = f"{bb_item}_{true_state}_{metadata['variation']}_{i+1}"
                all_valid_utterances.append(utt_metadata)
            else:
                # Original behavior: limit to 5 per state
                if len(utterance_tracker[bb_item][true_state]) < 5:
                    utterance_tracker[bb_item][true_state].append(utt_metadata)

    # No retry logic - we generate enough utterances upfront
    print(f"Generated utterances from {len(all_prompts)} prompts. Skipping retries for faster processing.")

    # Compile final results
    if save_all_valid:
        # Use all valid utterances
        results = all_valid_utterances
        print(f"\nTotal valid utterances generated: {len(results)}")
    else:
        # Original behavior: compile with padding if needed
        results = []
        for bb_item in unique_bb_items:
            for true_state in range(1, 6):
                utterances = utterance_tracker[bb_item][true_state]

                # Pad with duplicates if we don't have exactly 5
                while len(utterances) < 5 and len(utterances) > 0:
                    # Duplicate the first utterance with a new variation number
                    duplicate = utterances[0].copy()
                    duplicate['variation'] = len(utterances) + 1
                    utterances.append(duplicate)

                # Add variation numbers and take exactly 5
                for i, utt in enumerate(utterances[:5]):
                    utt['variation'] = i + 1
                    results.append(utt)

    if not save_all_valid:
        print(f"\nFinal utterance counts:")
        for bb_item in unique_bb_items:
            total = sum(len(utterance_tracker[bb_item][state]) for state in range(1, 6))
            print(f"{bb_item}: {total}/25 utterances")

    # Convert to DataFrame
    results_df = pd.DataFrame(results)

    # Save to CSV
    if test_mode:
        if save_all_valid:
            csv_file = os.path.join(output_dir, f"{model_name}_test_all_valid_utterances.csv")
        else:
            csv_file = os.path.join(output_dir, f"{model_name}_test_generated_utterances.csv")
    else:
        if save_all_valid:
            csv_file = os.path.join(output_dir, f"{model_name}_all_valid_utterances.csv")
        else:
            csv_file = os.path.join(output_dir, f"{model_name}_generated_utterances.csv")
    results_df.to_csv(csv_file, index=False)

    print(f"\nGenerated {len(results_df)} utterance instances saved to {csv_file}")

    if not save_all_valid:
        if test_mode:
            expected = 3 * 5 * 5
            print(f"Expected: {expected} (3 items × 5 ratings × 5 utterances)")
            if len(results_df) != expected:
                print(f"WARNING: Generated {len(results_df)} utterances instead of {expected}")
        else:
            print(f"Expected: 325 (13 items × 5 ratings × 5 utterances)")
            if len(results_df) != 325:
                print(f"WARNING: Generated {len(results_df)} utterances instead of 325")
    else:
        # Group by BB and true_state to show distribution
        print(f"\nUtterance distribution:")
        for bb_item in sorted(results_df['BB'].unique()):
            bb_df = results_df[results_df['BB'] == bb_item]
            counts = [len(bb_df[bb_df['true_state'] == s]) for s in range(1, 6)]
            print(f"{bb_item}: {counts} (total: {sum(counts)})")

    print(f"Scenarios processed: {results_df['vignette_id'].nunique()}")
    print(f"Items (BB): {sorted(results_df['BB'].unique())}")

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", required=True, choices=["hf", "api"])
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--model_path", help="Required for HF models (e.g., meta-llama/Meta-Llama-3.1-8B-Instruct)")
    parser.add_argument("--api_key")
    parser.add_argument("--hf_token")
    parser.add_argument("--csv_path", default="../task-data/politeness-vignettes-third-5stars.csv")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for generation (higher = faster but more memory)")
    parser.add_argument("--save_all_valid", action="store_true", help="Save all valid utterances instead of limiting to 5 per state")
    parser.add_argument("--test_mode", action="store_true", help="Test mode: only generate for a subset of items")
    args = parser.parse_args()

    # Validation
    if args.model_type == "hf" and not args.model_path:
        parser.error("HF models require --model_path")

    print(torch.cuda.is_available())
    print(torch.version.cuda)
    print(torch.backends.cudnn.version())

    # Initialize model
    model = Model(
        cache_dir="/n/holylabs/LABS/ullman_lab/Users/smurthy",
        hf_token=args.hf_token,
        api_key=args.api_key,
        batch_size=10
    )
    print(args.model_type, args.model_name, args.model_path)
    model.initialize_model(args.model_type, args.model_name, args.model_path)

    # Store model_path for generate call
    model.model_path = args.model_path

    # Generate utterances
    utterances = generate_utterances_for_existing_pipeline(
        model=model,
        csv_path=args.csv_path,
        model_name=args.model_name,
        save_all_valid=args.save_all_valid,
        test_mode=args.test_mode
    )