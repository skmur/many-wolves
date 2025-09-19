import torch
import transformers
from huggingface_hub import login
# from datasets import Dataset
from transformers.pipelines.pt_utils import KeyDataset
from tqdm import tqdm
from openai import OpenAI
import anthropic
import math
import time
import numpy as np


class Model:
    def __init__(self, cache_dir=None, hf_token=None, api_key=None, batch_size=None):
        self.cache_dir = cache_dir
        self.hf_token = hf_token
        self.api_key = api_key
        self.batch_size = batch_size
        self.max_new_tokens = 200

         # For HF models
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # For API clients
        self.client = None
        self.model_type = None


    def initialize_model(self, model_type, model_name, model_path):
        if model_type.lower() == "api":
            self.model_type = model_type.lower()
            self.model_name = model_name.lower()

            if not self.api_key:
                raise ValueError("API key required for OpenAI")

            if model_name.lower() in ["openai-chat", "openai-reasoner-low", "openai-reasoner-medium"]:
                self.client = OpenAI(api_key=self.api_key)
            elif model_name.lower() in ["anthropic-chat", "anthropic-reasoner-low", "anthropic-reasoner-medium"]:
                self.client = anthropic.Anthropic(api_key=self.api_key)
            elif model_name.lower() in ["gemini-chat", "gemini-reasoner-low", "gemini-reasoner-medium"]:
                self.client = OpenAI(api_key=self.api_key,base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
            elif model_name.lower() in ["deepseek-chat", "deepseek-reasoner"]:  
                self.client = OpenAI(api_key=self.api_key, base_url="https://api.deepseek.com")
            else:
                raise ValueError(f"initialize_model() received unknown model name: {model_name}")
        
        elif model_type.lower() == "hf":
            self.model_type = model_type.lower()
            self.model_name = model_name.lower()

            if not self.hf_token:
                raise ValueError("HuggingFace token required for LLaMa")
            login(token=self.hf_token)

            self._initialize_hf(model_path)

        else:
            raise ValueError(f"initialize_model() received unknown model type: {model_type}")
            
        
    def _initialize_hf(self, model_path):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path,
                                                                    cache_dir=self.cache_dir,
                                                                    padding_side='left')
        # Set pad token for batch processing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_path,
                                                          device_map="auto",
                                                          torch_dtype=torch.bfloat16,
                                                          cache_dir=self.cache_dir)


    def format_prompt(self, model_name, context, prompt):
        if self.model_type == "api":
            return self._format_api_prompt(model_name, context, prompt)
        elif self.model_type == "hf":
            if model_name.lower() in ["gemma-instruct"]:
                return self._format_gemma_prompt(context, prompt)
            elif model_name.lower() in ["llama-instruct"]:
                return self._format_llamaChat_prompt(context, prompt)
            elif model_name.lower() in ["qwen-instruct"]:
                return self._format_qwen_prompt(context, prompt)
            elif model_name.lower() in ["tulu-sft", "tulu-dpo", "tulu-rlvr"]:
                return self._format_tulu_prompt(context, prompt)
            elif model_name.lower() in ["olmo-sft", "olmo-dpo", "olmo-rlvr"]:
                return self._format_olmo_prompt(context, prompt)
            else:
                raise ValueError(f"HF format_prompt() received unknown model name: {model_name}")
        else:
            raise ValueError(f"format_prompt() received unknown model type: {self.model_type}")
        
    def _format_api_prompt(self, model_name, context, prompt):
        if model_name.lower() in ["deepseek-chat", "deepseek-reasoner", "openai-chat", "openai-reasoner-low", "openai-reasoner-medium", "gemini-chat", "gemini-reasoner-low", "gemini-reasoner-medium"]:
            return [
                # {"role": "system", "content": system_content},
                {"role": "user", "content": f"{context}\n\n{prompt}"}
            ]
        elif model_name.lower() in ["anthropic-chat", "anthropic-reasoner-low", "anthropic-reasoner-medium"]:
            return [{"role": "user", "content": f"{context}\n\n{prompt}"}]
        else:
            raise ValueError(f"API format_prompt() received unknown model name: {model_name}")


    def _format_llamaChat_prompt(self, context, prompt):
        # https://llama.meta.com/docs/model-cards-and-prompt-formats/meta-llama-2/
        if context == "":
            return f"<s>[INST] {prompt} [/INST]"
        else:
            return f"<s>[INST] <<SYS>>\n {context}<</SYS>>\n\n{prompt} [/INST]"

    def _format_gemma_prompt(self, context, prompt):
        if context == "":
            messages = [
                {"role": "user", "content": prompt},
            ]
        else:
            messages = [
                {"role": "user", "content": context + " " + prompt},
            ]

        return self.tokenizer.apply_chat_template(messages, 
                                                  tokenize=False,
                                                  add_generation_prompt=True)

    def _format_qwen_prompt(self, context, prompt):
        if context == "":
            messages = [
                {"role": "user", "content": prompt},
            ]
        else:
            messages = [
                {"role": "user", "content": context + " " + prompt},
            ]

        return self.tokenizer.apply_chat_template(messages, 
                                                  tokenize=False,
                                                  add_generation_prompt=True)

    def _format_tulu_prompt(self, context, prompt):
        if context == "":
            return f"<|user|>\n{prompt}\n<|assistant|>\n"
        else:
            return f"<|user|>\n{context} {prompt}\n<|assistant|>\n"
        
    def _format_olmo_prompt(self, context, prompt):
        if context == "":
            return f"<|endoftext|><|user|>\n{prompt}\n<|assistant|>\n"
        else:
            return f"<|endoftext|><|user|>\n{context} {prompt}\n<|assistant|>\n"
    

    def generate(self, model_name, model_path, messages, temp, mc_options, max_tokens=100, n=10):
        """Generate responses using the specified model."""
        if self.model_type == "api":
            return self._generate_api(messages, model_name, model_path, max_tokens)
        elif self.model_type == "hf":
            return self._generate_hf(messages, temp, mc_options)
        else:
            raise ValueError(f"generate() received unknown model type: {model_name}")
    
    def generate_with_format_enforcement(self, model_name, model_path, messages, temp, mc_options, format_enforcer=None, max_tokens=100, n=10):
        """Generate responses with format enforcement using the specified model."""
        if self.model_type == "api":
            # API models don't support format enforcement yet
            print("Warning: API models don't support format enforcement. Falling back to regular generation.")
            return self._generate_api(messages, model_name, model_path, max_tokens)
        elif self.model_type == "hf":
            if format_enforcer is None:
                print("Warning: No format_enforcer provided. Using regular generation.")
                return self._generate_hf(messages, temp, mc_options)
            return self._generate_hf_with_enforced_format(messages, temp, mc_options, format_enforcer)
        else:
            raise ValueError(f"generate_with_format_enforcement() received unknown model type: {model_name}")
    
    def _generate_hf_with_enforced_format(self, messages, temp, mc_options, format_enforcer):
        """Generate responses with format enforcement using prefix_allowed_tokens_fn."""
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Build prefix function for format enforcement
        prefix_function = build_transformers_prefix_allowed_tokens_fn(self.tokenizer, format_enforcer)

        all_outputs = []
        all_logits = []

        for i in tqdm(range(0, len(messages), self.batch_size), desc="Processing batches with enforced format"):
            # Get current batch
            batch = messages[i:i+self.batch_size]

            # Process each item individually (format enforcement works better this way)
            for batch_idx, single_message in enumerate(batch):
                try:
                    single_input = self.tokenizer(single_message,
                                                  return_tensors="pt",
                                                  truncation=True,
                                                  max_length=100).to(self.device)
                    single_length = single_input.input_ids.shape[1]

                    with torch.no_grad():
                        # Generate with format enforcement using prefix function
                        outputs = self.model.generate(
                            **single_input,
                            do_sample=True,
                            max_new_tokens=self.max_new_tokens,
                            temperature=float(temp) if temp != "default" else None,
                            pad_token_id=self.tokenizer.eos_token_id,
                            return_dict_in_generate=True,
                            output_scores=True,
                            prefix_allowed_tokens_fn=prefix_function
                        )

                        # Get generated sequences
                        sequences = outputs.sequences
                        generated_tokens = sequences[:, single_length:]
                        decoded_output = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
                        all_outputs.append(decoded_output)

                        # Process logits for multiple choice options if needed
                        if mc_options is not None and outputs.scores and len(outputs.scores) > 0:
                            yes_id = self.tokenizer.encode("yes", add_special_tokens=False)[0]
                            no_id = self.tokenizer.encode("no", add_special_tokens=False)[0]

                            # Find position where both yes/no are valid, or fallback to generated token position
                            yes_logit, no_logit = None, None

                            # Strategy 1: Find position where both options are unmasked
                            for pos_idx in range(len(outputs.scores)):
                                logits = outputs.scores[pos_idx][0]
                                y_logit = logits[yes_id].cpu().item()
                                n_logit = logits[no_id].cpu().item()

                                if y_logit != float('-inf') and n_logit != float('-inf'):
                                    yes_logit, no_logit = y_logit, n_logit
                                    break

                            # Strategy 2: Use position where answer token was generated
                            if yes_logit is None:
                                for pos_idx, token_id in enumerate(generated_tokens[0].tolist()):
                                    if token_id in [yes_id, no_id] and pos_idx < len(outputs.scores):
                                        logits = outputs.scores[pos_idx][0]
                                        yes_logit = logits[yes_id].cpu().item()
                                        no_logit = logits[no_id].cpu().item()
                                        break

                            # Compute probabilities if we found logits
                            if yes_logit is not None and (yes_logit != float('-inf') or no_logit != float('-inf')):
                                # Replace -inf with large negative for softmax
                                y_soft = yes_logit if yes_logit != float('-inf') else -1000.0
                                n_soft = no_logit if no_logit != float('-inf') else -1000.0

                                probs = torch.nn.functional.softmax(torch.tensor([y_soft, n_soft]), dim=0)

                                all_logits.append({
                                    "raw_logits": [yes_logit, no_logit],
                                    "normalized_probs": probs.numpy().tolist(),
                                    "generated_answer": decoded_output.strip()
                                })
                            else:
                                # Fallback when no valid logits found
                                all_logits.append({
                                    "raw_logits": [0.0, 0.0],
                                    "normalized_probs": [0.5, 0.5],
                                    "generated_answer": decoded_output.strip()
                                })
                        elif mc_options is not None:
                            all_logits.append({
                                "raw_logits": [0.0, 0.0],
                                "normalized_probs": [0.5, 0.5],
                                "generated_answer": decoded_output.strip()
                            })

                except Exception as e:
                    print(f"Error processing item {batch_idx}: {e}")
                    all_outputs.append("")
                    if mc_options is not None:
                        all_logits.append({
                            "raw_logits": [0.0, 0.0],
                            "normalized_probs": [0.5, 0.5],
                            "generated_answer": ""
                        })

        return all_outputs, all_logits


    def _generate_api(self, messages, model_name, model_path, max_tokens):
        if self.model_name == "openai-chat":
            all_outputs = []
            for i, m in tqdm(enumerate(messages), desc="Generating outputs individually for OpenAI"):
                completion = self.client.chat.completions.create(
                    model=model_path,
                    messages=m,
                    max_tokens=max_tokens
                )
                print(completion.choices[0].message.content)
            
                all_outputs.append(completion.choices[0].message.content)
                # sleep every 10 requests to avoid rate limiting
                if i % 30 == 0:
                    print("Sleeping for 15 seconds to avoid rate limiting...")
                    time.sleep(15)
                
            return all_outputs, None
        
        elif self.model_name in ["openai-reasoner-low", "openai-reasoner-medium"]:
            if self.model_name == "openai-reasoner-low":
                reasoning_effort = "low"
            if self.model_name == "openai-reasoner-medium":
                reasoning_effort = "medium"
                
            all_outputs = []
            for i, m in tqdm(enumerate(messages), desc="Generating outputs individually for OpenAI"):
                response = self.client.responses.create(
                    model=model_path,
                    reasoning={"effort": reasoning_effort},
                    input=m
                )
                print(response.output_text)
                if response.output_text == "":
                    print("Warning: Generated output is empty.")
            
                all_outputs.append(response.output_text)

                if i % 30 == 0:
                    print("Sleeping for 15 seconds to avoid rate limiting...")
                    time.sleep(15)
                
            return all_outputs, None
        
        elif self.model_name in ["anthropic-chat", "anthropic-reasoner-low", "anthropic-reasoner-medium"]:
            if self.model_name == "anthropic-chat":
                thinking_param = {"type": "disabled"}
                num_tokens = max_tokens
            if self.model_name == "anthropic-reasoner-low":
                status = "enabled"
                budget = 1024
                thinking_param = {"type": status, "budget_tokens": budget}
                num_tokens = max_tokens + budget
            if self.model_name == "anthropic-reasoner-medium":
                status = "enabled"
                budget = 8000
                thinking_param = {"type": status, "budget_tokens": budget}
                num_tokens = max_tokens + budget

            print(f"Model name: {model_name}, Total tokens: {num_tokens}")

            all_outputs = []
            for i, m in tqdm(enumerate(messages), desc="Generating outputs individually for Anthropic"):
                response = self.client.messages.create(
                    model=model_path,
                    max_tokens=num_tokens,
                    thinking=thinking_param,
                    messages=m
                )
                print(response.content[1].text)
                
                all_outputs.append(response.content[1].text)
                # sleep every 10 requests to avoid rate limiting
                if i % 10 == 0:
                    print("Sleeping for 15 seconds to avoid rate limiting...")
                    time.sleep(15)  # Sleep to avoid rate limiting
            return all_outputs, None

        elif self.model_name in ["gemini-chat", "gemini-reasoner-low", "gemini-reasoner-medium"]:
            if self.model_name == "gemini-chat":
                reasoning_effort = "none"
            if self.model_name == "gemini-reasoner-low":
                reasoning_effort = "low"
            if self.model_name == "gemini-reasoner-medium":
                reasoning_effort = "medium"
            all_outputs = []
            for i, m in tqdm(enumerate(messages), desc="Generating outputs individually for Gemini-reasoner"):
                response = self.client.chat.completions.create(
                    model=model_path,
                    reasoning_effort=reasoning_effort,
                    messages=m
                )
                print(response.choices[0].message.content)
                all_outputs.append(response.choices[0].message.content)

                if i % 30 == 0:
                    print("Sleeping for 15 seconds to avoid rate limiting...")
                    time.sleep(15)
                
            return all_outputs, None
        
        # deepseek-reasoner doesn't support logprobs
        elif self.model_name in ["deepseek-chat", "deepseek-reasoner"]:
            all_outputs = []
            for m in tqdm(messages, desc="Generating outputs individually for DeepSeek"):
                response = self.client.chat.completions.create(
                    model=model_path,
                    messages=m,
                    temperature=1.3,
                    max_tokens=max_tokens
                )
                answer = response.choices[0].message.content
                all_outputs.append(answer)
            
            return all_outputs, None

        else:
            raise ValueError(f"generate() received unknown model: {self.model_name}")

    def _generate_hf(self, messages, temp, mc_options):
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        all_outputs = []
        all_logits = []
        
        for i in tqdm(range(0, len(messages), self.batch_size), desc="Processing batches"):
            # Get current batch
            batch = messages[i:i+self.batch_size]
            # print(batch[0])
            inputs = self.tokenizer(batch, 
                                    return_tensors="pt",
                                    padding=True,
                                    truncation=True,
                                    max_length=100).to(self.device)
            
            # print(inputs)
            input_lengths = inputs.input_ids.shape[1]
            # Convert option tokens to ids (e.g., "A", "B")
            # Handle case where single letters might not be valid tokens
            option_ids = []
            for opt in mc_options:
                token_id = self.tokenizer.convert_tokens_to_ids(opt)
                if token_id == self.tokenizer.unk_token_id:
                    # Try lowercase version
                    token_id = self.tokenizer.convert_tokens_to_ids(opt.lower())
                if token_id == self.tokenizer.unk_token_id:
                    # Try with special token formatting
                    token_id = self.tokenizer.convert_tokens_to_ids(f" {opt}")
                if token_id == self.tokenizer.unk_token_id:
                    print(f"Warning: Could not find token ID for '{opt}', using unk_token_id")
                option_ids.append(token_id)
                print(f"Token '{opt}' -> ID {token_id}")
                        
            try:
                with torch.no_grad():
                    # Try batch processing first
                    outputs = self.model.generate(
                        **inputs,
                        do_sample=True,
                        max_new_tokens=self.max_new_tokens, 
                        temperature=float(temp) if temp != "default" else None,
                        pad_token_id=self.tokenizer.eos_token_id,
                        return_dict_in_generate=True,
                        output_scores=True
                    )
                    
                    # Get generated sequences
                    sequences = outputs.sequences
                    generated_tokens = sequences[:, input_lengths:]
                    decoded_outputs = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
                    # print if any of the outputs are empty
                    if any(output == "" for output in decoded_outputs):
                        print("Warning: Some generated outputs are empty.")
                    all_outputs.extend(decoded_outputs)
                    
                    # Process logits for multiple choice options
                    if mc_options is not None:
                        batch_logits = []
                        scores = outputs.scores  # This is a tuple of tensors, one for each generation step
                        
                        for batch_idx in range(len(batch)):
                            # Take logits from the first generation step (assuming answer is the first token)
                            first_token_logits = scores[0][batch_idx]  
                            
                            # Extract logits only for the multiple choice options
                            mc_logits = first_token_logits[option_ids]
                            
                            print(f"Batch {batch_idx}: Raw logits for options {mc_options}: {mc_logits.cpu().numpy().tolist()}")

                            # Apply softmax to normalize logits across only the MC options
                            normalized_logits = torch.nn.functional.softmax(mc_logits, dim=0)
                            
                            print(f"Batch {batch_idx}: Normalized probs: {normalized_logits.cpu().numpy().tolist()}")
                            
                            batch_logits.append({
                                "raw_logits": mc_logits.cpu().numpy().tolist(),
                                "normalized_probs": normalized_logits.cpu().numpy().tolist()
                            })
                        
                        all_logits.extend(batch_logits)
                    
            except RuntimeError as e:
                error_message = str(e)
                if "probability tensor contains either `inf`, `nan` or element < 0" in error_message:
                    print(f"Batch processing failed with invalid probability tensor. Falling back to individual processing.")
                    
                    # Fall back to processing each item individually
                    batch_outputs = []
                    batch_logits = [] if mc_options is not None else None
                    
                    for batch_idx, single_input in tqdm(enumerate(batch), total=len(batch), desc="Processing individual items"):
                        try:
                            # Process one input at a time
                            single_input_tensor = self.tokenizer(single_input, 
                                                            return_tensors="pt",
                                                            truncation=True).to(self.device)
                            single_length = single_input_tensor.input_ids.shape[1]
                            
                            with torch.no_grad():
                                single_outputs = self.model.generate(
                                    **single_input_tensor,
                                    do_sample=True,
                                    max_new_tokens=self.max_new_tokens, 
                                    temperature=float(temp) if temp != "default" else None,
                                    pad_token_id=self.tokenizer.eos_token_id,
                                    return_dict_in_generate=True,
                                    output_scores=True
                                )
                                
                                # Get generated sequence
                                single_sequence = single_outputs.sequences
                                single_generated = single_sequence[:, single_length:]
                                decoded_output = self.tokenizer.batch_decode(single_generated, skip_special_tokens=True)[0]
                                if decoded_output == "":
                                    print(f"Warning: Generated output for input {batch_idx} is empty.")
                                batch_outputs.append(decoded_output)
                                
                                # Process logits for multiple choice if needed
                                if mc_options is not None:
                                    single_scores = single_outputs.scores
                                    first_token_logits = single_scores[0][0]  # First token
                                    full_logits = first_token_logits.cpu().numpy()
                                    
                                    # Check if we have masked logits
                                    has_masked_logits = np.any(np.isinf(full_logits))
                                    
                                    if has_masked_logits:
                                        print(f"Individual {batch_idx}: Detected masked logits")
                                        
                                        # Find allowed tokens
                                        valid_indices = ~np.isinf(full_logits)
                                        valid_token_ids = np.where(valid_indices)[0]
                                        
                                        print(f"Individual {batch_idx}: Valid token count: {len(valid_token_ids)}")
                                        
                                        # Show ALL allowed tokens with their logits
                                        print(f"\n=== INDIVIDUAL {batch_idx}: ALL ALLOWED TOKENS ===")
                                        for i, token_id in enumerate(valid_token_ids):
                                            token_text = self.tokenizer.decode([token_id])
                                            logit_value = full_logits[token_id]
                                            print(f"Token {i+1:2d}: ID={token_id:5d}, Text='{token_text}', Logit={logit_value:.3f}")
                                        
                                        print(f"=== END INDIVIDUAL {batch_idx} ALLOWED TOKENS ===\n")
                                        
                                        # Find yes/no tokens among allowed tokens
                                        yes_token_id = None
                                        no_token_id = None
                                        
                                        print(f"Individual {batch_idx}: Searching for yes/no tokens...")
                                        for token in ["yes", "no", "Yes", "No", " YES", " NO", " yes", " no"]:
                                            token_id = self.tokenizer.convert_tokens_to_ids(token)
                                            print(f"  Checking token '{token}' -> ID {token_id}")
                                            if token_id in valid_token_ids:
                                                print(f"    ✓ Found '{token}' in allowed tokens!")
                                                if "yes" in token.lower() and yes_token_id is None:
                                                    yes_token_id = token_id
                                                elif "no" in token.lower() and no_token_id is None:
                                                    no_token_id = token_id
                                            else:
                                                print(f"    ✗ '{token}' not in allowed tokens")
                                        
                                        if yes_token_id is not None and no_token_id is not None:
                                            yes_logit = full_logits[yes_token_id]
                                            no_logit = full_logits[no_token_id]
                                            
                                            logits_array = np.array([yes_logit, no_logit])
                                            exp_logits = np.exp(logits_array - np.max(logits_array))
                                            normalized_logits = exp_logits / np.sum(exp_logits)
                                            
                                            print(f"Individual {batch_idx}: Found both tokens - yes: {yes_logit:.2f}, no: {no_logit:.2f}")
                                        else:
                                            print(f"Individual {batch_idx}: yes/no tokens not in allowed set")
                                            normalized_logits = np.array([0.5, 0.5])
                                    else:
                                        # No masking, use standard approach
                                        mc_logits = first_token_logits[option_ids]
                                        normalized_logits = torch.nn.functional.softmax(mc_logits, dim=0).cpu().numpy()
                                        print(f"Individual {batch_idx}: Standard processing - {normalized_logits}")
                                    
                                    batch_logits.append({
                                        "raw_logits": full_logits.tolist(),
                                        "normalized_probs": normalized_logits.tolist()
                                    })
                        
                        except RuntimeError as inner_e:
                            inner_error = str(inner_e)
                            print(f"Error processing input {batch_idx}: {inner_error[:100]}...")
                            #print the generated output
                            print(f"Generated output: {decoded_output} --> [INVALID RESPONSE]")
                            batch_outputs.append("[INVALID RESPONSE]")
                            
                            if mc_options is not None:
                                # Create fallback logits with equal probability
                                num_options = len(mc_options)
                                fallback_probs = [1.0 / num_options] * num_options
                                fallback_logits = [0.0] * num_options
                                
                                batch_logits.append({
                                    "raw_logits": fallback_logits,
                                    "normalized_probs": fallback_probs
                                })
                    
                    # Add the individual results to our collections
                    all_outputs.extend(batch_outputs)
                    if mc_options is not None:
                        all_logits.extend(batch_logits)
                else:
                    # Re-raise if it's a different error
                    raise
        
        if mc_options is not None:
            print("MC options provided, returning outputs and logits.")
            return all_outputs, all_logits
        else:
            print("No MC options provided, returning only outputs.")
            return all_outputs




    # # runs each message in a batch separately to avoid crashing with runtime error
    # def _generate_gemma(self, messages, temp, mc_options):
    #     self.tokenizer.pad_token = self.tokenizer.eos_token
        
    #     all_outputs = []
    #     all_logits = []
        
    #     for i in tqdm(range(0, len(messages), self.batch_size)):
    #         # print each message
    #         batch = messages[i:i+self.batch_size]
    #         # print(batch[0])
    #         inputs = self.tokenizer(batch, 
    #                                 return_tensors="pt",
    #                                 padding=True,
    #                                 truncation=True).to(self.device)
            
    #         input_lengths = inputs.input_ids.shape[1]
            
    #         for batch_idx, single_input in tqdm(enumerate(batch), total=len(batch)):
    #             # Process one message at a time if we encounter an error in the batch
    #             single_input_tensor = self.tokenizer(single_input, 
    #                                                 return_tensors="pt",
    #                                                 truncation=True).to(self.device)
                
    #             try:
    #                 with torch.no_grad():
    #                     # Get model outputs with return_dict_in_generate=True to access logits
    #                     outputs = self.model.generate(
    #                         **single_input_tensor,
    #                         do_sample=True,
    #                         max_new_tokens=self.max_new_tokens, 
    #                         temperature=float(temp) if temp != "default" else None,
    #                         pad_token_id=self.tokenizer.eos_token_id,
    #                         return_dict_in_generate=True,
    #                         output_scores=True
    #                     )
                        
    #                     # Get generated sequences
    #                     sequences = outputs.sequences
    #                     generated_tokens = sequences[:, single_input_tensor.input_ids.shape[1]:]
    #                     decoded_output = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    #                     # print(decoded_output)
    #                     all_outputs.append(decoded_output)
                        
    #                     # Process logits for multiple choice options
    #                     if mc_options is not None:
    #                         scores = outputs.scores  # This is a tuple of tensors, one for each generation step
                            
    #                         # Convert option tokens to ids (e.g., "a", "b", "c")
    #                         option_ids = [self.tokenizer.convert_tokens_to_ids(opt) for opt in mc_options]
                            
    #                         # Take logits from the first generation step (assuming answer is the first token)
    #                         first_token_logits = scores[0][0]  # First batch item, first token
                            
    #                         # Extract logits only for the multiple choice options
    #                         mc_logits = first_token_logits[option_ids]
                            
    #                         # Apply softmax to normalize logits across only the MC options
    #                         normalized_logits = torch.nn.functional.softmax(mc_logits, dim=0)
                            
    #                         all_logits.append({
    #                             "raw_logits": mc_logits.cpu().numpy().tolist(),
    #                             "normalized_probs": normalized_logits.cpu().numpy().tolist()
    #                         })
                        
    #             except RuntimeError as e:
    #                 error_message = str(e)
    #                 if "probability tensor contains either `inf`, `nan` or element < 0" in error_message:
    #                     print(f"Caught invalid probability tensor error for input {batch_idx}. Returning fallback response.")
    #                     all_outputs.append("[INVALID RESPONSE]")
                        
    #                     if mc_options is not None:
    #                         # Create fallback logits with equal probability for all options
    #                         num_options = len(mc_options)
    #                         fallback_probs = [1.0 / num_options] * num_options
    #                         fallback_logits = [0.0] * num_options  # Neutral logits
                            
    #                         all_logits.append({
    #                             "raw_logits": fallback_logits,
    #                             "normalized_probs": fallback_probs
    #                         })
    #                 else:
    #                     # Re-raise if it's a different error
    #                     raise
                        
    #     if mc_options is not None:
    #         print("MC options provided, returning outputs and logits.")
    #         return all_outputs, all_logits
    #     else:
    #         print("No MC options provided, returning only outputs.")
    #         return all_outputs
    
    # def _generate_hf(self, messages, temp, mc_options):
    #     self.tokenizer.pad_token = self.tokenizer.eos_token
        
    #     all_outputs = []
    #     all_logits = []
        
    #     for i in tqdm(range(0, len(messages), self.batch_size)):
    #         # print each message
    #         batch = messages[i:i+self.batch_size]
    #         print(batch[0])
    #         inputs = self.tokenizer(batch, 
    #                                 return_tensors="pt",
    #                                 padding=True,
    #                                 truncation=True).to(self.device)
            
    #         input_lengths = inputs.input_ids.shape[1]
            
    #         with torch.no_grad():
    #             # Get model outputs with return_dict_in_generate=True to access logits
    #             outputs = self.model.generate(
    #                 **inputs,
    #                 do_sample=True,
    #                 max_new_tokens=self.max_new_tokens, 
    #                 temperature=float(temp) if temp != "default" else None,
    #                 pad_token_id=self.tokenizer.eos_token_id,
    #                 return_dict_in_generate=True,
    #                 output_scores=True
    #             )
                
    #             # Get generated sequences
    #             sequences = outputs.sequences
    #             generated_tokens = sequences[:, input_lengths:]
    #             decoded_outputs = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
    #             print(decoded_outputs[0])
    #             # get number of tokens total 
    #             all_outputs.extend(decoded_outputs)
                
    #             # Process logits for multiple choice options
    #             if mc_options is not None:
    #                 batch_logits = []
    #                 scores = outputs.scores  # This is a tuple of tensors, one for each generation step
                    
    #                 # Convert option tokens to ids (e.g., "a", "b", "c")
    #                 option_ids = [self.tokenizer.convert_tokens_to_ids(opt) for opt in mc_options]
                    
    #                 for batch_idx in range(len(batch)):
    #                     # Take logits from the first generation step (assuming answer is the first token)
    #                     # Use index 0 since we want the first token's logits
    #                     first_token_logits = scores[0][batch_idx]  
                        
    #                     # Extract logits only for the multiple choice options
    #                     mc_logits = first_token_logits[option_ids]
                        
    #                     # Apply softmax to normalize logits across only the MC options
    #                     normalized_logits = torch.nn.functional.softmax(mc_logits, dim=0)
                        
    #                     batch_logits.append({
    #                         "raw_logits": mc_logits.cpu().numpy().tolist(),
    #                         "normalized_probs": normalized_logits.cpu().numpy().tolist()
    #                     })
                    
    #                 all_logits.extend(batch_logits)
        
    #     if mc_options is not None:
    #         print("MC options provided, returning outputs and logits.")
    #         return all_outputs, all_logits
    #     else:
    #         print("No MC options provided, returning only outputs.")
    #         return all_outputs

    def generate_sequence_logprobs(self, model_name, model_path, messages, temp):
        """
        Generate sequence log probabilities for complete prompts (used for politeness task).

        Args:
            model_name: Name of the model
            model_path: Path to the model
            messages: List of complete prompt strings (scenario + question + utterance)
            temp: Temperature for generation

        Returns:
            tuple: (messages, logits_data_list) where logits_data contains sequence_logprob
        """
        if self.model_type == "api":
            # For API models, we can't get exact log probabilities
            # Return the input messages as outputs with dummy log probabilities
            print("Warning: API models don't support sequence log probabilities. Returning dummy values.")
            dummy_logits = [{"sequence_logprob": 0.0} for _ in messages]
            return messages, dummy_logits

        elif self.model_type == "hf":
            return self._generate_hf_sequence_logprobs(messages, temp)
        else:
            raise ValueError(f"generate_sequence_logprobs() received unknown model type: {self.model_type}")

    def _generate_hf_sequence_logprobs(self, messages, temp, batch_size=None):
        """
        Generate sequence log probabilities for HuggingFace models using batching.

        Args:
            messages: List of complete prompt strings
            temp: Temperature (not used for log probability computation)
            batch_size: Number of sequences to process at once

        Returns:
            tuple: (messages, logits_data_list)
        """
        import torch
        from tqdm import tqdm

        all_logits_data = []

        # Use instance batch_size if not provided
        if batch_size is None:
            batch_size = getattr(self, 'batch_size', 8)

        print(f"Using batch size: {batch_size}")

        # Process in batches for efficiency
        try:
            for i in tqdm(range(0, len(messages), batch_size), desc="Computing sequence log probabilities"):
                batch_messages = messages[i:i + batch_size]

                try:
                    # Tokenize the batch
                    inputs = self.tokenizer(
                        batch_messages,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048
                    )

                    if hasattr(self.model, 'device'):
                        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

                    # Compute log probabilities for the batch
                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        logits = outputs.logits

                        # Convert logits to log probabilities
                        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

                        # Process each sequence in the batch
                        input_ids = inputs['input_ids']
                        attention_mask = inputs['attention_mask']

                        for seq_idx in range(len(batch_messages)):
                            # Get the actual sequence length (excluding padding)
                            seq_length = attention_mask[seq_idx].sum().item()
                            sequence_logprobs = []

                            # Skip the first token (usually BOS) and get log prob of each subsequent token
                            for token_idx in range(1, seq_length):
                                token_id = input_ids[seq_idx, token_idx].item()
                                token_logprob = log_probs[seq_idx, token_idx-1, token_id].item()
                                sequence_logprobs.append(token_logprob)

                            # Sum log probabilities to get total sequence log probability
                            total_sequence_logprob = sum(sequence_logprobs)

                            logits_data = {
                                "sequence_logprob": total_sequence_logprob
                                # Removed token_logprobs and raw_logits to save memory - we only need the sequence log probability
                            }

                            all_logits_data.append(logits_data)

                    # Explicitly clear memory after processing each batch
                    del inputs, outputs, logits, log_probs
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                except torch.cuda.OutOfMemoryError as e:
                    print(f"CUDA out of memory error at batch {i//batch_size + 1}. Try reducing batch size.")
                    print(f"Error: {e}")
                    # Clear cache and try to continue with smaller batches
                    torch.cuda.empty_cache()
                    raise e
                except Exception as e:
                    print(f"Error processing batch {i//batch_size + 1}: {e}")
                    print(f"Batch messages length: {len(batch_messages)}")
                    raise e

        except Exception as e:
            print(f"Fatal error in sequence log probability computation: {e}")
            raise e

        return messages, all_logits_data


