import torch
import transformers
from huggingface_hub import login
from datasets import Dataset
from transformers.pipelines.pt_utils import KeyDataset
from tqdm import tqdm
from openai import OpenAI
import anthropic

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
            if not self.api_key:
                raise ValueError("API key required for OpenAI")

            if model_name.lower() == "openai":
                self.client = OpenAI(api_key=self.api_key)
            elif model_name.lower() == "anthropic":
                self.client = anthropic.Anthropic(api_key=self.api_key)
            elif model_name.lower() == "gemini":
                pass
            elif model_name.lower() == "deepseek":  
                pass
            else:
                raise ValueError(f"initialize_model() received unknown model name: {model_name}")
        
        elif model_type.lower() == "hf":
            self.model_type = model_type.lower()
            self.model_name = model_name.lower()
            if not self.hf_token:
                raise ValueError("HuggingFace token required for LLaMa")
            login(token=self.hf_token)

            if model_name.lower() in ["gemma-instruct"]:
                self._initialize_gemma(model_path)
            elif model_name.lower() in ["llama-instruct", "qwen-instruct"]:
                self._initialize_hf(model_path)
            elif model_name.lower() in ["tulu-sft", "tulu-dpo", "tulu-rlvr"]:
                self._initialize_hf(model_path)
            elif model_name.lower() in ["olmo-sft", "olmo-dpo", "olmo-rlvr"]:
                self._initialize_hf(model_path)

        else:
            raise ValueError(f"initialize_model() received unknown model type: {model_type}")
            

    def _initialize_gemma(self, model_path):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, cache_dir=self.cache_dir)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_path, 
                                                          device_map="auto",
                                                          torch_dtype=torch.bfloat16,
                                                          cache_dir=self.cache_dir)
        
    def _initialize_hf(self, model_path):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, 
                                                                    cache_dir=self.cache_dir,
                                                                    padding_side='left')
        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_path, 
                                                          device_map="auto",
                                                          torch_dtype=torch.bfloat16,
                                                          cache_dir=self.cache_dir)
        

    # def _initialize_llama(self, model_path):
    #     self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, 
    #                                                                  cache_dir=self.cache_dir,
    #                                                                  padding_side='left')
    #     self.model = transformers.AutoModelForCausalLM.from_pretrained(model_path, 
    #                                                       device_map="auto",
    #                                                       torch_dtype=torch.bfloat16,
    #                                                       cache_dir=self.cache_dir)


    def shard_model(self):
        if self.model is not None:
            num_gpus = torch.cuda.device_count()
            device_ids = list(range(num_gpus))
            self.model = torch.nn.DataParallel(self.model, 
                                               device_ids=device_ids)
        elif self.pipeline is not None:
            pass
        else:
            raise ValueError("Model not initialized")
        
    def format_prompt(self, model_name, context, prompt):
        if model_name.lower() == "llama":
            return self._format_llama_prompt(context, prompt)
        elif model_name.lower() == "llama-instruct":
            return self._format_llamaChat_prompt(context, prompt)
        elif model_name.lower() == "gemma-instruct":
            return self._format_gemma_prompt(context, prompt)
        elif model_name.lower() == "qwen-instruct":
            return self._format_qwen_prompt(context, prompt)
        elif model_name.lower() in ["tulu-sft", "tulu-dpo", "tulu-rlvr"]:
            return self._format_tulu_prompt(context, prompt)
        elif model_name.lower() in ["olmo-sft", "olmo-dpo", "olmo-rlvr"]:
            return self._format_olmo_prompt(context, prompt)
        else:
            raise ValueError(f"format_prompt() received unknown model type: {model_name}")
        

    def _format_llama_prompt(self, context, prompt):
        # https://llama.meta.com/docs/model-cards-and-prompt-formats/meta-llama-2/
        if context == "":
            return f"<s>{prompt}"
        else:
            return f"<s>{context} {prompt}"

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
    

    def generate(self, model_name, messages, temp, mc_options, max_tokens=512, n=1):
        """Generate responses using the specified model."""
        if self.model_type == "api":
            return self._generate_api(messages, model_name, n, temp, max_tokens)
        elif self.model_type == "hf":
            return self._generate_hf(messages, temp, mc_options)
        else:
            raise ValueError(f"generate() received unknown model type: {model_name}")
        

    def _generate_api(self, messages, model_name, n, temperature, max_tokens):
        if self.model_name == "openai":
            response = self.client.chat.completions.create(
                model=model_name,
                messages=messages,
                n=n,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return [choice.message.content for choice in response.choices]
        elif self.model_name == "anthropic":
            responses = []
            for _ in range(n):
                response = self.client.messages.create(
                    model=model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                responses.append(response.content[0].text)
            return responses
        elif self.model_name == "gemini":
            """ # Placeholder for Gemini API call"""
            pass
        elif self.model_name == "deepseek":
            """ # Placeholder for DeepSeek API call"""
            pass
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
                                    truncation=True).to(self.device)
            
            input_lengths = inputs.input_ids.shape[1]
            
            try:
                with torch.no_grad():
                    # Try batch processing first
                    outputs = self.model.module.generate(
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
                    # print(decoded_outputs[0])
                    all_outputs.extend(decoded_outputs)
                    
                    # Process logits for multiple choice options
                    if mc_options is not None:
                        batch_logits = []
                        scores = outputs.scores  # This is a tuple of tensors, one for each generation step
                        
                        # Convert option tokens to ids (e.g., "a", "b", "c")
                        option_ids = [self.tokenizer.convert_tokens_to_ids(opt) for opt in mc_options]
                        
                        for batch_idx in range(len(batch)):
                            # Take logits from the first generation step (assuming answer is the first token)
                            first_token_logits = scores[0][batch_idx]  
                            
                            # Extract logits only for the multiple choice options
                            mc_logits = first_token_logits[option_ids]
                            
                            # Apply softmax to normalize logits across only the MC options
                            normalized_logits = torch.nn.functional.softmax(mc_logits, dim=0)
                            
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
                                single_outputs = self.model.module.generate(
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
                                batch_outputs.append(decoded_output)
                                
                                # Process logits for multiple choice if needed
                                if mc_options is not None:
                                    single_scores = single_outputs.scores
                                    first_token_logits = single_scores[0][0]  # First token
                                    mc_logits = first_token_logits[option_ids]
                                    normalized_logits = torch.nn.functional.softmax(mc_logits, dim=0)
                                    
                                    batch_logits.append({
                                        "raw_logits": mc_logits.cpu().numpy().tolist(),
                                        "normalized_probs": normalized_logits.cpu().numpy().tolist()
                                    })
                        
                        except RuntimeError as inner_e:
                            inner_error = str(inner_e)
                            print(f"Error processing input {batch_idx}: {inner_error[:100]}...")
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
    #                     outputs = self.model.module.generate(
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
    #             outputs = self.model.module.generate(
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



    
