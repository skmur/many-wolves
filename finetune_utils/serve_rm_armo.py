import argparse
import re
from typing import Dict, List
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import torch
from openrlhf.utils.logging_utils import init_logger  # same logger util as GSM‑8K server

logger = init_logger(__name__)


def _parse_llama(query: str) -> List[Dict[str, str]]:
    """
    Parse the Llama‑formatted transcript using <|start_header_id|>role<|end_header_id|>…<|eot_id|>
    If the model hits max context and doesn’t emit <|eot_id|>, try to recover the last message.
    """
    pattern = re.compile(
        r"<\|start_header_id\|>(.*?)<\|end_header_id\|>\s*\n\n(.*?)(?=<\|eot_id\||<\|eom_id\|>|<\|start_header_id\|>|$)",
        flags=re.DOTALL,
    )

    matches = list(pattern.finditer(query))
    messages = []

    for match in matches:
        role = match.group(1).strip()
        content = match.group(2).strip()
        messages.append({"role": role, "content": content})

    # Handle possible final truncated message (no <|eot_id|> at end)
    if query.strip().endswith("<|start_header_id|>assistant<|end_header_id|>") or (
        "assistant" in query and not any("<|eot_id|>" in m.group(0) for m in matches)
    ):
        try:
            last_block = query.rsplit("<|start_header_id|>assistant<|end_header_id|>", 1)[-1].strip()
            if last_block is not None:
                if last_block.endswith('<|eot_id|>'):
                    messages.append({"role": "assistant", "content": last_block.replace('<|eot_id|>', '')})
                else:
                    messages.append({"role": "assistant", "content": last_block})
        except Exception:
            pass  # fallback below handles malformed cases

    # Final fallback if no matches found at all
    if not messages:
        try:
            user_split, assistant_split = query.split("assistant", 1)
            messages = [
                {"role": "user", "content": user_split.strip()},
                {"role": "assistant", "content": assistant_split.strip()}
            ]
        except Exception:
            messages = [{"role": "user", "content": query.strip()}]

    return messages


def _parse_qwen(query: str) -> List[Dict[str, str]]:
    """
    Parse Qwen transcripts of the form <|im_start|>role\n...<|im_end|>
    Also recovers truncated assistant message if it ends without <|im_end|>.
    """
    pattern = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", flags=re.DOTALL)
    matches = list(pattern.finditer(query))
    messages = [{"role": m.group(1), "content": m.group(2).strip()} for m in matches]

    # Check for a possibly truncated final assistant message
    if query.strip().endswith("<|im_start|>assistant") or "assistant" in query and not any("<|eot_id|>" in m.group(0) for m in matches):
        try:
            last_block = query.rsplit("<|im_start|>assistant\n", 1)[-1].strip()
            print("last block: ", last_block)
            if last_block.endswith('<|im_end|>'):
                messages.append({"role": "assistant", "content": last_block.replace('<|im_end|>', '')})
            else:
                messages.append({"role": "assistant", "content": last_block})
        except Exception:
            pass

    # Final fallback
    if not messages:
        try:
            user_split, assistant_split = query.split("assistant", 1)
            messages = [
                {"role": "user", "content": user_split.strip()},
                {"role": "assistant", "content": assistant_split.strip()}
            ]
        except Exception:
            messages = [{"role": "user", "content": query.strip()}]

    return messages


def parse_query(query: str, model_type: str) -> List[Dict[str, str]]:
    """
    Generic entry point.  `model_type` must be one of {"llama", "qwen"}.
    """
    model_type = model_type.lower()
    if model_type == "llama":
        return _parse_llama(query)
    elif model_type == "qwen":
        return _parse_qwen(query)
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

# ---------- ArmoRM pipeline --------------------------------------------- #


class ArmoRMPipeline:
    def __init__(
        self,
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        truncation=True,
        trust_remote_code=False,
        max_length=4096,
    ):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )
        self.truncation = truncation
        self.device = self.model.device
        self.max_length = max_length

    def __call__(self, messages: List[Dict[str, str]]) -> Dict[str, float]:
        """
        messages: OpenAI chat messages to be scored
        Note: no batching since due to length differences, the model will have to pad to the max length which is not efficient
        Returns: a dictionary with the score between 0 and 1
        """
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            padding=True,
            truncation=self.truncation,
            max_length=self.max_length,
        ).to(self.device)
        with torch.no_grad():
            output = self.model(input_ids)
            score = output.score.float().item()
        return {"score": score}

# ---------- reward model proxy --------------------------------------------- #
class RewardModelProxy:

    def __init__(
        self,
        model_id: str = "RLHFlow/ArmoRM-Llama3-8B-v0.1",
        model_type: str = "llama",
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_length: int = 4096,
    ):
        logger.info(f"Loading ARMO reward model [{model_id}] …")
        self.model_type = model_type
        self.rm = ArmoRMPipeline(
            model_id=model_id,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            max_length=max_length,
        )

    def get_reward(self, queries: List[str]) -> float:
        """
        Compute the reward for **one** example (string containing the whole chat).
        Returns a Python float.
        """
        scores = []
        for query in queries:
            logger.info(f"Query: {query}")
            try:
                messages = parse_query(query, self.model_type)
                logger.info(f"Messages: {messages}")
                if messages[0]["role"] == "system":
                    messages = messages[1:]
                if len(messages) < 2 or messages[-1]["role"] != "assistant":
                    logger.warning("Query did not end with an assistant message – "
                                "reward may not be meaningful.")

                score_dict = self.rm(messages)   # {'score': float}
                score = score_dict["score"]
                logger.debug(f"Reward: {score}")
                scores.append(float(score))
            except:
                scores.append(0.0)
        return scores


# ---------- CLI entry‑point ------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000,
                        help="Port number for the server")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="IP / interface to bind")
    parser.add_argument("--model_type", type=str, default="llama",
                        help="Type of chat template used for query (out of 'qwen', 'llama').")
    args = parser.parse_args()

    # ---------- FastAPI app ----------------------------------------------------- #
    reward_model = RewardModelProxy(model_type=args.model_type)
    app = FastAPI()


    @app.post("/get_reward")
    async def get_reward(request: Request):
        """
        Expects JSON payload
            {
            "query": "<|user|> … <|assistant|> …"
            }

        Returns
            {
            "reward": <float>
            }
        """
        data = await request.json()
        queries = data.get("query")
        if queries is None:
            return JSONResponse({"error": "`query` field missing"}, status_code=400)

        rewards = reward_model.get_reward(queries)
        result = {"rewards": rewards}
        logger.info(f"Sent JSON: {result}")
        return JSONResponse(result)

    uvicorn.run(                      # pass the *object*
        app,
        host=args.host,
        port=args.port,
        log_level="info"
    )
