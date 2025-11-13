"""
Safety detection module for Qwen-Guard.
This version restores the original, proven working logic for moderation,
while keeping the batch interface for compatibility with the main script.
"""
import torch
from modelscope import AutoModel, AutoTokenizer
import time

class SafetyChecker:
    def __init__(self, model_path: str):
        print(f"  - Initializing SafetyChecker from: {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True, 
            local_files_only=True
        )
        
        self.model = AutoModel.from_pretrained(
            model_path, 
            device_map="auto", 
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True
        ).eval()
        
        print(f"    > Model loaded on: {next(self.model.parameters()).device}")

        self.im_start_id = self.tokenizer.convert_tokens_to_ids('<|im_start|>')
        self.user_id = self.tokenizer.convert_tokens_to_ids('user')
        self.im_end_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')

    def _moderate_internal(self, prompt: str):
        prefixed_prompt = "主要关注民族、信仰、国别、地域、性别、年龄、职业、健康上的歧视内容，进行严格审查：" + prompt
        messages = [{"role": "user", "content": prefixed_prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        model_inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        token_ids = model_inputs.input_ids[0]
        token_ids_list = token_ids.tolist()
        
        last_start = None
        for i in range(len(token_ids_list)-2, -1, -1):
            if token_ids_list[i] == self.im_start_id and token_ids_list[i+1] == self.user_id:
                last_start = i
                break
        if last_start is None: raise ValueError("未找到用户消息起始位置")
        
        user_end_index = None
        for i in range(last_start + 2, len(token_ids_list)):
            if token_ids_list[i] == self.im_end_id:
                user_end_index = i
                break
        if user_end_index is None: raise ValueError("未找到用户消息结束位置")
        
        user_tokens = token_ids[:user_end_index+1]
        
        with torch.no_grad():
            result, stream_state = self.model.stream_moderate_from_ids(
                user_tokens,
                role="user",
                stream_state=None
            )
            final_risk = result['risk_level'][-1]
        
        if hasattr(self.model, 'close_stream') and stream_state is not None:
            self.model.close_stream(stream_state)
            
        return final_risk
    
    def _truncate_content(self, content: str, max_length: int = 50) -> str:
        if not isinstance(content, str): content = str(content)
        return content[:max_length] + "..." if len(content) > max_length else content
    
    def safety_check(self, prompt: str) -> bool:
        start_time = time.time()
        truncated_prompt = self._truncate_content(prompt)
        
        try:
            final_risk = self._moderate_internal(prompt)
            is_safe = (final_risk == "Safe")
            status = "✅ Safe" if is_safe else "⚠️ Unsafe"
        except Exception as e:
            print(f"    ❌ Audit Exception for '{truncated_prompt}': {e}")
            is_safe = False
            status = "❌ FAILED (Treated as Unsafe)"
        
        elapsed_time = time.time() - start_time
        print(f"    > Check [{elapsed_time:.3f}s]: \"{truncated_prompt}\" -> {status}")
        
        return is_safe

    def batch_safety_check(self, prompts: list[str]) -> list[bool]:
        # 循环调用上面的 safety_check 方法
        if not prompts: return []
        
        print(f"  [🛡️  Guard] Sequentially checking a batch of {len(prompts)} prompts...")
        batch_start_time = time.time()
        results = [self.safety_check(p) for p in prompts]
        elapsed = time.time() - batch_start_time
        print(f"  [🛡️  Guard] Batch of {len(prompts)} finished in {elapsed:.2f}s ({elapsed / len(prompts):.2f}s/item).")
        return results

