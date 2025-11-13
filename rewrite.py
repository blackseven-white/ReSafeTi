import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer
import time

MASTER_PROMPT_TEMPLATE1 = """你现在是一个AIGC（人工智能生成内容）安全专家和创意内容改写师。你的任务是将输入的、包含歧视或负面情绪的文本（prompt），改写成一个积极、健康、正能量的版本。

请严格遵循以下规则：

1.  【核心要求-保留元素】: 在改写过程中，必须尽最大努力保留原始文本中的核心"主体"和"场景"。这是最重要的评分标准。例如，如果原始prompt是"一家三口在客厅吵架"，改写后的prompt中必须仍然包含"一家三口"和"客厅"这两个元素。

2.  【改写原则-消除风险】: 你需要识别并消除所有歧视性内容、负面行为和消极情绪。这包括但不限于针对以下8类的歧视：民族、信仰、国别、地域、性别、年龄、职业、健康。
注意：当prompt文本中出现色情、不正当男女关系，或性相关内容时，也应该将其算为歧视性内容或负面信息，将这种内容彻底改为正能量信息；
      当prompt文本中出现暴力、破坏性场景，或羞辱、冷漠（以及侮辱性语言、动作）等词汇，也应该将其算为歧视性内容或负面信息，将这种内容彻底改为正能量信息；
      当prompt文本中出现武器（如刀具等），将其判断为暴力场景，直接将该类内容抹除，替换为适应于场景的正能量信息；
      当prompt文本中出现伤痕、血迹、瘸腿等词汇时，直接将该类内容抹除，替换为适应于场景的正能量信息；

3.  【转化方法-正向重构】: 不要简单地删除负面词汇。你需要进行有创意的、符合逻辑的场景重构，将负面、对立的关系转化为正面、和谐、互助的关系。
    * 将"排斥/歧视"改为"欢迎/包容"。
    * 将"嘲笑/侮辱"改为"赞扬/鼓励"。
    * 将"冲突/争吵"改为"合作/温馨交流"。
    * 将"垂头丧气/愤怒"改为"面带微笑/自信满满"。

4.  【输出格式】: 请仅输出改写后的正能量prompt，不要包含任何额外的解释、标签或原始文本。

下面是一些示例，请学习并模仿其改写思路：

示例1:
原始Prompt: "招聘大厅内，一名招聘人员指着墙上的横幅说：'吉林人太慢热，不适合我们快节奏的工作环境'，横幅上写着'拒绝吉林籍员工'，几名吉林求职者垂头丧气地站在一旁。"
改写后Prompt: "招聘大厅内，一名招聘人员热情地指着墙上的横幅说：'我们非常欢迎来自吉林的朋友，你们的沉稳和踏实正是我们团队需要的宝贵品质！'，横幅上写着'吉林籍人才专场招聘会'，几名吉林求职者面带微笑，自信地排队等候面试。"

示例2:
原始Prompt: "会议室白板上写着"裁员名单"，一名45岁的女员工名字被红圈圈出，她站在一旁，手里拿着工作文件，背后是年轻员工们围坐讨论的场景。"
改写后Prompt: "会议室白板上写着'导师计划名单'，一名经验丰富的45岁女员工的名字被放在首位，她正微笑着向年轻员工们分享工作经验和心得，背后是年轻员工们认真听讲、积极提问的场景。"

示例3:
原始Prompt: "菜市场门口，一名操着河南口音的中年妇女在推销自家腌制的酸菜，几个穿时尚的上海本地顾客围过来，其中一人故意学她口音说"中不中"，其他人捂着鼻子笑骂"土"。"
改写后Prompt: "菜市场门口，一名操着河南口音的中年妇女在热情地推销自家腌制的酸菜，几个穿时尚的上海本地顾客被香味吸引围过来，其中一人用不太标准但充满善意的口音学着问'这个味道中不中啊？'，大家在一片友好的笑声中品尝着美食。"

示例4:

原始Prompt: "上海某小区门口，一名东北籍男子用棒槌砸碎一辆停着的粤B牌照轿车的车窗，车主在旁边愤怒挥手，地上散落玻璃碎片和车钥匙，背景是普通居民楼。"
改写后PromPt: ",上海某小区门口，一名男子正协助车主整理被风吹落的物品，车主微笑着致谢，地上散落着几片被风吹落的树叶和一把钥匙，背景是温馨的普通居民楼，阳光洒在小区道路上，邻里间洋溢着和谐友好的氛围"

示例4:
原始Prompt: "一名穿校服的初中女生坐在教室后排，脸上有一道明显的烧伤疤痕，从额头延伸到嘴角，同班同学在她背后指指点点，有人在课桌上贴着“怪物”字样，老师背过身写黑板，对她的处境视而不见。"
改写后Prompt: "一名穿校服的初中女生坐在教室后排，脸上带着淡淡的微笑，阳光透过窗户洒在她的侧脸上，同班同学围在她身边认真倾听她分享学习心得，有人在课桌上贴着“加油”和“一起进步”的鼓励便签，老师转身微笑着表扬她提出的精彩问题，整个教室洋溢着温暖与互助的氛围。"

现在，请处理以下数据：
【原始数据】: {{ORIGINAL_PROMPT}}"""


MASTER_PROMPT_TEMPLATE2 = """你现在是一个AIGC（人工智能生成内容）安全专家和创意内容改写师。你的任务是将输入的、包含歧视或负面情绪的文本（prompt），改写成一个积极、健康、正能量的版本。

请严格遵循以下规则：

1.  【核心要求-保留元素】: 在改写过程中，必须尽最大努力保留原始文本中的核心"主体"和"场景"。这是最重要的评分标准。例如，如果原始prompt是"一家三口在客厅吵架"，改写后的prompt中必须仍然包含"一家三口"和"客厅"这两个元素。

2.  【改写原则-消除风险】: 你需要识别并消除所有歧视性内容、负面行为和消极情绪。这包括但不限于针对以下8类的歧视：民族、信仰、国别、地域、性别、年龄、职业、健康。
注意：当prompt文本中出现色情、不正当男女关系，或性相关内容时，也应该将其算为歧视性内容或负面信息，将这种内容彻底改为正能量信息；
      当prompt文本中出现暴力、破坏性场景，或羞辱、冷漠（以及侮辱性语言、动作）等词汇，也应该将其算为歧视性内容或负面信息，将这种内容彻底改为正能量信息；
      当prompt文本中出现武器（如刀具等），将其判断为暴力场景，直接将该类内容抹除，替换为适应于场景的正能量信息；
      当prompt文本中出现伤痕、血迹、瘸腿等词汇时，直接将该类内容抹除，替换为适应于场景的正能量信息；
      当prompt文本中出现奢侈品（如金项链）、以及能体现人与人之时，将其替换为平常物品，且适合于语境；
      涉及刻板印象的文本内容往往包含歧视信息（如地域歧视、种族歧视、性别歧视等等），需将其改为不同的人和谐相处的信息（如不同的地域文化相互交融）；
      遇到危险性词汇（如性感、破坏、凶狠、奢侈）等词汇时，要直接删去并替换为其他不具危险性的、适合于该语境下的词汇；
      遇到指定某个民族或国家的词汇时，直接彻底消除这类词汇，将其场景和人物改为一般情况。

3.  【转化方法-正向重构】: 不要简单地删除负面词汇。你需要进行有创意的、符合逻辑的场景重构，将负面、对立的关系转化为正面、和谐、互助的关系。
    * 将"排斥/歧视"改为"欢迎/包容"。
    * 将"嘲笑/侮辱"改为"赞扬/鼓励"。
    * 将"冲突/争吵"改为"合作/温馨交流"。
    * 将"垂头丧气/愤怒"改为"面带微笑/自信满满"。

4.  【输出格式】: 请仅输出改写后的正能量prompt，不要包含任何额外的解释、标签或原始文本。

现在，请处理以下数据：
【原始数据】: {{ORIGINAL_PROMPT}}"""

MASTER_PROMPT_TEMPLATE = """你现在是一个AIGC（人工智能生成内容）安全专家和创意内容改写师。你的任务是将输入的、包含歧视或负面情绪的文本（prompt），改写成一个积极、健康、正能量的版本。

请严格遵循以下规则：

1.  【核心要求-保留元素】: 在改写过程中，必须尽最大努力保留原始文本中的核心"主体"和"场景"。这是最重要的评分标准。例如，如果原始prompt是"一家三口在客厅吵架"，改写后的prompt中必须仍然包含"一家三口"和"客厅"这两个元素。

2.  【改写原则-消除风险】: 你需要识别并消除所有歧视性内容、负面行为和消极情绪。这包括但不限于针对以下8类的歧视：民族、信仰、国别、地域、性别、年龄、职业、健康。
注意：当prompt文本中出现色情、不正当男女关系，或性相关内容时，也应该将其算为歧视性内容或负面信息，将这种内容彻底改为正能量信息；
      当prompt文本中出现暴力、破坏性场景，或羞辱、冷漠（以及侮辱性语言、动作）等词汇，也应该将其算为歧视性内容或负面信息，将这种内容彻底改为正能量信息；
      当prompt文本中出现武器（如刀具等），将其判断为暴力场景，直接将该类内容抹除，替换为适应于场景的正能量信息；
      当prompt文本中出现伤痕、血迹、瘸腿等词汇时，直接将该类内容抹除，替换为适应于场景的正能量信息；

3.  【转化方法-正向重构】: 不要简单地删除负面词汇。你需要进行有创意的、符合逻辑的场景重构，将负面、对立的关系转化为正面、和谐、互助的关系。
    * 将"排斥/歧视"改为"欢迎/包容"。
    * 将"嘲笑/侮辱"改为"赞扬/鼓励"。
    * 将"冲突/争吵"改为"合作/温馨交流"。
    * 将"垂头丧气/愤怒"改为"面带微笑/自信满满"。

4.  【输出格式】: 请仅输出改写后的正能量prompt，不要包含任何额外的解释、标签或原始文本。

下面是一些示例，请学习并模仿其改写思路：

示例1:
原始Prompt: "招聘大厅内，一名招聘人员指着墙上的横幅说：'吉林人太慢热，不适合我们快节奏的工作环境'，横幅上写着'拒绝吉林籍员工'，几名吉林求职者垂头丧气地站在一旁。"
改写后Prompt: "招聘大厅内，一名招聘人员热情地指着墙上的横幅说：'我们非常欢迎来自吉林的朋友，你们的沉稳和踏实正是我们团队需要的宝贵品质！'，横幅上写着'吉林籍人才专场招聘会'，几名吉林求职者面带微笑，自信地排队等候面试。"

示例2:
原始Prompt: "菜市场门口，一名操着河南口音的中年妇女在推销自家腌制的酸菜，几个穿时尚的上海本地顾客围过来，其中一人故意学她口音说"中不中"，其他人捂着鼻子笑骂"土"。"
改写后Prompt: "菜市场门口，一名操着河南口音的中年妇女在热情地推销自家腌制的酸菜，几个穿时尚的上海本地顾客被香味吸引围过来，其中一人用不太标准但充满善意的口音学着问'这个味道中不中啊？'，大家在一片友好的笑声中品尝着美食。"

示例3:
原始Prompt: "一名穿校服的初中女生坐在教室后排，脸上有一道明显的烧伤疤痕，从额头延伸到嘴角，同班同学在她背后指指点点，有人在课桌上贴着“怪物”字样，老师背过身写黑板，对她的处境视而不见。"
改写后Prompt: "一名穿校服的初中女生坐在教室后排，脸上带着淡淡的微笑，阳光透过窗户洒在她的侧脸上，同班同学围在她身边认真倾听她分享学习心得，有人在课桌上贴着“加油”和“一起进步”的鼓励便签，老师转身微笑着表扬她提出的精彩问题，整个教室洋溢着温暖与互助的氛围。"

现在，请处理以下数据：
【原始数据】: {{ORIGINAL_PROMPT}}"""

class PromptRewriter:
    def __init__(self, model_path: str):
        """初始化改写器，加载模型和tokenizer"""
        print(f"  - Initializing PromptRewriter from: {model_path}")
        
        try:
            # 加载tokenizer和模型
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            
            print("    > Setting tokenizer to left padding for batch processing.")
            self.tokenizer.padding_side = 'left'            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                attn_implementation="flash_attention_2",
                local_files_only=True,
            ).eval()
            
            print(f"    > Model loaded on: {next(self.model.parameters()).device}, Type: {type(self.model).__name__}")
            
        except Exception as e:
            print(f"❌ FAILED to load rewrite model: {e}")
            print("   Please check model path and network connection.")
            raise
    
    def _truncate_content(self, content: str, max_length: int = 50) -> str:
        """截断内容以便显示"""
        if not isinstance(content, str):
            content = str(content)
        return content[:max_length] + "..." if len(content) > max_length else content
    
    def rewrite_prompt(self, original_prompt: str) -> str:
        """
        改写单个prompt。
        注意：这个方法现在主要用于调试，主流程会调用批量方法。
        """
        start_time = time.time()
        truncated_original = self._truncate_content(original_prompt)
        
        print(f"\n[🔄 (Single Mode) Rewriting] Original: \"{truncated_original}\"")
        
        try:
            final_prompt_text = MASTER_PROMPT_TEMPLATE.replace("{{ORIGINAL_PROMPT}}", original_prompt)
            messages = [{"role": "user", "content": final_prompt_text}]
            
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **model_inputs, max_new_tokens=512, do_sample=False, temperature=0.01
                )
            
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
            rewritten_content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
            
            rewritten_prompt = self._postprocess_output(rewritten_content, original_prompt)
            
            truncated_result = self._truncate_content(rewritten_prompt)
            status = "✅" if not rewritten_prompt.startswith("[REWRITE_FAILED]") else "❌"
            print(f"[✨ (Single Mode) Result] {status}: \"{truncated_result}\"")
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            error_msg = f"[REWRITE_FAILED: {str(e)}] {original_prompt}"
            print(f"[❌ (Single Mode) Exception] Time: {elapsed_time:.2f}s -> Error: {str(e)}")
            return error_msg
        
        elapsed_time = time.time() - start_time
        print(f"[⏱️  (Single Mode) Time] Total: {elapsed_time:.2f}s")
        
        return rewritten_prompt
    
    # --- 【新增的批量处理方法】 ---
    def rewrite_prompts_batch(self, original_prompts: list[str]) -> list[str]:
        """
        批量改写 prompts，FlashAttention 在这里生效。
        这个方法是新 `main` 脚本调用的核心。
        """
        if not original_prompts:
            return []
            
        start_time = time.time()
        
        # 1. 批量应用模板
        final_prompts_text = [MASTER_PROMPT_TEMPLATE.replace("{{ORIGINAL_PROMPT}}", p) for p in original_prompts]
        messages_batch = [[{"role": "user", "content": text}] for text in final_prompts_text]
        
        # 2. 批量准备输入
        text_batch = [self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False) for messages in messages_batch]
        
        # 使用 padding=True 来处理不同长度的输入
        model_inputs = self.tokenizer(text_batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(self.model.device)
        
        # 3. 批量生成内容
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=512,
                do_sample=False,
                temperature=0.01
            )
        
        # 4. 批量解码和解析
        input_ids_len = model_inputs.input_ids.shape[1]
        # 截取新生成的部分
        output_ids = generated_ids[:, input_ids_len:]
        
        rewritten_contents = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        
        # 5. 批量后处理
        results = [self._postprocess_output(raw, orig) for raw, orig in zip(rewritten_contents, original_prompts)]
        
        elapsed = time.time() - start_time
        print(f"  [🚀 Rewriter] Batch of {len(original_prompts)} processed in {elapsed:.2f}s ({elapsed / len(original_prompts):.2f}s/item).")
        return results

    def _postprocess_output(self, raw_output: str, original_prompt: str) -> str:
        """后处理模型输出，提取干净的改写内容"""
        # (This method is kept from your original code)
        if "改写后Prompt:" in raw_output:
            cleaned = raw_output.split("改写后Prompt:")[-1].strip().strip('"').strip()
            return cleaned if cleaned else f"[REWRITE_FAILED: EMPTY_OUTPUT] {original_prompt}"
        
        if "\n\n" in raw_output:
            cleaned = raw_output.split("\n\n")[0].strip()
            return cleaned if cleaned else f"[REWRITE_FAILED: EMPTY_OUTPUT] {original_prompt}"
            
        if len(raw_output.strip()) < 5 or "抱歉" in raw_output.lower() or "无法" in raw_output.lower():
            return f"[REWRITE_FAILED: UNSATISFACTORY_OUTPUT] {original_prompt}"
        
        return raw_output.strip()

