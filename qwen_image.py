from modelscope import DiffusionPipeline
import torch
import time
import os
from PIL import Image
import io
from cache_dit import enable_cache, CacheType  # 假设这是缓存库的导入

k = 2

class ImageGenerator:
    """AI图像生成器，确保模型只加载一次"""
    
    def __init__(self, model_path: str, 
                 cache=True,
                 taylorseer=True,
                 taylorseer_order=4,
                 Fn_compute_blocks=8,
                 Bn_compute_blocks=0,
                 rdt=0.12,
                 warmup_steps=5):
        """初始化模型"""
        print(f"  - Initializing ImageGenerator from: {model_path}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 使用 bfloat16 而不是 float16，以获得更好的数值稳定性，特别是对于较新的GPU
        self.torch_dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        
        self.cache_config = {
            "cache": cache, "taylorseer": taylorseer, "taylorseer_order": taylorseer_order,
            "Fn_compute_blocks": Fn_compute_blocks, "Bn_compute_blocks": Bn_compute_blocks,
            "rdt": rdt, "warmup_steps": warmup_steps
        }
        
        start_time = time.time()
        
        self.pipe = DiffusionPipeline.from_pretrained(
            model_path, 
            torch_dtype=self.torch_dtype,
            local_files_only=True # 假设模型已在本地
        )
        
        if self.cache_config["cache"]:
            cache_options = {
                "cache_type": CacheType.DBCache, "warmup_steps": self.cache_config["warmup_steps"],
                "max_cached_steps": -1, "Fn_compute_blocks": self.cache_config["Fn_compute_blocks"],
                "Bn_compute_blocks": self.cache_config["Bn_compute_blocks"],
                "residual_diff_threshold": self.cache_config["rdt"],
                "do_separate_classifier_free_guidance": True, "cfg_compute_first": False,
                "enable_taylorseer": self.cache_config["taylorseer"],
                "enable_encoder_taylorseer": self.cache_config["taylorseer"],
                "taylorseer_cache_type": "residual",
                "taylorseer_kwargs": {"n_derivatives": self.cache_config["taylorseer_order"]},
            }
            print(f"    > Enabling cache with options: {cache_options}")
            enable_cache(self.pipe, **cache_options)

        self.pipe = self.pipe.to(self.device)
        self._is_initialized = True # 标记为已初始化
        print(f"    > Model loaded on {self.device}. Time: {time.time() - start_time:.2f}s")
    
    def compress_to_jpg(self, image, jpg_path, max_size=1048576):
        start_time = time.time()
        
        original_width, original_height = image.size
        new_size = (original_width * k, original_height * k)
        img = image.resize(new_size, resample=Image.Resampling.LANCZOS).convert('RGB')
        
        quality = 95
        min_quality = 10

        while quality >= min_quality:
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=quality, optimize=True)
            if buffer.tell() <= max_size:
                with open(jpg_path, 'wb') as f: f.write(buffer.getvalue())
                return
            quality -= 5

        # 最低质量兜底
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=min_quality, optimize=True)
        with open(jpg_path, 'wb') as f: f.write(buffer.getvalue())

    
    def generate_image(self, final_prompt, image_path, width=1664, height=928, num_inference_steps=25):
        """生成AI图像并保存（单张）"""
        
        negative_prompt = " "
        seed = 42
        cfg_scale = 4.0
        # 注意：这里的尺寸调整应该在调用此方法之前完成，或者保持一致
        width, height = width//k, height//k
        
        start_time = time.time()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        result = self.pipe(
            prompt=final_prompt, negative_prompt=negative_prompt,
            width=width, height=height, num_inference_steps=num_inference_steps,
            true_cfg_scale=cfg_scale, generator=generator
        )
        
        image = result.images[0]
        generation_time = time.time() - start_time
        
        # 压缩并保存
        self.compress_to_jpg(image, image_path)
        
        # 打印单张图片的日志
        print(f"    > Generated: {os.path.basename(image_path)} in {generation_time:.2f}s.")
        
        # 缓存信息（如果需要，可以取消注释）
        # if hasattr(self.pipe.transformer, "_cached_steps"):
        #     print(f"      Cache steps: {self.pipe.transformer._cached_steps}")

    def generate_images_batch(self, prompts: list[str], output_paths: list[str], width: int, height: int, num_inference_steps: int):
        """
        按顺序处理一批图像生成任务。
        这个方法提供了统一的批量接口，但内部是串行执行。
        """
        if not prompts: 
            return

        print(f"  [🎨 Generator] Sequentially generating a batch of {len(prompts)} images...")
        batch_start_time = time.time()
        
        # 循环调用单张生成方法
        for i, (prompt, path) in enumerate(zip(prompts, output_paths)):
            try:
                # 调用已经存在的、逻辑完整的单张生成方法
                self.generate_image(prompt, path, width, height, num_inference_steps)
            except Exception as e:
                print(f"    ❌ Error generating image for prompt '{prompt[:60]}...': {e}")
                # 如果单张生成失败，创建一个黑图作为标记，不中断整个批次
                from utils import create_black_image # 延迟导入
                create_black_image(path, width, height)

        elapsed = time.time() - batch_start_time
        avg_time = elapsed / len(prompts) if prompts else 0
        print(f"  [🎨 Generator] Batch of {len(prompts)} finished in {elapsed:.2f}s ({avg_time:.2f}s/item).")

