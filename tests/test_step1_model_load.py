import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 配置路径
MODEL_PATH = "./models/Qwen/Qwen3-0.6B"

def test_model_load():
    print(f"🔄 正在验证模型路径: {MODEL_PATH}")
    
    # 1. 检查目录是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"❌ [FAIL] 目录不存在。请检查下载命令是否执行成功。")
        return

    try:
        # 2. 验证 Tokenizer 加载
        print("   正在加载 Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        print(f"   ✅ Tokenizer 加载成功。词表大小: {len(tokenizer)}")

        # 3. 验证模型结构加载 (使用 meta device 或 CPU 快速检查，不占用大量显存)
        print("   正在检查模型配置文件与权重索引...")
        # 这里的 device_map="auto" 会自动寻找 GPU，如果没有 GPU 会回退到 CPU
        # torch_dtype=torch.float16 可以减少内存占用
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, 
            device_map="auto", 
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        
        print(f"   ✅ 模型加载成功！检测到架构: {model.config.architectures}")
        print(f"   📊 模型参数类型: {model.dtype}")
        
        print("\n🎉 [PASS] 第一阶段验证通过：模型文件完整且可用。")

    except Exception as e:
        print(f"\n❌ [FAIL] 模型加载失败，原因如下：\n{e}")
        print("建议方案：尝试删除目录后重新运行下载命令。")

if __name__ == "__main__":
    test_model_load()