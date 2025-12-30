from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./models/Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", trust_remote_code=True)

# 模拟一道数学题
prompt = "Calculate the sum of the first 5 prime numbers."
system_prompt = "Please reason step by step. Put your thinking process within <think>...</think> tags and the final answer in \\boxed{}."

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": prompt}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

print("正在生成回答...")
generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("-" * 20)
print(response)
print("-" * 20)

# 验证逻辑
if "<think>" in response and "</think>" in response:
    print("✅ [PASS] 成功检测到思维链标签 <think>。")
else:
    print("❌ [FAIL] 未检测到 <think> 标签，需调整 System Prompt 或模型不支持。")

if "\\boxed{" in response:
    print("✅ [PASS] 成功检测到答案格式 \\boxed{}。")
else:
    print("❌ [FAIL] 未检测到 \\boxed{} 格式。")