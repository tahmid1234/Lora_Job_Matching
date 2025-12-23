from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel,PeftConfig
import torch
import glob
from load_dataset import load_ds
path_list = glob.glob('/mmfs1/projects/changhui.yan/mdtahmid.islam/Lora/Lora_Tagging/output_model'+'/*')
sorted_path_list = sorted(path_list,reverse=True)

model_id = sorted_path_list[0]
print(model_id)
config = PeftConfig.from_pretrained(model_id)
print(f"model name = {config.base_model_name_or_path}")
model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path,
                                            return_dict = True,
                                            use_auth_token="",
                                            load_in_8bit = True,
                                            device_map = 'auto')

tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path,use_auth_token="",)

model = PeftModel.from_pretrained(model,model_id)
ds = load_ds('test')

batch = tokenizer("Just provide the number and the statuse after ->"+ds[0]['prompt'], return_tensors="pt").to(model.device)

#with torch.cuda.amp.autocast():
#  output_tokens = model.generate(**batch, max_new_tokens=50)

# USE ABOVE COMMENTED CODE IF BELOW LINE OF CODE IS NOT WORKING AS EXPECTED
output_tokens = model.generate(**batch, max_new_tokens=15)
prompt_len = batch['input_ids'].shape[1]  # number of tokens in prompt
generated = output_tokens[0][prompt_len:]
print(f'\n\n {ds[0]['label']}STARTED', tokenizer.decode(generated, skip_special_tokens=True))