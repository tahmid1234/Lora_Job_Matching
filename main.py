import os
import torch
import torch.nn as nn
from peft import LoraConfig,get_peft_model
from datasets import load_dataset
from load_dataset import load_ds
# import bitsandbytes as bnb
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM,Trainer,TrainingArguments,DataCollatorForLanguageModeling
CACHE_DIR = "/mmfs1/projects/changhui.yan/mdtahmid.islam/hf_cache"
MODEL_NAME = "google/gemma-2-9b-it"

try:
    print("TRY")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        use_auth_token="",
        load_in_8bit=True, #only works for single gpu
        device_map ='auto',
        # cache_dir=CACHE_DIR
    )


    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_auth_token="")

    for param in model.parameters():
        param.requires_grad = False
        if param.ndim == 1:
            param.data = param.data.to(torch.float32) #bias or other 1d parameters are kept in
    print("frozen")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    print("configured")
    # for name,module in model.named_modules():
    #     if "attn" in name or "attention" in name:
    #         print(name)
    #         for sub_name,sub_modeul in module.named_modules():
    #             print(f'subname -> {sub_name}')
    class CastOutputToFloat(nn.Sequential):
        def forward(self, x) :
            return super().forward(x).to(torch.float32)
        #this method ensures that the output of the model's forward pass is cast to torch.float32


    # model.lm_head = CastOutputToFloat(model.lm_head)
    #model.lm_head typically refers to the final output layer of the language model

    def print_trainable_parameter(model):
        trainable_params = 0
        all_params = 0
        for _,params in model.named_parameters():
            all_params+= param.numel()
            if param.requires_grad:
                trainable_params+=param.numel()
        print(f'trainable params {trainable_params} all params {all_params}')

    print("Print trainble params")
    print_trainable_parameter(model)
    config = LoraConfig(
        r = 16,
        lora_alpha = 32,
        target_modules = ['k_proj','v_proj'],
        lora_dropout = 0.05,
        bias = "none",
        task_type = "CAUSAL_LM"
    )
    lora_model = get_peft_model(model,config)
    print_trainable_parameter(lora_model)

    #dataset_loading 
    ds = load_ds()
    tokenized_ds = ds.map(lambda samples: tokenizer(samples['merged_col']), batched=True)
    tokenized_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
    trainer = Trainer(
        model = lora_model,
        train_dataset = tokenized_ds,
        args = TrainingArguments(
            per_device_train_batch_size = 4,
            gradient_accumulation_steps = 2,
            warmup_steps = 100,
            max_steps = 9000,
            learning_rate = 9e-5,
            fp16 = False,
            logging_steps = 100,
            output_dir = '/mmfs1/projects/changhui.yan/mdtahmid.islam/Lora/Lora_Tagging/output_model',
            save_steps=100,              # save every 10 steps
            save_total_limit=2  
        ),
        data_collator = DataCollatorForLanguageModeling(tokenizer, mlm = False)
    )
    model.config.use_cache = False
    trainer.train()
    lora_model.push_to_hub(
    "tahmid1234/gemma-2-9b-it-job-matching-test-adapter",
    use_auth_token="",
    commit_message="Testing Lora Training method",
    private=False
    )
except Exception as e:
    print("Exception ", e)
