from datasets import load_dataset
import numpy as np
# CACHE_DIR = "/mmfs1/projects/changhui.yan/mdtahmid.islam/Lora/hf_dataset"
def load_ds(version='train'):
    ds = load_dataset('DjallelBr/job-matching-dataset')
    labels = [x for x in ds[version]['label'] if x is not None]
    mean = int(np.mean(labels))
    print(mean)

    def fill_na_with_mean(example):

        if example['label'] is None:
            example['label'] = mean

        return example
    ds = ds[version].map(fill_na_with_mean)
    print(f'max = {max(labels)} min = {min(labels)}')
    
    stats = ["No Match","Not Bad Match","Good Match","Excellent Match"]
    def filter_label(example):
        if example['label']<30:
            example['stat'] = stats[0]
        elif example['label']<50:
            example['stat'] = stats[1]
        elif example['label']<75:
            example['stat'] = stats[2]
        else:
            example['stat'] = stats[3]
        return example
    def merge_cols(example):
        example["merged_col"] = example['prompt']+"->"+str(example['label'])+example['stat']
        return example
    ds = ds.map(filter_label)
    ds = ds.map(merge_cols)
    return ds

ds = load_ds()
print(len(ds))
# print(ds['train'][0])