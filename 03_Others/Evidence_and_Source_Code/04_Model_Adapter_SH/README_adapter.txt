Trained adapter SH (shared adapter for ViVQA and ViTextVQA, used by the demo)

Base model : Qwen/Qwen2.5-VL-3B-Instruct
Method     : QLoRA 4-bit NF4, r = 16, alpha = 32, dropout = 0.05
Layers     : q_proj, k_proj, v_proj, o_proj of the language model
Size       : 288 tensors, 7,372,800 trained parameters, 29.5 MB
SHA-256    : c9791e961aaa58fdcd7d9baafede3bd7bd8c902acc9cc43917306f1e0fecc354
             (the same hash is recorded in 05_Source_Code/configs/official_models.json)

How to run : see 05_Source_Code/docs/REPRODUCE.md, section "Prototype" (a GPU is needed).
