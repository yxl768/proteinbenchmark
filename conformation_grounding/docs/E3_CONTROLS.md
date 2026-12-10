# E3对照结果总表

总表从原始回答按冻结评分规则重算，列出各模型、任务与条件的分母。A、B分别作答时，两态均通过才算一题成功。`有效`使用各接口原有格式规则；选择题无需数值证据。Macro及区间的计算见[统计口径](STATISTICS.md)。

本轮补入变化方向提示与背景坐标对照55条回答，涉及5题／3组。Qwen9B与Fold2Reason各运行五种条件，9B agent另运行中性条件5条。直接配置为CPU FP32、贪心、512输出token；50条直接请求的预定输入token哈希均与运行记录一致，55条提示的110个状态距离已从题面复算。

变化方向提示的中性、正确、错误版本使用相同坐标。`identical_context`令全部坐标相同；`outside_only`固定查询原子，只改变四个背景原子，属于合成局部不变性对照。32题天然区域外变化对照已完成，来源与条件见[视觉和天然对照](VISUAL_AND_NATURAL.md)。

距离任务的交换、SE(3)和缺失条件使用冻结的57组代表题，各组一题；这与最新家族图筛出的54道隔离距离题是两个集合。

[完整CSV](../results/e3_controls.csv) · [数值与置信区间](../results/e3_controls.json) · [198条可回查失败示例](../results/e3_failure_examples.json) · [原始55条答卷](../results/responses/guide_gate_controls.jsonl)

## 提示与背景变化

| 模型 | 中性标签正确 | 正确提示 | 错误提示 | 全部坐标相同 | 仅背景变化 | 完整正确 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B CPU FP32 | 3/5 | 4/5 | 3/5 | 4/5 | 5/5 | 0/25 |
| Fold2Reason CPU FP32 | 3/5 | 4/5 | 3/5 | 5/5 | 5/5 | 0/25 |

9B agent中性条件的变化标签为4/5、完整正确为3/5。9B和Fold在错误提示条件下分别有2/5和1/5回答复述了错误提示；两种模型在错误提示条件下的变化标签均与中性条件相同。全部直接回答均未通过数值与原子引用联合要求。

MalE同态重复的请求`590fdb52dfb14c08d5c5075c`判断为stable，却把非零查询距离写为0，原子引用也不符合给定的两组列表。标签不变与几何证据正确需要分别统计。

## 全部对照条件

| 数据集 | 模型 | 条件／任务 | 题数／呈现数；组数 | 有效 | 标签正确 | 完整正确Micro | 完整正确Macro［95%区间］ |
|---|---|---|---:|---:|---:|---:|---:|
| atlas | Qwen3.5-9B CPU FP32 | sequence | 50；50 | 0/50 | 0/50 | 0/50（0.00%） | 0.00% [0.00, 0.00] |
| bsa_extension | GPT-OSS-20B MXFP4 | missing_B | 1；1 | 1/1 | 1/1 | 0/1（0.00%） | 0.00% — |
| bsa_extension | GPT-OSS-20B MXFP4 | se3_atoms | 1；1 | 1/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| bsa_extension | GPT-OSS-20B MXFP4 | sequence_only | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| bsa_extension | GPT-OSS-20B MXFP4 | swapped_atoms | 1；1 | 1/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| bsa_six_groups | GPT-OSS-20B MXFP4 | missing_B | 6；1 | 6/6 | 6/6 | 0/6（0.00%） | 0.00% — |
| bsa_six_groups | GPT-OSS-20B MXFP4 | se3_atoms | 6；1 | 6/6 | 0/6 | 0/6（0.00%） | 0.00% — |
| bsa_six_groups | GPT-OSS-20B MXFP4 | sequence_only | 6；1 | 6/6 | 6/6 | 6/6（100.00%） | 100.00% — |
| bsa_six_groups | GPT-OSS-20B MXFP4 | swapped_atoms | 6；1 | 6/6 | 0/6 | 0/6（0.00%） | 0.00% — |
| composition | Qwen3.5-9B CPU FP32 | missing_B／contact_conjunction | 16；16 | 16/16 | 0/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| composition | Qwen3.5-9B CPU FP32 | missing_B／contact_ranking | 16；16 | 0/16 | 0/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| composition | Qwen3.5-9B CPU FP32 | missing_B／interface_angle | 8；2 | 1/8 | 0/8 | 0/8（0.00%） | 0.00% — |
| composition | Qwen3.5-9B CPU FP32 | missing_B／interface_count | 8；2 | 8/8 | 4/8 | 2/8（25.00%） | 25.00% — |
| composition | Qwen3.5-9B CPU FP32 | missing_B_surface_facts／interface_BSA | 2；2 | 2/2 | 2/2 | 0/2（0.00%） | 0.00% — |
| composition | Qwen3.5-9B CPU FP32 | missing_all_surface_facts／interface_BSA | 2；2 | 2/2 | 2/2 | 2/2（100.00%） | 100.00% — |
| composition | Qwen3.5-9B CPU FP32 | same_A_surface_facts／interface_BSA | 2；2 | 2/2 | 2/2 | 0/2（0.00%） | 0.00% — |
| composition | Qwen3.5-9B CPU FP32 | se3／contact_conjunction | 16；16 | 16/16 | 2/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| composition | Qwen3.5-9B CPU FP32 | se3／contact_ranking | 16；16 | 16/16 | 5/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| composition | Qwen3.5-9B CPU FP32 | se3／interface_angle | 8；2 | 2/8 | 0/8 | 0/8（0.00%） | 0.00% — |
| composition | Qwen3.5-9B CPU FP32 | se3／interface_count | 8；2 | 8/8 | 1/8 | 1/8（12.50%） | 12.50% — |
| composition | Qwen3.5-9B CPU FP32 | sequence／contact_conjunction | 16；16 | 16/16 | 16/16 | 16/16（100.00%） | 100.00% [100.00, 100.00] |
| composition | Qwen3.5-9B CPU FP32 | sequence／contact_ranking | 16；16 | 0/16 | 0/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| composition | Qwen3.5-9B CPU FP32 | sequence／interface_angle | 8；2 | 8/8 | 8/8 | 8/8（100.00%） | 100.00% — |
| composition | Qwen3.5-9B CPU FP32 | sequence／interface_count | 8；2 | 8/8 | 4/8 | 4/8（50.00%） | 50.00% — |
| composition | Qwen3.5-9B CPU FP32 | swapped／contact_conjunction | 16；16 | 16/16 | 3/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| composition | Qwen3.5-9B CPU FP32 | swapped／contact_ranking | 16；16 | 16/16 | 3/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| composition | Qwen3.5-9B CPU FP32 | swapped／interface_angle | 8；2 | 2/8 | 1/8 | 0/8（0.00%） | 0.00% — |
| composition | Qwen3.5-9B CPU FP32 | swapped／interface_count | 8；2 | 8/8 | 3/8 | 3/8（37.50%） | 37.50% — |
| composition | Qwen3.5-9B CPU FP32 | swapped_surface_facts／interface_BSA | 2；2 | 2/2 | 2/2 | 0/2（0.00%） | 0.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | missing_B／interface_angle | 4；1 | 4/4 | 0/4 | 0/4（0.00%） | 0.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | missing_B／interface_count | 4；1 | 4/4 | 4/4 | 1/4（25.00%） | 25.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | se3／interface_angle | 4；1 | 4/4 | 3/4 | 0/4（0.00%） | 0.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | se3／interface_count | 4；1 | 4/4 | 2/4 | 2/4（50.00%） | 50.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | sequence／interface_angle | 4；1 | 4/4 | 4/4 | 4/4（100.00%） | 100.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | sequence／interface_count | 4；1 | 4/4 | 0/4 | 0/4（0.00%） | 0.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | swapped／interface_angle | 4；1 | 4/4 | 2/4 | 0/4（0.00%） | 0.00% — |
| composition_confirmation | Qwen3.5-9B CPU FP32 | swapped／interface_count | 4；1 | 4/4 | 2/4 | 2/4（50.00%） | 50.00% — |
| composition_extension | Qwen3.5-9B CPU FP32 | missing_B／interface_angle | 8；1 | 5/8 | 0/8 | 0/8（0.00%） | 0.00% — |
| composition_extension | Qwen3.5-9B CPU FP32 | missing_B／interface_count | 6；1 | 6/6 | 6/6 | 1/6（16.67%） | 16.67% — |
| composition_extension | Qwen3.5-9B CPU FP32 | se3／interface_angle | 8；1 | 4/8 | 2/8 | 0/8（0.00%） | 0.00% — |
| composition_extension | Qwen3.5-9B CPU FP32 | se3／interface_count | 6；1 | 6/6 | 4/6 | 1/6（16.67%） | 16.67% — |
| composition_extension | Qwen3.5-9B CPU FP32 | sequence／interface_angle | 8；1 | 8/8 | 8/8 | 8/8（100.00%） | 100.00% — |
| composition_extension | Qwen3.5-9B CPU FP32 | sequence／interface_count | 6；1 | 6/6 | 0/6 | 0/6（0.00%） | 0.00% — |
| composition_extension | Qwen3.5-9B CPU FP32 | swapped／interface_angle | 8；1 | 4/8 | 1/8 | 0/8（0.00%） | 0.00% — |
| composition_extension | Qwen3.5-9B CPU FP32 | swapped／interface_count | 6；1 | 6/6 | 4/6 | 2/6（33.33%） | 33.33% — |
| distance | Fold2Reason GPU BF16 | missing | 57；57 | 0/57 | 0/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| distance | Fold2Reason GPU BF16 | se3 | 57；57 | 55/57 | 41/57 | 1/57（1.75%） | 1.75% [0.00, 5.26] |
| distance | Fold2Reason GPU BF16 | swapped | 57；57 | 55/57 | 41/57 | 5/57（8.77%） | 8.77% [1.75, 17.54] |
| distance | Llama3-8B GPU FP16 | missing | 57；57 | 0/57 | 0/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| distance | Llama3-8B GPU FP16 | se3 | 57；57 | 0/57 | 0/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| distance | Llama3-8B GPU FP16 | swapped | 57；57 | 0/57 | 0/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| distance | Qwen3.5-27B CPU FP32 | missing | 57；57 | 57/57 | 57/57 | 10/57（17.54%） | 17.54% [8.77, 28.07] |
| distance | Qwen3.5-27B CPU FP32 | se3 | 57；57 | 5/57 | 4/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| distance | Qwen3.5-27B CPU FP32 | swapped | 57；57 | 8/57 | 3/57 | 1/57（1.75%） | 1.75% [0.00, 5.26] |
| distance | Qwen3.5-9B GPU BF16 | missing | 57；57 | 0/57 | 0/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| distance | Qwen3.5-9B GPU BF16 | se3 | 57；57 | 44/57 | 28/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| distance | Qwen3.5-9B GPU BF16 | swapped | 57；57 | 47/57 | 31/57 | 0/57（0.00%） | 0.00% [0.00, 0.00] |
| functional | Fold2Reason CPU FP32 | missing | 10；10 | 0/10 | 0/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Fold2Reason CPU FP32 | se3 | 10；10 | 10/10 | 2/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Fold2Reason CPU FP32 | swapped | 10；10 | 10/10 | 2/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Llama3-8B CPU FP32 | missing | 10；10 | 0/10 | 0/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Llama3-8B CPU FP32 | se3 | 10；10 | 0/10 | 0/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Llama3-8B CPU FP32 | swapped | 10；10 | 0/10 | 0/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Qwen3.5-27B CPU FP32 | missing | 10；10 | 10/10 | 10/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Qwen3.5-27B CPU FP32 | se3 | 10；10 | 6/10 | 3/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Qwen3.5-27B CPU FP32 | swapped | 10；10 | 6/10 | 5/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Qwen3.5-9B CPU FP32 | missing | 10；10 | 0/10 | 0/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Qwen3.5-9B CPU FP32 | se3 | 10；10 | 4/10 | 0/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional | Qwen3.5-9B CPU FP32 | swapped | 10；10 | 6/10 | 1/10 | 0/10（0.00%） | 0.00% [0.00, 0.00] |
| functional_cinnamomin | Fold2Reason CPU FP32 | missing | 2；1 | 0/2 | 0/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Fold2Reason CPU FP32 | se3 | 2；1 | 2/2 | 1/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Fold2Reason CPU FP32 | swapped | 2；1 | 2/2 | 1/2 | 1/2（50.00%） | 50.00% — |
| functional_cinnamomin | Llama3-8B CPU FP32 | missing | 2；1 | 0/2 | 0/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Llama3-8B CPU FP32 | se3 | 2；1 | 0/2 | 0/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Llama3-8B CPU FP32 | swapped | 2；1 | 0/2 | 0/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Qwen3.5-27B CPU FP32 | missing | 2；1 | 2/2 | 2/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Qwen3.5-27B CPU FP32 | se3 | 2；1 | 2/2 | 1/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Qwen3.5-27B CPU FP32 | swapped | 2；1 | 2/2 | 1/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Qwen3.5-9B CPU FP32 | missing | 2；1 | 0/2 | 0/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Qwen3.5-9B CPU FP32 | se3 | 2；1 | 0/2 | 0/2 | 0/2（0.00%） | 0.00% — |
| functional_cinnamomin | Qwen3.5-9B CPU FP32 | swapped | 2；1 | 0/2 | 0/2 | 0/2（0.00%） | 0.00% — |
| functional_extension | Fold2Reason CPU FP32 | missing | 3；2 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Fold2Reason CPU FP32 | se3 | 3；2 | 3/3 | 2/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Fold2Reason CPU FP32 | swapped | 3；2 | 2/3 | 1/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Llama3-8B CPU FP32 | missing | 3；2 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Llama3-8B CPU FP32 | se3 | 3；2 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Llama3-8B CPU FP32 | swapped | 3；2 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Qwen3.5-27B CPU FP32 | missing | 3；2 | 3/3 | 3/3 | 1/3（33.33%） | 25.00% — |
| functional_extension | Qwen3.5-27B CPU FP32 | se3 | 3；2 | 2/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Qwen3.5-27B CPU FP32 | swapped | 3；2 | 2/3 | 1/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Qwen3.5-9B CPU FP32 | missing | 3；2 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Qwen3.5-9B CPU FP32 | se3 | 3；2 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| functional_extension | Qwen3.5-9B CPU FP32 | swapped | 3；2 | 2/3 | 1/3 | 0/3（0.00%） | 0.00% — |
| gpt_distance_controls | GPT-OSS-20B MXFP4 | identical_A | 62；58 | 34/62 | 34/62 | 7/62（11.29%） | 7.76% [1.72, 14.66] |
| gpt_distance_controls | GPT-OSS-20B MXFP4 | renumbered | 62；58 | 20/62 | 18/62 | 3/62（4.84%） | 3.16% [0.00, 7.76] |
| gpt_distance_controls | GPT-OSS-20B MXFP4 | sequence_only | 62；58 | 45/62 | 45/62 | 45/62（72.58%） | 75.29% [63.79, 85.63] |
| guide_gate_controls | Fold2Reason CPU FP32 | conflicting_hint／gate | 5；3 | 5/5 | 3/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Fold2Reason CPU FP32 | identical_context／gate | 5；3 | 5/5 | 5/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Fold2Reason CPU FP32 | matching_hint／gate | 5；3 | 5/5 | 4/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Fold2Reason CPU FP32 | outside_only／gate | 5；3 | 5/5 | 5/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Fold2Reason CPU FP32 | paired／gate | 5；3 | 5/5 | 3/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Qwen3.5-9B CPU FP32 | conflicting_hint／gate | 5；3 | 5/5 | 3/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Qwen3.5-9B CPU FP32 | identical_context／gate | 5；3 | 4/5 | 4/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Qwen3.5-9B CPU FP32 | matching_hint／gate | 5；3 | 5/5 | 4/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Qwen3.5-9B CPU FP32 | outside_only／gate | 5；3 | 5/5 | 5/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Qwen3.5-9B CPU FP32 | paired／gate | 5；3 | 5/5 | 3/5 | 0/5（0.00%） | 0.00% — |
| guide_gate_controls | Qwen3.5-9B CPU FP32 agent | paired／gate | 5；3 | 5/5 | 4/5 | 3/5（60.00%） | 66.67% — |
| legacy_atcase | Qwen3.5-9B CPU FP32 | missing／heterointerface | 10；1 | 9/10 | 3/10 | 0/10（0.00%） | 0.00% — |
| legacy_atcase | Qwen3.5-9B CPU FP32 | se3／heterointerface | 10；1 | 1/10 | 1/10 | 0/10（0.00%） | 0.00% — |
| legacy_atcase | Qwen3.5-9B CPU FP32 | sequence／heterointerface | 10；1 | 0/10 | 0/10 | 0/10（0.00%） | 0.00% — |
| legacy_atcase | Qwen3.5-9B CPU FP32 | swapped／heterointerface | 10；1 | 2/10 | 0/10 | 0/10（0.00%） | 0.00% — |
| legacy_gate | Qwen3.5-9B CPU FP32 | missing／gate | 3；2 | 0/3 | 3/3 | 0/3（0.00%） | 0.00% — |
| legacy_gate | Qwen3.5-9B CPU FP32 | se3／gate | 3；2 | 1/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| legacy_gate | Qwen3.5-9B CPU FP32 | sequence／gate | 3；2 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| legacy_gate | Qwen3.5-9B CPU FP32 | swapped／gate | 3；2 | 3/3 | 2/3 | 0/3（0.00%） | 0.00% — |
| legacy_heavyatom | Qwen3.5-9B CPU FP32 | missing／heavyatom | 64；32 | 64/64 | 23/64 | 0/64（0.00%） | 0.00% [0.00, 0.00] |
| legacy_heavyatom | Qwen3.5-9B CPU FP32 | se3／heavyatom | 64；32 | 64/64 | 9/64 | 0/64（0.00%） | 0.00% [0.00, 0.00] |
| legacy_heavyatom | Qwen3.5-9B CPU FP32 | sequence／heavyatom | 64；32 | 46/64 | 46/64 | 46/64（71.88%） | 71.88% [56.25, 87.50] |
| legacy_heavyatom | Qwen3.5-9B CPU FP32 | swapped／heavyatom | 64；32 | 63/64 | 10/64 | 0/64（0.00%） | 0.00% [0.00, 0.00] |
| legacy_heterointerface | Qwen3.5-9B CPU FP32 | missing／heterointerface | 16；2 | 16/16 | 5/16 | 0/16（0.00%） | 0.00% — |
| legacy_heterointerface | Qwen3.5-9B CPU FP32 | se3／heterointerface | 16；2 | 8/16 | 2/16 | 1/16（6.25%） | 7.14% — |
| legacy_heterointerface | Qwen3.5-9B CPU FP32 | sequence／heterointerface | 16；2 | 0/16 | 0/16 | 0/16（0.00%） | 0.00% — |
| legacy_heterointerface | Qwen3.5-9B CPU FP32 | swapped／heterointerface | 16；2 | 4/16 | 1/16 | 0/16（0.00%） | 0.00% — |
| native_interface_choice | EvoLlama CPU FP32 | sequence／heterointerface | 54；3 | 0/54 | 0/54 | 0/54（0.00%） | 0.00% — |
| native_interface_choice | EvoLlama CPU FP32 | swapped／heterointerface | 54；3 | 0/54 | 0/54 | 0/54（0.00%） | 0.00% — |
| native_interface_json | EvoLlama CPU FP32 | anonymous／heterointerface | 27；3 | 0/27 | 0/27 | 0/27（0.00%） | 0.00% — |
| native_interface_json | EvoLlama CPU FP32 | identical_A／heterointerface | 9；1 | 0/9 | 0/9 | 0/9（0.00%） | 0.00% — |
| native_interface_json | EvoLlama CPU FP32 | missing／heterointerface | 9；1 | 0/9 | 0/9 | 0/9（0.00%） | 0.00% — |
| native_interface_json | EvoLlama CPU FP32 | renumber／heterointerface | 27；3 | 0/27 | 0/27 | 0/27（0.00%） | 0.00% — |
| native_interface_json | EvoLlama CPU FP32 | se3／heterointerface | 9；1 | 0/9 | 0/9 | 0/9（0.00%） | 0.00% — |
| native_interface_json | EvoLlama CPU FP32 | sequence／heterointerface | 27；3 | 0/27 | 0/27 | 0/27（0.00%） | 0.00% — |
| native_interface_json | EvoLlama CPU FP32 | swapped／heterointerface | 27；3 | 0/27 | 0/27 | 0/27（0.00%） | 0.00% — |
| native_regional_count | EvoLlama CPU FP32 | anonymous／interface_count | 3；1 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| native_regional_count | EvoLlama CPU FP32 | missing_B／interface_count | 3；1 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| native_regional_count | EvoLlama CPU FP32 | renumber／interface_count | 3；1 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| native_regional_count | EvoLlama CPU FP32 | same_A／interface_count | 3；1 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| native_regional_count | EvoLlama CPU FP32 | se3／interface_count | 3；1 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| native_regional_count | EvoLlama CPU FP32 | sequence／interface_count | 3；1 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| native_regional_count | EvoLlama CPU FP32 | swapped／interface_count | 3；1 | 0/3 | 0/3 | 0/3（0.00%） | 0.00% — |
| natural_outside | Qwen3.5-9B full conditional CPU FP32 | N_outside | 32；32 | 32/32 | 19/32 | 19/32（59.38%） | 59.38% [40.62, 75.00] |
| natural_outside | Qwen3.5-9B full conditional CPU FP32 | N_outside_SE3 | 32；32 | 32/32 | 19/32 | 19/32（59.38%） | 59.38% [40.62, 75.00] |
| natural_outside | Qwen3.5-9B full conditional CPU FP32 | N_outside_swapped | 32；32 | 32/32 | 19/32 | 19/32（59.38%） | 59.38% [40.62, 75.00] |
| pocket_ppt | base | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | base | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | base | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | base | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | base_sample_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | base_sample_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | base_sample_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_17 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_27 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_7 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_evidence_17 | missing_B_facts／strict_pocket | 1；1 | 0/1 | 1/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_evidence_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_evidence_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_evidence_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_evidence_27 | missing_B_facts／strict_pocket | 1；1 | 0/1 | 1/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_evidence_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_evidence_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_evidence_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_evidence_7 | missing_B_facts／strict_pocket | 1；1 | 0/1 | 1/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_evidence_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_evidence_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_evidence_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_17 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_invariance_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_27 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_invariance_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_7 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | paired_plus_invariance_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | paired_plus_invariance_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_17 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | single_state_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_27 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | single_state_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_7 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_ppt | single_state_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_ppt | single_state_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | base | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | base | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | base | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | base | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | base_sample_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | base_sample_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | base_sample_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_17 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_27 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_7 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_17 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_plus_evidence_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_27 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_plus_evidence_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_7 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_plus_evidence_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_evidence_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_17 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_plus_invariance_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_27 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_plus_invariance_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_7 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | paired_plus_invariance_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | paired_plus_invariance_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_17 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_17 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | single_state_17 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_17 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_27 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_27 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | single_state_27 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_27 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_7 | missing_B_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_7 | se3_full_atoms／strict_pocket | 1；1 | 0/1 | 0/1 | 0/1（0.00%） | 0.00% — |
| pocket_prpp | single_state_7 | sequence／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| pocket_prpp | single_state_7 | swapped_facts／strict_pocket | 1；1 | 1/1 | 1/1 | 1/1（100.00%） | 100.00% — |
| prot2chat | Prot2Chat FP32 | native_replaced | 146；12 | 0/146 | 0/146 | 0/146（0.00%） | 0.00% [0.00, 0.00] |
| prot2chat | Prot2Chat FP32 | native_se3 | 146；12 | 0/146 | 0/146 | 0/146（0.00%） | 0.00% [0.00, 0.00] |
| prot2chat | Prot2Chat FP32 | sequence_only | 146；12 | 0/146 | 0/146 | 0/146（0.00%） | 0.00% [0.00, 0.00] |
| training | base | renumber | 16；8 | 16/16 | 3/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | base | se3 | 16；8 | 16/16 | 4/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired/seed_17 | renumber | 16；8 | 15/16 | 4/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired/seed_17 | se3 | 16；8 | 16/16 | 5/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired/seed_27 | renumber | 16；8 | 15/16 | 3/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| training | paired/seed_27 | se3 | 16；8 | 16/16 | 5/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| training | paired/seed_7 | renumber | 16；8 | 16/16 | 4/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired/seed_7 | se3 | 16；8 | 16/16 | 5/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_evidence/seed_17 | renumber | 16；8 | 15/16 | 4/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_evidence/seed_17 | se3 | 16；8 | 16/16 | 5/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_evidence/seed_27 | renumber | 16；8 | 14/16 | 2/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| training | paired_plus_evidence/seed_27 | se3 | 16；8 | 15/16 | 5/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_evidence/seed_7 | renumber | 16；8 | 15/16 | 3/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_evidence/seed_7 | se3 | 16；8 | 16/16 | 5/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_invariance/seed_17 | renumber | 16；8 | 15/16 | 4/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_invariance/seed_17 | se3 | 16；8 | 16/16 | 5/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | paired_plus_invariance/seed_27 | renumber | 16；8 | 15/16 | 3/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| training | paired_plus_invariance/seed_27 | se3 | 16；8 | 16/16 | 5/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| training | paired_plus_invariance/seed_7 | renumber | 16；8 | 15/16 | 4/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| training | paired_plus_invariance/seed_7 | se3 | 16；8 | 16/16 | 5/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | single_state/seed_17 | renumber | 16；8 | 16/16 | 4/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | single_state/seed_17 | se3 | 16；8 | 16/16 | 4/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | single_state/seed_27 | renumber | 16；8 | 15/16 | 3/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | single_state/seed_27 | se3 | 16；8 | 16/16 | 6/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | single_state/seed_7 | renumber | 16；8 | 15/16 | 3/16 | 1/16（6.25%） | 6.25% [0.00, 18.75] |
| training | single_state/seed_7 | se3 | 16；8 | 16/16 | 6/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| visual_contact | Qwen3.5-9B full conditional CPU FP32 | S | 64；32 | 45/64 | 45/64 | 45/64（70.31%） | 70.31% [56.25, 82.81] |
| visual_contact | Qwen3.5-9B full conditional CPU FP32 | V_SE3 | 16；14 | 0/16 | 0/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| visual_contact | Qwen3.5-9B full conditional CPU FP32 | V_missing_B | 16；14 | 0/16 | 0/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| visual_contact | Qwen3.5-9B full conditional CPU FP32 | V_same_A | 16；14 | 0/16 | 0/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |
| visual_contact | Qwen3.5-9B full conditional CPU FP32 | V_swapped | 16；14 | 0/16 | 0/16 | 0/16（0.00%） | 0.00% [0.00, 0.00] |

选择题表中的标签与完整正确指自由生成；候选概率读出的分母与得分在JSON的`restricted`字段单列。交换与刚体变换的两侧同时正确率、标签与数值一致性见[原有控制复算](../results/extended_metrics.json)的`controls`。

## 失败回查

失败示例按数据集、模型、条件取请求哈希最小的失败记录，保存原始全文、预测、真值、评分与请求ID。距离agent的`19d83b8da744ecba1798aef3`和`cf36d172d7004b8c30a54d58`都取得正确工具返回，最终JSON带有代码框，按冻结格式规则失败；去外框后两题均完整正确。

E2现有S/C/E/V/F/T六种访问方式；视觉轨道的128-token自由输出与单字母补测单独统计，见[视觉输入与天然对照](VISUAL_AND_NATURAL.md)。
