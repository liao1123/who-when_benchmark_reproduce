import os
from utils import load_jsonl, save_jsonl, jsonl_2_json
import json
import argparse

# 计算表格中的random，需要对所有的trace的agent和step进行统计然后加起来
def random_result(dataset_json_path):
   dataset = load_jsonl(dataset_json_path)

   AG_agent_level, AG_step_level, hand_agent_level, hand_step_level = 0.0, 0.0, 0.0, 0.0
   AG_dataset_len, hand_dataset_len = 0, 0
   for data in dataset:
      # 统计step数
      history = data.get("history", [])
      step_num = len(history)
      # 统计agent数
      agent_set = set()
      label = data.get("label", "")
      index_agent = "name" if label == "Algorithm-Generated" else "role"
      for step in history:
         agent = step.get(index_agent, "")
         if agent:
               agent_set.add(agent)
      if label == "Algorithm-Generated":
         AG_agent_level += 1 / len(agent_set)
         AG_step_level += 1 / step_num
         AG_dataset_len += 1
      elif label == "Hand-Crafted":
         hand_agent_level += 1 / len(agent_set)
         hand_step_level += 1/ step_num
         hand_dataset_len += 1
   print("--- Random Baseline Evaluation ---")
   print(f"Algorithm-Generated Agent Correct rate: {AG_agent_level / AG_dataset_len if AG_dataset_len else 0:.4f}, Step Level Correct rate: {AG_step_level / AG_dataset_len if AG_dataset_len else 0:.4f}")
   print(f"Hand-Crafted Agent Correct rate: {hand_agent_level / hand_dataset_len if hand_dataset_len else 0:.4f}, Step Level Correct rate: {hand_step_level / hand_dataset_len if hand_dataset_len else 0:.4f}")

   random_summary = {
      "Attribute Method": "random",
      "Model": None,
      "Algorithm-Generated": {
         "Agent Correct rate": AG_agent_level / AG_dataset_len if AG_dataset_len else 0,
         "Step Level Correct rate": AG_step_level / AG_dataset_len if AG_dataset_len else 0
      },
      "Hand-Crafted": {
         "Agent Correct rate": hand_agent_level / hand_dataset_len if hand_dataset_len else 0,
         "Step Level Correct rate": hand_step_level / hand_dataset_len if hand_dataset_len else 0
      }
   }
   return random_summary

def main():
   parser = argparse.ArgumentParser(description="Evaluation script for Who-When benchmark")
   parser.add_argument("--attribute_method", type=str, choices=["all_at_once", "step_by_step", "binary_search"], default="all_at_once", help="The attribute method to use for inference")
   parser.add_argument("--model", type=str, default="deepseek-v3.2", help="The model to use for inference")

   args = parser.parse_args()
   # 输出结果地址
   inference_results_path = f"result/inference_results_x_{args.attribute_method}_x_{args.model}.jsonl"
   inference_results = load_jsonl(inference_results_path)

   AG_agent_level, AG_step_level, hand_agent_level, hand_step_level = 0, 0, 0, 0
   AG_dataset_len, hand_dataset_len = 0, 0
   for result in inference_results:
      print("Evaluating result: ", result)
      if result["label"] == "Algorithm-Generated":
            AG_dataset_len += 1
            if result["predicted_agent"] == result["mistake_agent"]:
               AG_agent_level += 1
            if result["predicted_step"] == result["mistake_step"]:
               AG_step_level += 1
      elif result["label"] == "Hand-Crafted": 
            hand_dataset_len += 1
            if result["predicted_agent"] == result["mistake_agent"]:
               hand_agent_level += 1
            if result["predicted_step"] == result["mistake_step"]:
               hand_step_level += 1
      else:
         print(f"Warning: Unrecognized label {result['label']} in result, skipping...")
   print("--- Evaluation Summary ---")
   print("attribute method: ", args.attribute_method)
   print("model: ", args.model)
   print(f"Total Algorithm-Generated samples: {AG_dataset_len}, Total Hand-Crafted samples: {hand_dataset_len}")
   print(f"Algorithm-Generated Agent Correct: {AG_agent_level}, Step Level Correct: {AG_step_level}")
   print(f"Algorithm-Generated Agent Correct rate: {AG_agent_level / AG_dataset_len if AG_dataset_len else 0:.4f}, Step Level Correct rate: {AG_step_level / AG_dataset_len if AG_dataset_len else 0:.4f}")
   print(f"Hand-Crafted Agent Correct: {hand_agent_level}, Step Level Correct: {hand_step_level}")
   print(f"Hand-Crafted Agent Correct rate: {hand_agent_level / hand_dataset_len if hand_dataset_len else 0:.4f}, Step Level Correct rate: {hand_step_level / hand_dataset_len if hand_dataset_len else 0:.4f}")

   # 保存summary结果
   summary_save_jsonl_path = f"result/summary_result_{args.model}.jsonl"
   if os.path.exists(summary_save_jsonl_path):
      summary_results = load_jsonl(summary_save_jsonl_path)
   else:
      summary_results = []

   # 判断result中attribute method是否存在random
   if not any(summary["Attribute Method"] == "random" for summary in summary_results):
      # 计算random baseline
      print("\nCalculating Random Baseline...")
      dataset_json_path = "dataset/who&when_benchmark.jsonl"
      random_summary = random_result(dataset_json_path)
      summary_results.append(random_summary)
   
   # 判断result中attribute method是否存在当前的attribute method和model的结果
   if not any(summary["Attribute Method"] == args.attribute_method and summary["Model"] == args.model for summary in summary_results):
      # 添加当前的结果
      current_summary = {
         "Attribute Method": args.attribute_method,
         "Model": args.model,
         "Algorithm-Generated": {
            "Agent Correct rate": AG_agent_level / AG_dataset_len if AG_dataset_len else 0,
            "Step Level Correct rate": AG_step_level / AG_dataset_len if AG_dataset_len else 0
         },
         "Hand-Crafted": {
            "Agent Correct rate": hand_agent_level / hand_dataset_len if hand_dataset_len else 0,
            "Step Level Correct rate": hand_step_level / hand_dataset_len if hand_dataset_len else 0
         }
      }
      summary_results.append(current_summary)
   save_jsonl(summary_results, summary_save_jsonl_path)
   jsonl_2_json(summary_save_jsonl_path)
   
if __name__ == "__main__":
    main()