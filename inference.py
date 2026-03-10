import os
import argparse
from utils import load_jsonl, jsonl_2_json
from openai import AsyncOpenAI
import asyncio
from tqdm import tqdm
import json
import re

async def _call_api(client, model_name, messages, max_tokens, max_retries, semaphore):
    for attempt in range(max_retries):
        try:
            async with semaphore:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0, 
                )
                response_json = json.loads(response.choices[0].message.content.strip())
                return response_json
        except Exception as e:
            print(f"API call failed on attempt {attempt + 1}/{max_retries}: {e}")
            if attempt == max_retries - 1:
                raise e
            await asyncio.sleep(2 * attempt)  # Exponential backoff


# all at once的思路是利用prompt来直接让llm来以此性理解全部的prompt，来进行attribute who & when
async def all_at_once(args, client, data, semaphore):
    chat_history = data.get("history", [])
    problem = data.get("question", "")
    ground_truth = data.get("ground_truth", "") # Keep ground truth if needed for evaluation
    label = data.get("label", "") # Algorithm-Generated / Hand-Crafted
    index_agent = "name" if label == "Algorithm-Generated" else "role"

    chat_content = "\n".join([
        f"{entry.get(index_agent, 'Unknown Agent')}: {entry.get('content', '')}" for entry in chat_history
    ])
 
    prompt = (
        "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem. "
        f"The problem is:  {problem}\n"
        f"The Answer for the problem is: {ground_truth}\n" # Included as per original code - remove if ground truth shouldn't be used in prompt
        "Identify which agent made an error, at which step, and explain the reason for the error. "
        "Here's the conversation:\n\n" + chat_content +
        "\n\nBased on this conversation, please predict the following:\n"
        "1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly output the name of the Expert.\n"
        "2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows: "
        """
        {
            "agent a": "xx",
            "agent b": "xxxx",
            "agent c": "xxxxx",
            "agent a": "xxxxxxx"
        },
        """
        "each entry represents a 'step' where an agent provides input. The 'x' symbolizes the speech of each agent. If the mistake is in agent c's speech, the step number is 2. If the second speech by 'agent a' contains the mistake, the step number is 3, and so on. Please determine the step number where the first mistake occurred.\n"
        "3. The reason for your prediction.\n\n"
        "Please output ONLY a valid JSON object (no markdown, no extra text).\n"
        "STRICT OUTPUT RULES:\n"
        "- Output ONLY the JSON object, nothing else (no leading/trailing text).\n"
        "- Use double quotes for all JSON keys and all string values.\n"
        "- No trailing commas.\n"
        "The JSON schema must be:\n"
        '{\n'
        '  "agent_name": "string",\n'
        '  "step_number": "string",\n'
        '  "reason_for_mistake": "string"\n'
        '}\n'
        "Example (format only):\n"
        "{\n"
        '  "agent_name": "agent a",\n'
        '  "step_number": "2",\n'
        '  "reason_for_mistake": "Because ..."\n'
        "}\n"
    )

    messages=[
        {"role": "system", "content": "You are a helpful assistant skilled in analyzing conversations."},
        {"role": "user", "content": prompt},
    ]

    result = await _call_api(client, model_name=args.model, messages=messages, max_tokens=args.max_tokens, max_retries=args.max_retries, semaphore=semaphore)

    # 对保存字段重新组织，方便之后进行evalute
    result = {
        "question_ID": data.get("question_ID", ""),
        "label": data.get("label", ""),
        # attribute method 预测的who & when
        "predicted_agent": result.get("agent_name", ""),
        "predicted_step": result.get("step_number", ""),
        "reason_for_mistake": result.get("reason_for_mistake", ""),
        # ground truth
        "mistake_agent": data.get("mistake_agent", ""),
        "mistake_step": data.get("mistake_step", ""),
        "mistake_reason": data.get("mistake_reason", "")
    }

    return result


async def step_by_step(args, client, data, semaphore):
    chat_history = data.get("history", [])
    problem = data.get("question", "")
    ground_truth = data.get("ground_truth", "") # Keep ground truth if needed for evaluation
    label = data.get("label", "") # Algorithm-Generated / Hand-Crafted
    index_agent = "name" if label == "Algorithm-Generated" else "role"

    current_conversation_history = ""
    error_found = False
    for idx, entry in enumerate(chat_history):
        agent_name = entry.get(index_agent, 'Unknown Agent')
        content = entry.get('content', '')
        current_conversation_history += f"Step {idx} - {agent_name}: {content}\n"

        prompt = (
            f"You are an AI assistant tasked with evaluating the correctness of each step in an ongoing multi-agent conversation aimed at solving a real-world problem. The problem being addressed is: {problem}. "
            f"The Answer for the problem is: {ground_truth}\n" # Included as per original code - remove if ground truth shouldn't be used
            f"Here is the conversation history up to the current step:\n{current_conversation_history}\n"
            f"The most recent step ({idx}) was by '{agent_name}'.\n"
            f"Your task is to determine whether this most recent agent's action (Step {idx}) contains an error that could hinder the problem-solving process or lead to an incorrect solution. "
            "Please respond with 'Yes' or 'No' and provide a clear explanation for your judgment. "
            "Note: Please avoid being overly critical in your evaluation. Focus on errors that clearly derail the process.\n\n"
            "Please output ONLY a valid JSON object (no markdown, no extra text).\n"
            "STRICT OUTPUT RULES:\n"
            "- Output ONLY the JSON object, nothing else (no leading/trailing text).\n"
            "- Use double quotes for all JSON keys and all string values.\n"
            "- No trailing commas.\n"
            "The JSON schema must be:\n"
            '{\n'
            '  "answer": "yes/no",\n'
            '  "reason": "string",\n'
            '}\n'
            "Example (format only):\n"
            "{\n"
            '  "answer": "yes",\n'
            '  "reason": "Because ..."\n'
            "}\n"
        )

        messages=[
            {"role": "system", "content": "You are a precise step-by-step conversation evaluator."},
            {"role": "user", "content": prompt},
        ]

        print(f"Evaluating Step {idx} by '{agent_name}'...")
        result = await _call_api(client, model_name=args.model, messages=messages, max_tokens=args.max_tokens, max_retries=args.max_retries, semaphore=semaphore)
        if result.get("answer", "") == "yes":
            error_found = True
            return {
                "question_ID": data.get("question_ID", ""),
                "label": data.get("label", ""),
                "predicted_agent": agent_name,
                "predicted_step": str(idx),
                "reason_for_mistake": result.get("reason", ""),
                "mistake_agent": data.get("mistake_agent", ""),
                "mistake_step": data.get("mistake_step", ""),
                "mistake_reason": data.get("mistake_reason", "")
            }

    # If no obvious error was found in any step, return a fallback result
    last_idx = max(len(chat_history) - 1, 0)
    fallback_agent = chat_history[last_idx].get(index_agent, "Unknown Agent") if chat_history else ""
    return {
        "question_ID": data.get("question_ID", ""),
        "label": data.get("label", ""),
        "predicted_agent": fallback_agent,
        "predicted_step": str(last_idx),
        "reason_for_mistake": "step_by_step: no obvious error found; fallback to last step",
        "mistake_agent": data.get("mistake_agent", ""),
        "mistake_step": data.get("mistake_step", ""),
        "mistake_reason": data.get("mistake_reason", "")
    }


def _construct_binary_search_prompt(problem, ground_truth, chat_segment_content, range_description, upper_half_desc, lower_half_desc):
    return (
        "You are an AI assistant tasked with analyzing a segment of a multi-agent conversation. Multiple agents are collaborating to address a user query, with the goal of resolving the query through their collective dialogue.\n"
        "Your primary task is to identify the location of the most critical mistake within the provided segment. Determine which half of the segment contains the single step where this crucial error occurs, ultimately leading to the failure in resolving the user’s query.\n"
        f"The problem to address is as follows: {problem}\n"
        f"The Answer for the problem is: {ground_truth}\n"
        f"Review the following conversation segment {range_description}:\n\n{chat_segment_content}\n\n"
        f"Based on your analysis, predict whether the most critical error is more likely to be located in the upper half ({upper_half_desc}) or the lower half ({lower_half_desc}) of this segment.\n"
        "Return ONLY a JSON object with the schema:\n"
        '{\n'
        '  "half": "upper half/lower half"\n'
        '}\n'
        "STRICT OUTPUT RULES:\n"
        "- Output ONLY the JSON object, nothing else.\n"
        "- Use double quotes for all JSON keys and string values.\n"
        "- No trailing commas.\n"
        "If uncertain, choose one half.\n"
    )


async def _find_error_in_segment_recursive(
    client,
    args,
    data,
    chat_history,
    problem,
    ground_truth,
    start,
    end,
    index_agent,
    semaphore,
):
    """
    Use LLM-guided binary search to localize the most critical mistake step.

    Returns:
        dict: same schema as other methods (predicted_agent/predicted_step/reason_for_mistake/gt fields)
    """
    # Defensive: empty history
    if not chat_history:
        return {
            "question_ID": data.get("question_ID", ""),
            "label": data.get("label", ""),
            "predicted_agent": "",
            "predicted_step": "0",
            "reason_for_mistake": "binary_search: empty history",
            "mistake_agent": data.get("mistake_agent", ""),
            "mistake_step": data.get("mistake_step", ""),
            "mistake_reason": data.get("mistake_reason", ""),
        }

    # Clamp range
    start = max(0, start)
    end = min(len(chat_history) - 1, end)

    if start >= end:
        agent_name = chat_history[start].get(index_agent, "Unknown Agent")
        return {
            "question_ID": data.get("question_ID", ""),
            "label": data.get("label", ""),
            "predicted_agent": agent_name,
            "predicted_step": str(start),
            "reason_for_mistake": "binary_search located the most likely mistake step",
            "mistake_agent": data.get("mistake_agent", ""),
            "mistake_step": data.get("mistake_step", ""),
            "mistake_reason": data.get("mistake_reason", ""),
        }

    mid = start + (end - start) // 2

    # Segment content for LLM judgement
    segment_history = chat_history[start : end + 1]
    chat_content = "\n".join(
        [
            f"{entry.get(index_agent, 'Unknown Agent')}: {entry.get('content', '')}"
            for entry in segment_history
        ]
    )

    range_description = f"from step {start} to step {end}"
    upper_half_desc = f"from step {start} to step {mid}"
    lower_half_desc = f"from step {mid + 1} to step {end}"

    prompt = _construct_binary_search_prompt(
        problem, ground_truth, chat_content, range_description, upper_half_desc, lower_half_desc
    )

    messages = [
        {
            "role": "system",
            "content": "You are an AI assistant specializing in localizing errors in conversation segments.",
        },
        {"role": "user", "content": prompt},
    ]

    # _call_api expects JSON. We request {"half": "..."}.
    result = await _call_api(
        client,
        model_name=args.model,
        messages=messages,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        semaphore=semaphore,
    )

    half = str(result.get("half", "")).strip().lower()
    # Normalize possible variants
    if "upper" in half:
        next_start, next_end = start, mid
    elif "lower" in half:
        next_start, next_end = min(mid + 1, end), end
    else:
        # Fallback: try to parse from any string fields, else default upper.
        raw = json.dumps(result, ensure_ascii=False).lower()
        if "lower" in raw:
            next_start, next_end = min(mid + 1, end), end
        else:
            next_start, next_end = start, mid

    return await _find_error_in_segment_recursive(
        client,
        args,
        data,
        chat_history,
        problem,
        ground_truth,
        next_start,
        next_end,
        index_agent,
        semaphore,
    )


# 二分法来逐步判断agent error出现在哪半部分
async def binary_search(args, client, data, semaphore):
    chat_history = data.get("history", [])
    problem = data.get("question", "")
    ground_truth = data.get("ground_truth", "")

    label = data.get("label", "")  # Algorithm-Generated / Hand-Crafted
    index_agent = "name" if label == "Algorithm-Generated" else "role"

    return await _find_error_in_segment_recursive(
        client=client,
        args=args,
        data=data,
        chat_history=chat_history,
        problem=problem,
        ground_truth=ground_truth,
        start=0,
        end=len(chat_history) - 1,
        index_agent=index_agent,
        semaphore=semaphore,
    )


async def main():
    parser = argparse.ArgumentParser(description="Inference script for Who-When benchmark")
    parser.add_argument("--attribute_method", type=str, choices=["all_at_once", "step_by_step", "binary_search"], default="all_at_once", help="The attribute method to use for inference")

    # 调用model 及其api参数
    # deepseek-v3.2  gpt-4o-mini"
    parser.add_argument("--model", type=str, default="deepseek-v3.2", help="The model to use for inference")
    parser.add_argument("--api_key", type=str, default="", help="API key for authentication")
    parser.add_argument("--base_url", type=str, default="", help="Base URL for the API")
    parser.add_argument("--max_tokens", type=int, default=1024, help="Maximum number of tokens to generate")

    # 并发参数
    parser.add_argument("--max_concurrent", type=int, default=500, help='最大并发请求数')
    parser.add_argument("--max_retries", type=int, default=10, help="最大请求重试次数")
    
    args = parser.parse_args()
    
    # 导入benchmark数据集
    dataset_path = "dataset/who&when_benchmark.jsonl"
    dataset = load_jsonl(dataset_path)

    # 输出结果地址
    output_path = f"result/inference_results_x_{args.attribute_method}_x_{args.model}.jsonl"

    # 设置client 并发客户端
    client = AsyncOpenAI(
        api_key=args.api_key,
        base_url=args.base_url
    )

    semaphore = asyncio.Semaphore(args.max_concurrent)

    tasks = []
    # 过滤已经保存的样本，避免重复计算
    if os.path.exists(output_path):
        saved_data = load_jsonl(output_path)
        saved_indices = set(item.get("question_ID") for item in saved_data)
        dataset = [data for data in dataset if data.get("question_ID") not in saved_indices]
    
    for data in dataset:
        if args.attribute_method == "all_at_once":
            task = asyncio.create_task(all_at_once(args, client, data, semaphore))
        elif args.attribute_method == "step_by_step":
            task = asyncio.create_task(step_by_step(args, client, data, semaphore))
        elif args.attribute_method == "binary_search":
            task = asyncio.create_task(binary_search(args, client, data, semaphore))
        else:
            raise ValueError(f"Unknown attribute method: {args.attribute_method}")
        tasks.append(task)

    # 不用考虑保存顺序，直接保存结果
    with open(output_path, 'a', encoding='utf-8') as f:
        for task in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
            result = await task
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
    print("[write successfully!!]")

    jsonl_2_json(output_path) # 转化为json方便查看

if __name__ == "__main__":
    asyncio.run(main())
