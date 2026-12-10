
import json

from deepseek_tokenizer import deepseek_tokenizer


def show_prompt_token_mapping(prompt_text: str) -> list[int]:
    """使用本地 DeepSeek tokenizer 展示已经展开的 prompt。"""
    token_ids = deepseek_tokenizer.encode(prompt_text, add_special_tokens=False)
    token_strs = [
        deepseek_tokenizer.decode(
            [token_id], clean_up_tokenization_spaces=False
        )
        for token_id in token_ids
    ]

    print("-- LOCAL TOKEN MAPPING start " + "-" * 34)
    for index, (token_id, token_str) in enumerate(zip(token_ids, token_strs)):
        print(f"{token_str}", end=" ")
    print("-- LOCAL TOKEN MAPPING end   " + "-" * 34)
    return token_ids

def show_token_mapping(
    messages: list[dict],
    tools = None,
    tool_choice: str = "auto", # 默认是 auto，表示模型自己选工具；none=不选工具；force=强制选工具
    add_generation_prompt: bool = True,
):
    context = {
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "add_generation_prompt": add_generation_prompt,
    }
    prompt_text = json.dumps(
        context,
        ensure_ascii=False,
        indent=2,
        default=str,
    )

    print("-- LOCAL CONTEXT start " + "-" * 41)
    print(prompt_text)
    # print(context.values())
    print("-- LOCAL CONTEXT end   " + "-" * 41)
    token_ids = show_prompt_token_mapping(prompt_text)
    print(f"本地估算 token 数: {len(token_ids)}")
    print("注意: DeepSeek API 不公开服务端 chat template，这不是服务端最终 prompt 的精确还原。")
    
if __name__ == "__main__":
    # 测试用的 messages
    test_messages = [
        {"role": "system", "content": "你是一个实用的助手。"},
        {"role": "user", "content": "请问今天的天气如何？"},
    ]
    show_token_mapping(test_messages)
