from openai import OpenAI
from dotenv import load_dotenv
import os
import json

load_dotenv()

# Currently Handling One Tool Call

#
turn_id = 0
message_history = {}
recent_message_history = {}
recent_counter = 0
desc_history = {}
max_recent = 5

SUMMARIZER_MODEL = 'openai/gpt-4.1-nano' # should use lightweight model
MAIN_MODEL = 'openai/gpt-4.1-nano'

#
tools = [
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": "Retrieve the full memory of a conversation using its turn ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "description": "Turn ID to recall"
                },
                "required": ["id"]
            }
        }
    }
]

# Helper functions
def increment_turn():
    global turn_id
    turn_id += 1

def append_user_query(msg):
    message_history[turn_id] = [{'role': 'user', 'content': msg}]

def append_llm_response(res):
    if turn_id in message_history:
        message_history[turn_id].append({'role': 'ai', 'content': res})

def gen_desc(pair):
    if not pair:
        return None
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv('OPENROUTER_KEY'),
    )
    completion = client.chat.completions.create(
        model=SUMMARIZER_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a concise summarizer. Given a conversation pair, generate exactly one short description of what the AI did, starting with phrases like 'you have...' or 'you helped...'. Output only the description, nothing else."
            },
            {
                "role": "user",
                "content": f"PAIR: {pair}"
            }
        ]
    )
    return completion.choices[0].message.content

def append_desc(desc):
    desc_history[turn_id] = desc

def recall(id):
    return message_history.get(id, 'WRONG TURN_ID')

# Ask AI message
def ask(msg):
    global turn_id, recent_counter
    if not msg:
        return None
    
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv('OPENROUTER_KEY'),
    )
    
    completion = client.chat.completions.create(
        model=MAIN_MODEL,
        messages=[
            {
                'role': 'system',
                # Feed the AI description history and recent history
                'content': f"You are a thoughtful and context-aware assistant. You are provided with memory traces (turn IDs with short descriptions) > {json.dumps(desc_history)} and up to 5 most recent full interactions > {json.dumps(recent_message_history)}. Use these to maintain long-term consistency. Call the recall tool when deeper context is needed."
            },
            {"role": "user", "content": msg}
        ],
        tools=tools
    )
    message_1 = completion.choices[0].message
    
    if message_1.tool_calls:
        tool_call = message_1.tool_calls[0]
        args = json.loads(tool_call.function.arguments)
        value = recall(args["id"])
        completion2 = client.chat.completions.create(
            model=MAIN_MODEL,
            messages=[{"role": "tool", "content": str(value)}],
        )
        message_2 = completion2.choices[0].message.content

        # adds to main history, desc_history and recent full history 
        append_user_query(msg)
        append_llm_response(message_2)
        append_desc(gen_desc(message_history[turn_id]))
        recent_message_history[recent_counter] = [
            {'role': 'user', 'content': msg},
            {'role': 'ai', 'content': message_2}
        ]
        increment_turn()
        recent_counter = (recent_counter + 1) % max_recent # reset when reached max
        return message_2
    
    # Without tool call | Normal
    response_text = message_1.content
    append_user_query(msg)
    append_llm_response(response_text)
    append_desc(gen_desc(message_history[turn_id]))
    recent_message_history[recent_counter] = [
        {'role': 'user', 'content': msg},
        {'role': 'ai', 'content': response_text}
    ]

    increment_turn()
    recent_counter = (recent_counter + 1) % max_recent
    return response_text
