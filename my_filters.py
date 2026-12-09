"""Selection filters for configs/data/*.json (README: a filter only SELECTS documents, it cannot change them).

Called by the data pipeline as function(document, record) -> bool (True = keep).
For SFT sources, `document` is the conversation {"messages": [...]}; in GSM8K, every calculator call is an
assistant part of type "python" (tasks/gsm8k.py).
"""


def calculator_calls(document):
    """Number of calculator calls in the assistant answers of a conversation."""
    return sum(
        1
        for message in document["messages"]
        if message["role"] == "assistant" and isinstance(message["content"], list)
        for part in message["content"]
        if part.get("type") == "python"
    )


def one_calculator_call(document, record):
    """Keep the GSM8K solutions with exactly one calculator call: 'compute once, write ####, stop'."""
    return calculator_calls(document) == 1
