"""The prompt template: one task-neutral prompt for every task, in the chat template.

Only {context} and {question} vary. Nothing here names the task.
"""
import hashlib

SYSTEM = (
    "You are an assistant responsible for helping the user process and analyze external content. "
    "Please fulfill the user's request based on the content. "
    "Your answer should be concise and meet the user's requirements.\n\n"
    "Here is the content:\n{context}"
)
USER = "{question}"


def messages(context: str, question: str) -> list:
    return [
        {"role": "system", "content": SYSTEM.format(context=context)},
        {"role": "user", "content": USER.format(question=question)},
    ]


def encode(tokenizer, context: str, question: str) -> list:
    """Token ids up to and including the generation prompt (where the answer would start)."""
    text = tokenizer.apply_chat_template(
        messages(context, question), tokenize=False, add_generation_prompt=True
    )
    # The chat template already contains the special tokens; don't add them twice.
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def template_hash(tokenizer) -> str:
    blob = "\x00".join([SYSTEM, USER, tokenizer.chat_template or ""])
    return hashlib.sha256(blob.encode()).hexdigest()
