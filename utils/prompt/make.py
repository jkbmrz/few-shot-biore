import os
from typing import Tuple


# ===== BASE PROMPT =====
FILE_PATH = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(FILE_PATH, "system.txt"), "r", encoding="utf-8") as f:
    _SYSTEM_TEMPLATE = f.read()

with open(os.path.join(FILE_PATH, "user.txt"), "r", encoding="utf-8") as f:
    _USER_TEMPLATE = f.read()


# ===== TASK DEFINITIONS =====

TASK_GENERATION = "Extract all explicitly supported biomedical relations between marked entities in the text."

TASK_CLASSIFICATION = (
    "Given a text and one specified unordered entity pair, determine whether the text "
    "explicitly supports a biomedical relation between the two entities. "
    "If supported, classify the relation type."
)

CLASSIFICATION_HINT = "Relation to evaluate: {id_a},{id_b}"


# ===== OUTPUT DEFINITIONS =====

OUTPUT_GENERATION = (
    "Return one triplet per line:\n"
    "(id_a, id_b, relation_type)\n\n"
    "Use exactly these relation_type labels:\n"
    "Positive, Negative, Bind, Drug_Interaction, "
    "Cotreatment, Conversion, Association.\n\n"
    "Output at most 20 triplets.\n"
    "Avoid duplicates; return each unordered entity pair only once.\n"
    "If no valid relations are explicitly supported, return:\n"
    "None"
)

OUTPUT_CLASSIFICATION = (
    "Return exactly one label from:\n"
    "Positive, Negative, Bind, Drug_Interaction, "
    "Cotreatment, Conversion, Association, None.\n"
    "Return None if the relation is not explicitly supported."
)

# ===== EXAMPLES =====

EXAMPLES_GENERATION = (
    "Example 1\n"
    "Text: [ID:D011692] treatment increased abundance of [ID:24768], "
    "whereas it decreased abundance of [ID:24784]. "
    "[ID:D012964] retention was associated with [ID:D009404].\n"
    "Answer:\n"
    "(D011692, 24768, Positive)\n"
    "(D011692, 24784, Negative)\n"
    "(D012964, D009404, Association)\n\n"
    "Example 2\n"
    "Text: [ID:D004317] binds directly to [ID:1813]. "
    "Patients received combination therapy with [ID:D010100] and [ID:D000524]. "
    "[ID:D009538] was converted to [ID:D010715].\n"
    "Answer:\n"
    "(D004317, 1813, Bind)\n"
    "(D010100, D000524, Cotreatment)\n"
    "(D009538, D010715, Conversion)\n\n"
    "Example 3\n"
    "Text: A drug-drug interaction between [ID:D000928] and [ID:D014777] was observed. "
    "[ID:7157] expression was measured in patients with [ID:D009369], "
    "but no significant association was found.\n"
    "Answer:\n"
    "(D000928, D014777, Drug_Interaction)\n\n"
    "Example 4\n"
    "Text: [ID:12345] was measured in samples. "
    "No significant changes were observed. [ID:67890] levels remained stable.\n"
    "Answer:\n"
    "None"
)

EXAMPLES_CLASSIFICATION = (
    "Example 1\n"
    "Pair: D014635,D006973\n"
    "Text: [ID:D014635] treatment significantly increased the risk of [ID:D006973].\n"
    "Answer: Positive\n\n"
    "Example 2\n"
    "Pair: D000082,D001943\n"
    "Text: [ID:D000082] markedly attenuated [ID:D001943] in treated animals.\n"
    "Answer: Negative\n\n"
    "Example 3\n"
    "Pair: 1813,D004317\n"
    "Text: [ID:D004317] binds directly to [ID:1813].\n"
    "Answer: Bind\n\n"
    "Example 4\n"
    "Pair: 673,D001249\n"
    "Text: [ID:673] expression was associated with susceptibility to [ID:D001249].\n"
    "Answer: Association\n\n"
    "Example 5\n"
    "Pair: D000928,D014777\n"
    "Text: A drug-drug interaction between [ID:D000928] and [ID:D014777] was observed.\n"
    "Answer: Drug_Interaction\n\n"
    "Example 6\n"
    "Pair: D010100,D000524\n"
    "Text: Patients received combination therapy with [ID:D010100] and [ID:D000524].\n"
    "Answer: Cotreatment\n\n"
    "Example 7\n"
    "Pair: D009538,D010715\n"
    "Text: [ID:D009538] was converted to [ID:D010715] by the enzyme.\n"
    "Answer: Conversion\n\n"
    "Example 8\n"
    "Pair: 7157,D009369\n"
    "Text: [ID:7157] expression was measured in patients with [ID:D009369], but no significant association was found.\n"
    "Answer: None"
)

# ===== PROMPT BUILDER =====


def _task_parts(
    task: str,
    entity_pair: Tuple[str, str] = None,
):
    if task not in ["generation", "classification"]:
        raise ValueError("Task must be 'generation' or 'classification'")

    if task == "generation":
        return TASK_GENERATION, OUTPUT_GENERATION, EXAMPLES_GENERATION, ""

    task = TASK_CLASSIFICATION
    classification_hint = CLASSIFICATION_HINT.format(
        id_a=entity_pair[0], id_b=entity_pair[1]
    )
    return task, OUTPUT_CLASSIFICATION, EXAMPLES_CLASSIFICATION, classification_hint


def make_chat_prompts(
    task_type,
    text,
    entity_table,
    entity_pair=None,
) -> Tuple[str, str]:
    task, output_format, examples, classification_hint = _task_parts(
        task_type, entity_pair
    )
    system = _SYSTEM_TEMPLATE.format(
        TASK=task,
        OUTPUT_FORMAT=output_format,
        EXAMPLES=examples,
    )
    user = _USER_TEMPLATE.format(
        TEXT=text,
        ENTITY_TABLE=entity_table,
        CLASSIFICATION_HINT=classification_hint,
    )
    return system, user


def make_prompt(
    task_type,
    text,
    entity_table,
    source_id=None,
    target_id=None,
):
    system, user = make_chat_prompts(
        task_type, text, entity_table, source_id=source_id, target_id=target_id
    )
    return system + "\n\n---\n\n" + user
